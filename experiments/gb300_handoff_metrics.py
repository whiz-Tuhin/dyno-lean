"""Read worker-labeled vLLM counters from a GB300 topology run."""

from decimal import Decimal
from pathlib import Path
import re


METRICS = {
    "nixl_xfer_time_seconds_count": "transfers",
    "nixl_xfer_time_seconds_sum": "transferSeconds",
    "nixl_bytes_transferred_sum": "transferredBytes",
    "nixl_post_time_seconds_sum": "postSeconds",
    "nixl_num_failed_transfers_total": "failedTransfers",
    "request_queue_time_seconds_count": "queueObservations",
    "request_queue_time_seconds_sum": "queueSeconds",
    "request_prefill_time_seconds_count": "prefillObservations",
    "request_prefill_time_seconds_sum": "prefillSeconds",
    "request_decode_time_seconds_count": "decodeObservations",
    "request_decode_time_seconds_sum": "decodeSeconds",
    "iteration_tokens_total_count": "engineIterations",
    "iteration_tokens_total_sum": "engineIterationTokens",
}
TOKEN_SOURCES = {"external_kv_transfer": "externalPromptTokens", "local_compute": "computedPromptTokens"}
ITERATION_BUCKETS = {Decimal(16): "iterationsLe16", Decimal(512): "iterationsLe512", Decimal(1024): "iterationsLe1024"}
SAMPLE = re.compile(r'^vllm:(\w+)\{(.*)\}\s+(\S+)$')
LABEL = re.compile(r'(\w+)="((?:\\.|[^"\\])*)"')


def split_budget_factors(budgets: dict, probe_enabled: bool | None = None) -> tuple[str, str]:
    decode = f"vllm-decode-token-budget:{budgets['decode']}"
    if probe_enabled is not None:
        decode += f"/readiness:{'buffered' if probe_enabled else 'off'}"
    return f"vllm-prefill-token-budget:{budgets['prefill']}", decode


def registered_split_budgets(cards: list[dict]) -> dict[str, int]:
    values = {}
    for record in cards:
        card = record["card_json"]
        role = card["worker_type"]
        config = card["runtime_config"]
        budget = config["max_num_batched_tokens"]
        if (role in values or config["data_parallel_size"] != 1
                or type(budget) is not int or budget <= 0):
            raise ValueError("split budget comparison needs one single-rank worker per role")
        values[role] = budget
    if values.keys() != {"prefill", "decode"}:
        raise ValueError("split budget comparison needs registered prefill and decode workers")
    return values


def read_worker(path: Path, worker_id: int) -> dict:
    series = {}
    for line in path.read_text().splitlines():
        if not (sample := SAMPLE.fullmatch(line)):
            continue
        name, raw_labels, amount = sample.groups()
        labels = dict(LABEL.findall(raw_labels))
        if labels.get("worker_id") != f"{worker_id:x}":
            continue
        if name == "prompt_tokens_by_source_total":
            key = TOKEN_SOURCES.get(labels.get("source"))
        elif name == "iteration_tokens_total_bucket":
            key = ITERATION_BUCKETS.get(Decimal(labels["le"]))
        else:
            key = METRICS.get(name)
        if key is None:
            continue
        value = Decimal(amount)
        if not value.is_finite() or value < 0:
            raise ValueError(f"invalid counter value for {key} in {path.name}")
        metric = (key, tuple(sorted(labels.items())))
        if series.setdefault(metric, value) != value:
            raise ValueError(f"conflicting duplicate counter for {key} in {path.name}")
    return series


def counter_delta(before: Path, after: Path, worker_id: int) -> dict[str, int | float]:
    initial = read_worker(before, worker_id)
    final = read_worker(after, worker_id)
    if not initial or not initial.keys() <= final.keys():
        raise ValueError(f"missing or changed counter series for worker {worker_id:x}")
    deltas = {}
    for series, value in final.items():
        key, _ = series
        delta = value - initial.get(series, 0)
        if delta < 0:
            raise ValueError(f"counter {key} reset during workload for worker {worker_id:x}")
        deltas[key] = deltas.get(key, 0) + delta
    result = {}
    for key, value in deltas.items():
        if key.endswith("Seconds"):
            result[key] = float(value)
        elif value == value.to_integral_value():
            result[key] = int(value)
        else:
            raise ValueError(f"nonintegral count for {key}")
    return result


def checked_workers(directory: Path, runtime: dict, *, require_transfer: bool = True) -> list[dict]:
    cards = {card["instance_id"]: card["card_json"]["worker_type"] for card in runtime["modelDeploymentCards"]}
    workers = []
    remaining = set(cards)
    for rank in range(2):
        before = directory / f"worker-{rank}-before.prom"
        after = directory / f"worker-{rank}-after.prom"
        matching = [worker for worker in remaining if read_worker(before, worker)]
        if len(matching) != 1:
            raise ValueError(f"{before.name} is not attributable to one registered worker")
        worker = matching[0]
        remaining.remove(worker)
        workers.append({"role": cards[worker], **counter_delta(before, after, worker)})
    topology = runtime.get("topology", runtime["router"])
    if topology == "topology:disaggregated":
        route = runtime["verifiedHandoffRoute"]
        if (cards.get(route.get("prefill_worker_id")) != "prefill"
                or cards.get(route.get("decode_worker_id")) != "decode"):
            raise ValueError("the handoff sentinel does not use the registered worker roles")
        decode = next(worker for worker in workers if worker["role"] == "decode")
        if require_transfer and not (decode.get("transfers", 0) > 0 and decode.get("externalPromptTokens", 0) > 0):
            raise ValueError("the decode worker did not record live NIXL transfers")
    elif topology != "topology:aggregated" or any(worker["role"] != "aggregated" for worker in workers):
        raise ValueError("unexpected worker layout for the aggregate control")
    return workers


CONDITIONAL_POLICY = {"policy": "prefill_load", "prefill_busy_threshold": 0.05, "decode_busy_threshold": 0.25}
STATIC_SHORT_POLICY = {"policy": "experimental_short_prompt", "decode_busy_threshold": 0.25}
SHORT_LOAD_POLICY = {**CONDITIONAL_POLICY, "policy": "experimental_short_prefill_load"}
SHORT_LOAD_EXPERIMENT = "gb300-conditional-short-load"
SHORT_LOAD_DECISION_LOG = "info,dynamo_router_host::prefill_router::conditional_bypass=debug"
SHORT_LOAD_BUILD_RECEIPT = "04fb2060e393ba4474b449f486854b351ba66bb1fd1ac20a03e8bf1de2a593b0"
CONDITIONAL_ORDERS = (["baseline", "routerOnly", "joint", "engineOnly"], ["routerOnly", "baseline", "engineOnly", "joint"])


def conditional_factors(enabled: bool, static_control: bool = False, candidate_policy: dict | None = None) -> tuple[str, str]:
    if static_control and not enabled:
        return "experimental_short_prompt:raw<128/decode_guard:0.25", "vllm:P512/D512"
    if enabled and candidate_policy == SHORT_LOAD_POLICY:
        return "experimental_short_prefill_load:raw<128/prefill:0.05/decode_guard:0.25", "vllm:P512/D512"
    return ("conditional:prefill_load:0.05:0.25" if enabled else "conditional:off", "vllm:P512/D512")


def checked_conditional_config(config: dict, enabled: bool, policy: dict | None = None) -> None:
    if (config["conditional_disagg_enabled"] is not enabled or config["router_mode"] != "kv"
            or any(config[k] is not True for k in ("use_kv_events", "router_track_active_blocks", "router_track_prefill_tokens"))
            or enabled and any(config[f"conditional_disagg_{k}"] != v for k, v in (policy or CONDITIONAL_POLICY).items())):
        raise ValueError("effective conditional router settings do not match the qualification")
