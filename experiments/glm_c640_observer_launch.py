"""Preflight and submit one arm of a node-matched GLM capture."""

import argparse
import fcntl
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import subprocess

from dynosim.capture import json_bytes
from .glm_agentx_first_content_capture import OUTPUT_DIRECTORY
from .prepare_glm_c640_capture import ARM_TIME_LIMIT, BASELINE_SHA, HOST_PHASES, PHASES
from .prepare_glm_rubin_dep16_observer import (ALLOCATION as RUBIN_ALLOCATION, ARM_TIME as RUBIN_TIME,
                                              KIND as RUBIN_KIND, PHASES as RUBIN_PHASES)


NODES = 12
GPUS_PER_NODE = 4
NODE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
ACCOUNT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
JOB_ID = re.compile(r"[1-9][0-9]*")
DIRECTIVES = {"nodes": str(NODES), "gpus-per-node": str(GPUS_PER_NODE),
              "ntasks": str(NODES * GPUS_PER_NODE), "ntasks-per-node": str(GPUS_PER_NODE), "time": ARM_TIME_LIMIT}
TERMINAL_FAILURES = {"BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}


def invoke(command):
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60)
    return result.stdout + result.stderr if "--test-only" in command else result.stdout


def phase_name(packet_digest, phase, prefix="dyno-glm-c640"):
    return f"{prefix}-{packet_digest[:12]}-{phase}"


def allocation_record(job, expected_name, run, *, allow_missing=False):
    if not JOB_ID.fullmatch(job):
        raise ValueError("the previous arm needs a numeric Slurm job ID")
    native = run(["sacct", "-X", "--noheader", "--parsable2", "--jobs", job,
                  "--format=JobIDRaw,JobName%80,State%32,ExitCode,NodeList%512,AllocNodes"])
    rows = [line.split("|") for line in native.splitlines() if line.strip()]
    if not rows and allow_missing:
        return None
    if len(rows) != 1 or len(rows[0]) != 6:
        raise ValueError("Slurm did not return one allocation for the previous arm")
    job_id, name, state, exit_code, node_list, nodes = rows[0]
    if (job_id, name) != (job, expected_name) or not state.strip():
        raise ValueError("the previous arm must be the completed matching Slurm job for this packet")
    return state, exit_code, node_list, nodes


def completed_hosts(record, run, count):
    state, exit_code, node_list, nodes = record
    if (state, exit_code, nodes) != ("COMPLETED", "0:0", str(count)) or not node_list:
        raise ValueError(f"the previous arm must be the completed matching Slurm job on {count} nodes")
    hosts = run(["scontrol", "show", "hostnames", node_list]).split()
    if len(hosts) != count or len(set(hosts)) != count or not all(NODE_NAME.fullmatch(host) for host in hosts):
        raise ValueError(f"Slurm did not expand the previous arm to {count} distinct hosts")
    return sorted(hosts)


def allocation_hosts(job, expected_name, run=invoke, *, count=NODES):
    return completed_hosts(allocation_record(job, expected_name, run), run, count)


def checked_script(packet, rendered, phase, manifest, *, count=NODES, directives=DIRECTIVES):
    phase_directory = rendered / phase
    script = (phase_directory / "sbatch_script.sh").resolve()
    recipe = (packet / f"{phase}.yaml").read_bytes()
    if (manifest["fileSha256"][f"{phase}.yaml"] != sha256(recipe).hexdigest()
            or (phase_directory / "config.yaml").read_bytes() != recipe):
        raise ValueError("the rendered recipe differs from the sealed capture arm")
    render = json.loads((phase_directory / "render.json").read_bytes())
    if (render["script"], render["total_nodes"], render["heterogeneous"]) != (str(script), count, False):
        raise ValueError(f"render on the submitting login with the sealed homogeneous {count}-node allocation")
    flags = re.findall(r"^#SBATCH --([a-z-]+)=([^\s]+)$", script.read_text(), re.MULTILINE)
    if any([value for key, value in flags if key == flag] != [expected] for flag, expected in directives.items()):
        raise ValueError("the rendered script changes the sealed allocation or walltime")
    return script


def launch_plan(packet, rendered, phase, account, previous_job=None, run=invoke, *, host_only=False):
    raw = (packet / "packet.json").read_bytes()
    manifest = json.loads(raw)
    packet_digest = sha256(raw).hexdigest()
    rubin = manifest.get("kind") == RUBIN_KIND
    if rubin:
        if (manifest.get("allocation") != RUBIN_ALLOCATION or manifest.get("orderedArms") != list(RUBIN_PHASES)
                or manifest.get("armTimeLimit") != RUBIN_TIME or manifest.get("requireSameHosts") is not True
                or manifest.get("paddingSkipEnabled") is not False or host_only):
            raise ValueError("use the sealed observer-only Rubin c504 packet")
        count = RUBIN_ALLOCATION["nodes"]
        directives = {"nodes": str(count), "ntasks": str(RUBIN_ALLOCATION["gpus"]),
                      "ntasks-per-node": str(GPUS_PER_NODE), "segment": str(count), "time": RUBIN_TIME,
                      "partition": "batch"}
        phases = RUBIN_PHASES
        prefix = "dyno-glm-dep16"
    elif (manifest.get("kind") != "glm-c640-capture-packet" or manifest.get("archivedConfigSha256") != BASELINE_SHA
            or manifest.get("allocation") != {"nodes": NODES, "gpus": NODES * GPUS_PER_NODE, "concurrency": 640}
            or manifest.get("armTimeLimit") != ARM_TIME_LIMIT or manifest.get("outputParityJournal") != OUTPUT_DIRECTORY
            or manifest.get("phases") != list(PHASES) or phase not in PHASES):
        raise ValueError("use the sealed four-arm GLM c640 packet")
    else:
        count, directives = NODES, DIRECTIVES
        phases = HOST_PHASES if host_only else PHASES
        prefix = "dyno-glm-c640"
    if not ACCOUNT.fullmatch(account):
        raise ValueError("expected an eligible Slurm account name")
    if phase not in phases:
        raise ValueError("the requested phase is not part of this capture sequence")
    position = phases.index(phase)
    if bool(position) != (previous_job is not None):
        raise ValueError("supply the previous arm's Slurm job ID for every arm after stock-before")
    script = checked_script(packet, rendered, phase, manifest, count=count, directives=directives)
    resources = [f"--account={account}", f"--job-name={phase_name(packet_digest, phase, prefix)}", "--no-requeue"]
    resources.extend(f"--{flag}={value}" for flag, value in directives.items())
    hosts = None
    if previous_job is not None:
        previous_name = phase_name(packet_digest, phases[position - 1], prefix)
        hosts = allocation_hosts(previous_job, previous_name, run, count=count)
        resources.append("--nodelist=" + ",".join(hosts))
    return {"packetSha256": packet_digest, "phase": phase, "previousJob": previous_job, "hosts": hosts,
            **({"sourceBuild": manifest["rheaEngineBuild"]} if rubin else {}),
            "preflight": ["sbatch", "--test-only", *resources, str(script)],
            "submit": ["sbatch", "--parsable", *resources, str(script)]}


def submit_once(plan, receipt, run=invoke):
    with receipt.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            prior = json.loads(receipt.read_bytes())
            if prior["submit"] != plan["submit"]:
                raise ValueError("this rendered arm already has a different submission attempt")
            if "acceptedJob" not in prior:
                raise ValueError("the previous sbatch outcome is uncertain; reconcile the job name with Slurm before retrying")
            return prior
        if build := plan.get("sourceBuild"):
            job = build["jobId"]
            if not JOB_ID.fullmatch(job):
                raise ValueError("the Rubin image needs a numeric Slurm build ID")
            state = run(["sacct", "-X", "--noheader", "--parsable2", "--jobs", job,
                         "--format=JobIDRaw,State%32,ExitCode"]).strip()
            if state != f"{job}|COMPLETED|0:0":
                raise ValueError("the pinned Rubin image build has not completed successfully")
            with Path(build["image"]).open("rb") as image:
                if file_digest(image, "sha256").hexdigest() != build["imageSha256"]:
                    raise ValueError("the Rubin image differs from the checked build receipt")
        result = {**plan, "preflightOutput": run(plan["preflight"]).strip()}
        saved = receipt.with_suffix(".tmp")
        saved.write_bytes(json_bytes(result))
        saved.replace(receipt)
        job_id = run(plan["submit"]).strip().split(";", 1)[0]
        if not JOB_ID.fullmatch(job_id):
            raise ValueError("Slurm submission returned no numeric ID; reconcile with squeue before retrying")
        result["acceptedJob"] = job_id
        saved.write_bytes(json_bytes(result))
        saved.replace(receipt)
        return result


def advance_host_bracket(packet, rendered, account, run=invoke, *, action="show"):
    """Check every outstanding receipt and advance at most one arm of the stock bracket."""
    if action not in {"show", "preflight", "submit"}:
        raise ValueError("unknown host bracket action")
    with (rendered / "host-bracket.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        first = launch_plan(packet, rendered, HOST_PHASES[0], account, host_only=True)
        manifest = json.loads((packet / "packet.json").read_bytes())
        if manifest.get("kind") != "glm-c640-capture-packet":
            raise ValueError("use the sealed GLM c640 packet for this bracket")
        for phase in HOST_PHASES[1:]:
            checked_script(packet, rendered, phase, manifest)
        status = {"kind": "glm-c640-host-bracket", "packetSha256": first["packetSha256"], "completedArms": []}
        previous_job = None
        baseline_hosts = None
        for position, phase in enumerate(HOST_PHASES):
            receipt = rendered / phase / "submission.json"
            plan = first if previous_job is None else launch_plan(
                packet, rendered, phase, account, previous_job, run=run, host_only=True)
            if not receipt.exists():
                if any((rendered / later / "submission.json").exists() for later in HOST_PHASES[position + 1:]):
                    raise ValueError(f"{phase} submission receipt is missing while a later arm already has one")
                pending = {**status, "state": "ready", "phase": phase, "plan": plan}
                if action == "preflight":
                    pending["preflightOutput"] = run(plan["preflight"]).strip()
                if action == "submit":
                    result = submit_once(plan, receipt, run=run)
                    pending.update(state="submitted", jobId=result["acceptedJob"])
                return pending
            saved = json.loads(receipt.read_bytes())
            if any(saved.get(key) != plan[key] for key in ("packetSha256", "phase", "previousJob", "hosts", "submit")):
                raise ValueError(f"{phase} submission receipt belongs to a different bracket or account")
            job = saved.get("acceptedJob")
            if job is None:
                return {**status, "state": "needs_reconciliation", "phase": phase}
            record = allocation_record(job, phase_name(status["packetSha256"], phase), run, allow_missing=True)
            if record is None:
                return {**status, "state": "awaiting_accounting", "phase": phase, "jobId": job}
            state, exit_code, _, _ = record
            if (state, exit_code) != ("COMPLETED", "0:0"):
                terminal = state.split(maxsplit=1)[0].rstrip("+")
                failed = terminal in TERMINAL_FAILURES or terminal == "COMPLETED"
                return {**status, "state": "failed" if failed else "waiting", "phase": phase,
                        "jobId": job, "slurmState": state, "exitCode": exit_code}
            hosts = completed_hosts(record, run, NODES)
            if baseline_hosts is not None and hosts != baseline_hosts:
                raise ValueError(f"{phase} ran on hosts different from the stock-before allocation")
            baseline_hosts = hosts
            previous_job = job
            status["completedArms"].append({"phase": phase, "jobId": job})
        return {**status, "state": "completed", "hosts": baseline_hosts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--rendered", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--phase", choices=tuple(dict.fromkeys((*PHASES, *RUBIN_PHASES))))
    target.add_argument("--advance-host-bracket", action="store_true", help="advance one arm of the verified c640 stock bracket")
    parser.add_argument("--account", required=True)
    parser.add_argument("--previous-job")
    parser.add_argument("--host-only", action="store_true", help="run the host trace between two stock controls")
    parser.add_argument("--action", choices=("show", "preflight", "submit"), default="show")
    args = parser.parse_args()
    if args.advance_host_bracket and (args.previous_job is not None or args.host_only):
        parser.error("the host bracket reads the predecessor from its submission receipt")
    try:
        if args.advance_host_bracket:
            plan = advance_host_bracket(args.packet, args.rendered, args.account, action=args.action)
        else:
            plan = launch_plan(args.packet, args.rendered, args.phase, args.account, args.previous_job, host_only=args.host_only)
            if args.action == "preflight":
                plan["preflightOutput"] = invoke(plan["preflight"]).strip()
            if args.action == "submit":
                plan = submit_once(plan, args.rendered / args.phase / "submission.json")
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.stderr.strip() or str(error)) from error
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
