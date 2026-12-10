"""Screen the slow KV pool read windows in the archived GLM c640 run."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
from zipfile import ZipFile

from dynosim.capture import json_bytes, sha256
from . import audit_glm_c640 as audit
from .check_glm_pair_witness import LEAN


NS = 1_000_000_000
MS = 1_000_000
TARGET = 8_110_000_000
CUTS_MS = (1_000, 2_000, 5_000)
LOG_PAD_NS = NS
REFERENCE = Path(__file__).with_name('results') / 'glm53-c640-serving-trace-tail.json'


def pool_log_windows(path):
    bounds, windows = {}, []
    with path.open(errors='replace') as stream:
        for line in stream:
            if not (match := audit.POOL_STATS.search(line)):
                continue
            time, rank, loads, _failed, _bytes, _wait, _wait_max, _mean, high, *_ = match.groups()
            at = int(datetime.strptime(time, '%m/%d/%Y-%H:%M:%S').replace(tzinfo=timezone.utc).timestamp()) * NS
            if rank in bounds:
                start, prior = bounds[rank]
                if at <= prior:
                    raise ValueError('pool rank windows must advance in one startup session')
                bounds[rank] = start, at
                maximum = int(Decimal(high) * MS)
                if int(loads) and maximum:
                    windows.append((prior, at, maximum))
            else:
                bounds[rank] = at, at
    if set(bounds) != {'0', '1', '2', '3'} or any(start == end for start, end in bounds.values()):
        raise ValueError('expected complete pool window headers on four prefill ranks')
    return (max(start for start, _ in bounds.values()) + LOG_PAD_NS,
            min(end for _, end in bounds.values()) - LOG_PAD_NS), windows


def union(intervals):
    combined = []
    for start, end in sorted(intervals):
        if combined and start <= combined[-1][1]:
            earlier, later = combined[-1]
            combined[-1] = earlier, max(end, later)
        else:
            combined.append((start, end))
    return combined


def screen(outcomes, intervals, reports, measured, cutoff_ms, lean):
    windows, stats = {}, {}
    for worker, (support, ranks) in reports.items():
        slow = [(start, end, high) for start, end, high in ranks if high > cutoff_ms * MS]
        # Max read time is recorded when the load finishes. Include the earlier time it may have been reading.
        linked = union((start - high - LOG_PAD_NS, end + LOG_PAD_NS) for start, end, high in slow)
        windows[worker] = support, linked
        inside = [(start, end, high) for start, end, high in slow if measured[0] < end and start < measured[1]]
        stats[worker] = {'anomalousRankWindows': len(inside), 'maxReadNs': max((row[2] for row in inside), default=None),
                         'paddedAnomalyWindowNs': sum(max(0, min(measured[1], end) - max(measured[0], start))
                                                      for start, end in linked)}

    run_max_ns = max(row['clientTtftNs'] for row in outcomes.values())
    observed, padded = [], []
    totals = Counter()
    for offer, row in outcomes.items():
        elapsed = row['clientTtftNs']
        known, complete, overlapping = False, False, False
        if span := intervals.get(offer):
            worker, first, last = span
            (start, end), suspicious = windows[worker]
            complete = start <= first < last <= end
            overlapping = any(first < until and since < last for since, until in suspicious)
            known = complete or overlapping
            totals['offersWithAnyWindowOverlap'] += overlapping
            totals['offersWithNoFullPoolCoverage'] += not complete
            stats[worker]['offersWithAnyWindowOverlap'] = stats[worker].get('offersWithAnyWindowOverlap', 0) + overlapping
        prefill = row['stages']['prefillGenerateNs'] if row['stages'] else elapsed
        observed_credit = prefill if overlapping else 0
        # Even requests beyond the logged coverage get the full available interval in this optimistic case.
        padded_credit = observed_credit if known else prefill
        base = {'offerId': offer, 'clientTtftNs': elapsed, 'decodeBudgetNs': 0}
        observed.append({**base, 'prefillBudgetNs': observed_credit})
        padded.append({**base, 'prefillBudgetNs': padded_credit})

    results = {}
    longest = max(high for _, ranks in reports.values() for _, _, high in ranks)
    caps = sorted({250_000_000, 500_000_000, NS, 2 * NS, 5 * NS, longest, run_max_ns})
    for name, offers in (('observedWindows', observed), ('includingUncoveredOffers', padded)):
        payload = {'schemaVersion': 1, 'kind': 'serving-stage-advance', 'targetNs': TARGET,
                   'offers': offers, 'prefillCapsNs': caps, 'decodeCapsNs': [0]}
        verdict = audit.check(lean, payload, 'accepted', command='check-serving-stage-advance')
        details = verdict['details']['screen']
        # Recalculate the full-incidence screen from the raw budgets, including baseline on-time offers.
        revised = sorted(row['clientTtftNs'] - row['prefillBudgetNs'] for row in offers)
        crossing = sum(row['clientTtftNs'] > TARGET >= row['clientTtftNs'] - row['prefillBudgetNs'] for row in offers)
        checked = details['decodeCases'][0]['prefillAfterDecode']
        full = next(cap for cap in checked['caps'] if cap['capNs'] == run_max_ns)
        if (checked['maximumAdditionalCrossings'], full['optimisticP90Ns']) != (
                crossing, revised[(90 * len(revised) + 99) // 100 - 1]):
            raise ValueError('Lean and the archived pool window replay disagree')
        results[name] = {'leanInputSha256': sha256(json_bytes(payload)), 'leanVerdict': verdict}
    return {'readThresholdMs': cutoff_ms, 'longestReadAcrossAllRankLogsNs': longest,
            'windowCoverage': dict(totals), 'workers': stats, **results}


def read_prefill_archive(archive):
    reference = json.loads(REFERENCE.read_bytes())
    extracted = archive / 'extracted'
    client, trace = archive / 'client.zip', extracted / 'otel/traces.jsonl'
    paths = sorted(extracted.glob('*_prefill_w?.out'))
    worker_zero, = (path for path in paths if path.name.endswith('_prefill_w0.out'))
    logs = audit.prefill_logs(worker_zero, [path for path in paths if path != worker_zero])
    raw = {'client': audit.sha256(client), 'trace': audit.sha256(trace),
           **{worker: audit.sha256(path) for worker, path in logs.items()}}
    expected = reference['inputSha256']
    if raw != {'client': expected['client'], 'trace': expected['trace'], 'prefillWorker0': expected['prefill_log'],
               **reference['prefillPeerLogsSha256']}:
        raise ValueError('expected the pinned c640 archive and original prefill pool logs')
    outcomes, phases = audit.clients(client)
    with ZipFile(client) as zipped:
        window = json.loads(zipped.read(audit.PROFILE_WINDOW), parse_float=Decimal)
    measured = tuple(round(window[f'benchmark_{edge}_time_unix'] * NS) for edge in ('start', 'end'))
    groups, _ = audit.traces(trace, outcomes)
    attempts = {}
    coverage, placement = audit.correlate(groups, outcomes, audit.prefill_endpoints(logs), attempts=attempts)
    if (len(outcomes), phases['warmup'], coverage, placement) != (
            92_272, 7_085, reference['clientJoinCoverage'], reference['prefillPlacementCoverage']):
        raise ValueError('archived clients, phase boundary, or attempt joins changed')
    intervals = {}
    for (trace_id, _), attempt in attempts.items():
        offer = attempt['externalId']
        span, = groups[trace_id][('engine.generate', 'prefill')]
        worker = outcomes[offer]['prefillWorker']
        if offer in intervals or span.span_id != attempt['prefillSpanId']:
            raise ValueError('the prefill window lacks a unique winning request')
        intervals[offer] = worker, span.start, span.end
    return reference, logs, raw, measured, outcomes, intervals


def qualify(archive, lean):
    reference, logs, raw, measured, outcomes, intervals = read_prefill_archive(archive)
    reports = {worker: pool_log_windows(path) for worker, path in logs.items()}
    return {'schemaVersion': 1, 'kind': 'glm-c640-pool-read-tail-screen', 'archivedSlurmJobId': reference['slurmJobId'],
            'measurementScope': 'Real archived rank-window counters and client offers, with optimistic direct prefill replay',
            'targetNs': TARGET, 'profiledOffers': len(outcomes), 'joinedPrefillSpans': len(intervals),
            'logClockPaddingNs': LOG_PAD_NS, 'rawInputSha256': raw,
            'screens': [screen(outcomes, intervals, reports, measured, cutoff, lean) for cutoff in CUTS_MS]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--lean', type=Path, default=LEAN)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.archive, args.lean)))


if __name__ == '__main__':
    main()
