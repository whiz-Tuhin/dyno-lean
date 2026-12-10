"""Check direct first-token headroom in the archived c640 pool executor timers."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import re

from dynosim.capture import json_bytes, sha256
from . import audit_glm_c640 as audit
from .audit_glm_c640_pool_tail import LOG_PAD_NS, MS, NS, TARGET, read_prefill_archive
from .check_glm_pair_witness import LEAN


TIMER_FIELDS = ' | executor thread, calls/total ms/longest ms: '
TIMER = re.compile(r'([a-z_]+) (\d+)/(\d+\.\d+)/(\d+\.\d+)')
SCOPES = ('poll_orders', 'poll_reports', 'release')


def timer_windows(path):
    bounds, windows = {}, []
    with path.open(errors='replace') as stream:
        for line in stream:
            if not (match := audit.POOL_STATS.search(line)):
                continue
            time, rank, *_ = match.groups()
            at = int(datetime.strptime(time, '%m/%d/%Y-%H:%M:%S').replace(tzinfo=timezone.utc).timestamp()) * NS
            if rank not in bounds:
                bounds[rank] = at, at
                continue
            start, prior = bounds[rank]
            if at <= prior:
                raise ValueError('executor timer windows must advance within the archived rank log')
            bounds[rank] = start, at
            fields = line.strip().split(TIMER_FIELDS, 1)
            if len(fields) != 2:
                raise ValueError('native pool summary is missing the executor timers')
            entries = fields[1].split(', ') if fields[1] else []
            amounts = {}
            for entry in entries:
                timer = TIMER.fullmatch(entry)
                if not timer or timer[1] in amounts:
                    raise ValueError('invalid or repeated native executor timer')
                name, count, total, peak = timer.groups()
                total, peak = (int(Decimal(value) * MS) for value in (total, peak))
                if peak > total or not int(count) and total:
                    raise ValueError('native executor timer exceeds its call sum')
                amounts[name] = (int(count), total, peak)
            windows.append((prior, at, amounts))
    if set(bounds) != {'0', '1', '2', '3'} or any(start == end for start, end in bounds.values()):
        raise ValueError('executor timer windows are missing one of the prefill ranks')
    return (max(start for start, _ in bounds.values()) + LOG_PAD_NS,
            min(end for _, end in bounds.values()) - LOG_PAD_NS), windows


def screen(outcomes, intervals, timers, measured, name, lean):
    workers, budgets = {}, {}
    for worker, (support, windows) in timers.items():
        # Use each scope on its own. Some timers are nested within other entries in the native log.
        measured_values = [fields[name] for start, end, fields in windows
                           if measured[0] + LOG_PAD_NS <= start < end <= measured[1] - LOG_PAD_NS and name in fields]
        workers[worker] = {'calls': sum(row[0] for row in measured_values),
                           'elapsedRankNs': sum(row[1] for row in measured_values),
                           'maxOneCallNs': max((row[2] for row in measured_values), default=0)}
        # Include the entire timer bucket even when only part of it overlaps a request.
        budgets[worker] = support, [(start - LOG_PAD_NS, end + LOG_PAD_NS, fields[name][1] + MS // 20)
                                    for start, end, fields in windows if name in fields and fields[name][0]]
    observations = []
    coverage = Counter()
    for offer, row in outcomes.items():
        elapsed = row['clientTtftNs']
        full = row['stages']['prefillGenerateNs'] if row['stages'] else elapsed
        budget = full
        if span := intervals.get(offer):
            worker, first, last = span
            (start, end), windows = budgets[worker]
            if start <= first < last <= end:
                budget = min(full, sum(value for low, high, value in windows if low < last and first < high))
                coverage['logCoveredOffers'] += 1
        observations.append({'offerId': offer, 'clientTtftNs': elapsed, 'prefillBudgetNs': budget, 'decodeBudgetNs': 0})

    longest = max(row['maxOneCallNs'] for row in workers.values())
    full_cap = max(row['clientTtftNs'] for row in outcomes.values())
    caps = sorted({max(1, longest), NS // 4, NS // 2, NS, 2 * NS, full_cap})
    payload = {'schemaVersion': 1, 'kind': 'serving-stage-advance', 'targetNs': TARGET, 'offers': observations,
               'prefillCapsNs': caps, 'decodeCapsNs': [0]}
    verdict = audit.check(lean, payload, 'accepted', command='check-serving-stage-advance')
    details = verdict['details']['screen']['decodeCases'][0]['prefillAfterDecode']
    for case in details['caps']:
        revised = sorted(row['clientTtftNs'] - min(case['capNs'], row['prefillBudgetNs']) for row in observations)
        crossing = sum(row['clientTtftNs'] > TARGET >= row['clientTtftNs'] - min(case['capNs'], row['prefillBudgetNs'])
                       for row in observations)
        if (case['additionalCrossings'], case['optimisticP90Ns']) != (crossing, revised[(90 * len(revised) + 99) // 100 - 1]):
            raise ValueError('Lean and native timer replay disagree about the p90 cutoff')
    return {'timer': name, 'workers': workers, 'logCoveredOffers': coverage['logCoveredOffers'],
            'uncoveredOffersGrantedFullPrefill': len(outcomes) - coverage['logCoveredOffers'],
            'fullTimerCapNs': full_cap, 'maxOneCallNs': longest, 'leanInputSha256': sha256(json_bytes(payload)),
            'leanVerdict': verdict}


def qualify(archive, lean):
    reference, logs, raw, measured, outcomes, intervals = read_prefill_archive(archive)
    timers = {worker: timer_windows(path) for worker, path in logs.items()}
    return {'schemaVersion': 1, 'kind': 'glm-c640-pool-control-screen', 'archivedSlurmJobId': reference['slurmJobId'],
            'measurementScope': 'Archived executor-rank timers and client offers with optimistic direct prefill replay',
            'rawInputSha256': raw, 'targetNs': TARGET, 'profiledOffers': len(outcomes), 'logClockPaddingNs': LOG_PAD_NS,
            'screens': [screen(outcomes, intervals, timers, measured, name, lean) for name in SCOPES]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--lean', type=Path, default=LEAN)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.archive, args.lean)))


if __name__ == '__main__':
    main()
