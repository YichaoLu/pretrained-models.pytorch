#!/usr/bin/env python3
"""Print and save the best trials in the shared SGSB queue root: v001, v002 and the legacy probes together.

Run it in a shell where the v002 r4 env file is loaded:

    "$SGSB_PY" "$SGSB_HOME/v002_top_trials.py"            # top 5
    "$SGSB_PY" "$SGSB_HOME/v002_top_trials.py" --n 10     # top 10

It only reads files: the queue export that the v002 driver refreshes every round, and, for trials that are
still running, their own 2016 files. It never opens the queue database.

Table 1 ranks finished formal seven-year results by the unrounded objective (mean of the five primary
horizon scores at the best common step). Only these count toward the 0.390 target.
Table 2 ranks every trial that already has a full 2016 result by its best 2016 score. It is the early
signal, and the only place where trials that are still running or were pruned after 2016 can appear.
Both tables are also written to one CSV file under logs/ in the run root.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HORIZONS = ['0Q', '1Q', '2Q', '3Q', '1YTTM']
LEGACY_OBJECTIVE = 0.38292640447616577   # legacy LT baseline, seven years; not a trial in this queue
LEGACY_2016 = 0.367521                   # the same baseline's 2016 score
TARGET = 0.390


def owner(row):
    if row['trial_id'].startswith('LEGP_'):
        return 'probe'
    return 'v002' if row.get('campaign_id') == 'sgsb_v002_r4' else 'v001'


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def running_2016(root, row):
    """Best 2016 score of a trial that is still running: its gate file, else its finished 2016 curve."""
    folder = root / 'trials' / row['trial_id'] / 'attempts'
    try:
        gates = sorted(folder.glob('attempt_*/2016_gate.json'))
        if gates:
            gate = json.loads(gates[-1].read_text())
            return float(gate['score_2016_best']), int(gate['best_2016_step']), 'gate file'
        curves = sorted(folder.glob('attempt_*/2016/metrics.jsonl'))
        if curves:
            records = [json.loads(line) for line in curves[-1].read_bytes().split(b'\n')[:-1] if line]
            if records and records[-1]['step'] >= int(row['num_steps']):
                means = [(sum(0.0 if s is None or s != s else s for s in r['scores']) / 5, r['step']) for r in records]
                best = max(means, key=lambda pair: (pair[0], -pair[1]))
                return best[0], best[1], '2016 curve'
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--n', type=int, default=5, help='rows per table')
    parser.add_argument('--root', type=Path, default=os.environ.get('SGSB_ROOT'), help='run root (default $SGSB_ROOT)')
    parser.add_argument('--export', type=Path, help='queue export CSV (default $SGSB_V2_STATE/queue-export.csv)')
    parser.add_argument('--out', type=Path, help='output CSV (default logs/top_trials_<UTC>.csv under the run root)')
    args = parser.parse_args()
    if args.root is None or (args.export is None and not os.environ.get('SGSB_V2_STATE')):
        sys.exit('Load the v002 r4 env file first, or pass --root and --export.')
    export = args.export or Path(os.environ['SGSB_V2_STATE']) / 'queue-export.csv'
    if not export.is_file():
        sys.exit('No queue export found. Create one with:  v2 export --output "$SGSB_V2_STATE/queue-export.csv"')
    age = (time.time() - export.stat().st_mtime) / 60
    csv.field_size_limit(sys.maxsize)
    with export.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    print(f'{len(rows)} trials in the export, written {age:.0f} minutes ago' + (' (older than 30 minutes: is the driver running?)' if age > 30 else ''))
    counts = {}
    for row in rows:
        counts.setdefault(owner(row), {}).setdefault(row['status'], 0)
        counts[owner(row)][row['status']] += 1
    for name in sorted(counts):
        print(f'  {name:<5}', ', '.join(f'{k} {v}' for k, v in sorted(counts[name].items())))

    formal = [r for r in rows if r['formal_complete'] == 'True' and number(r['objective']) is not None]
    formal.sort(key=lambda r: -number(r['objective']))
    early = []
    for row in rows:
        score, step, source = number(row['score_2016_best']), row['best_2016_step'], 'queue export'
        if score is None and row['status'] == 'completed' and row['scope'] == 'proxy' and number(row['objective']) is not None:
            score, step, source = number(row['objective']), row['best_common_step'], '2016-only run'
        if score is None and row['status'] == 'running':
            found = running_2016(args.root, row)
            if found:
                score, step, source = found
        if score is not None:
            early.append((score, step, source, row))
    early.sort(key=lambda item: -item[0])

    print(f'\nTable 1. Best {args.n} formal seven-year results ({len(formal)} finished; target strictly above {TARGET}, legacy LT baseline {LEGACY_OBJECTIVE:.6f})')
    print(f"{'#':>2} {'trial_id':<24} {'owner':<5} {'objective':<19} " + ' '.join(f'{h:>8}' for h in HORIZONS) + f" {'step':>6} {'2016':>8}")
    for i, r in enumerate(formal[:args.n], 1):
        s16 = number(r['score_2016_best'])
        print(f"{i:>2} {r['trial_id']:<24} {owner(r):<5} {r['objective']:<19} " + ' '.join(f"{number(r['score_' + h]):>8.5f}" for h in HORIZONS)
              + f" {r['best_common_step']:>6} " + (f'{s16:>8.5f}' if s16 is not None else f"{'-':>8}"))
    if not formal:
        print('   (none yet)')
    for name in ('v001', 'v002', 'probe'):
        mine = [r for r in formal if owner(r) == name]
        if mine:
            print(f"   best {name:<5} {mine[0]['trial_id']} {mine[0]['objective']}  (rank {formal.index(mine[0]) + 1} of {len(formal)}, {len(mine)} finished)")
        else:
            print(f'   best {name:<5} no finished formal result yet')

    print(f'\nTable 2. Best {args.n} by 2016 score ({len(early)} trials with a full 2016 result; legacy LT baseline {LEGACY_2016})')
    print(f"{'#':>2} {'trial_id':<24} {'owner':<5} {'status':<18} {'2016 best':<19} {'step':>6} {'source':<14} formal objective")
    for i, (score, step, source, r) in enumerate(early[:args.n], 1):
        print(f"{i:>2} {r['trial_id']:<24} {owner(r):<5} {r['status']:<18} {score!r:<19} {str(step):>6} {source:<14} {r['objective'] if r['formal_complete'] == 'True' else '-'}")
    for name in ('v001', 'v002', 'probe'):
        mine = [item for item in early if owner(item[3]) == name]
        if mine:
            print(f"   best {name:<5} {mine[0][3]['trial_id']} {mine[0][0]!r}  (rank {early.index(mine[0]) + 1} of {len(early)}, {len(mine)} with a 2016 result)")
        else:
            print(f'   best {name:<5} no 2016 result yet')

    out = args.out or args.root / 'logs' / f'top_trials_{stamp}.csv'
    fields = ['table', 'rank', 'trial_id', 'owner', 'status', 'scope', 'model', 'objective'] + ['score_' + h for h in HORIZONS] + [
        'best_common_step', 'score_2016_best', 'best_2016_step', 'score_2016_source', 'seed', 'num_steps', 'elapsed_hours', 'idea']
    def record(table, rank, r, s16, step, source):
        done = r['formal_complete'] == 'True'   # objective and horizon scores are filled for seven-year results only
        hours = number(r['elapsed_seconds'])
        return {'table': table, 'rank': rank, 'trial_id': r['trial_id'], 'owner': owner(r), 'status': r['status'], 'scope': r['scope'],
                'model': r['model'], 'objective': r['objective'] if done else '', **{'score_' + h: r['score_' + h] if done else '' for h in HORIZONS},
                'best_common_step': r['best_common_step'] if done else '', 'score_2016_best': '' if s16 is None else repr(s16), 'best_2016_step': step,
                'score_2016_source': source, 'seed': r['seed'], 'num_steps': r['num_steps'],
                'elapsed_hours': round(hours / 3600, 2) if hours else '', 'idea': r['idea']}
    with out.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, r in enumerate(formal[:args.n], 1):
            s16 = number(r['score_2016_best'])
            writer.writerow(record('formal_seven_year', i, r, s16, r['best_2016_step'], 'queue export' if s16 is not None else ''))
        for i, (score, step, source, r) in enumerate(early[:args.n], 1):
            writer.writerow(record('best_2016', i, r, score, step, source))
    print(f'\nSaved both tables to logs/{out.name}' if args.out is None else f'\nSaved both tables to {out.name}')


if __name__ == '__main__':
    main()
