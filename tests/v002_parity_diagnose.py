"""Diagnose the runbook section 9 parity data-path failure, then rerun the deployed parity check.

Read-only and CPU-only. It imports the deployed d10 tool (check_v002_parity.py) and the registered
r4 runtime without changing any file.

Steps:
  1. print the dtype and shape of the five base training arrays;
  2. select the same two training dates as the deployed tool;
  3. compare the legacy and research data paths tensor by tensor and say which ones differ;
  4. if the only difference is that the research path holds the float32 rounding of wider
     stored targets, rerun the deployed parity check with the legacy targets cast to float32
     in memory, so that both implementations receive identical inputs.
It exits nonzero when the difference has any other explanation or the rerun fails.
"""
import argparse
import sys
from pathlib import Path


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--source_dir', type=Path, required=True, help='Registered r4 runtime directory.')
    parser.add_argument('--tools_dir', type=Path, required=True, help='Directory holding check_v002_parity.py.')
    parser.add_argument('--cache_dir', type=Path, required=True)
    parser.add_argument('--extension_dir', type=Path, required=True)
    parser.add_argument('--year', type=int, choices=range(2016, 2023), default=2016)
    parser.add_argument('--date_index', type=int)
    parser.add_argument('--max_securities', type=int, default=512)
    return parser.parse_args()


cli = arguments()
sys.path.insert(0, str(cli.tools_dir.resolve()))
sys.path.insert(0, str(cli.source_dir.resolve()))

import numpy as np
import torch

import check_v002_parity as tool

NAMES = ('shared', 'horizon', 'targets', 'padding', 'masks')


def main():
    torch.set_num_threads(4)
    arrays = {'train_' + key: np.load(cli.cache_dir / f'train_{key}_{cli.year}.npy', mmap_mode='r')
              for key in ('indices', 'masks', 'shared_features', 'horizon_features', 'targets')}
    print('1. Base training arrays for', cli.year)
    for name, value in arrays.items():
        print(f'   {name}: dtype {value.dtype}, shape {value.shape}')

    selected = tool.training_pair(arrays['train_indices'], arrays['train_masks'], cli.date_index, cli.max_securities)
    indices = arrays['train_indices'][selected]
    start, end = int(indices[0, 0]), int(indices[-1, 1])
    print(f'2. Training date indices {selected}, {end - start} rows, securities by date {(indices[:, 1] - indices[:, 0]).tolist()}')

    stored = np.asarray(arrays['train_targets'][start:end])
    valid = np.asarray(arrays['train_masks'][start:end])
    rounded = stored.astype(np.float32)
    print('3. Stored targets on these rows, by task column:')
    print('   column  valid_rows  nonfinite  changed_by_float32_cast  max_abs_change')
    for j in range(stored.shape[1]):
        changed = stored[:, j] != rounded[:, j].astype(stored.dtype)
        gap = np.abs(stored[:, j].astype(np.float64) - rounded[:, j].astype(np.float64))
        print(f'   {j:6d}  {int(valid[:, j].sum()):10d}  {int((~np.isfinite(stored[:, j])).sum()):9d}  '
              f'{int(changed.sum()):23d}  {float(np.nanmax(gap)) if len(gap) else 0.0:14.3e}')
    for key in ('shared_features', 'horizon_features'):
        block = np.asarray(arrays['train_' + key][start:end])
        print(f'   train_{key}: nonfinite values on these rows {int((~np.isfinite(block)).sum())}')

    research_config = tool.replica()
    legacy = tool.TrainDataset(*(arrays['train_' + key][start:end]
                                 for key in ('shared_features', 'horizon_features', 'targets', 'masks')), indices - start)
    research = tool.ResearchDataset(arrays, research_config, cli.extension_dir, cli.year, 'train')
    old = tool.train_collate_fn([legacy[i] for i in range(len(indices))])
    new = tool.research_collate_fn([research[i] for i in selected])
    new = (new['shared'], new['horizon'], new['targets'].flatten(0, 1), new['padding'], new['masks'].flatten(0, 1))
    print('4. Legacy and research data paths, tensor by tensor (the deployed tool requires torch.equal for all five):')
    equal, equal_after_cast = {}, {}
    for name, a, b in zip(NAMES, old, new):
        equal[name] = bool(torch.equal(a, b))
        equal_after_cast[name] = equal[name]
        line = f'   {name}: legacy {a.dtype} {tuple(a.shape)}, research {b.dtype} {tuple(b.shape)}, torch.equal {equal[name]}'
        if not equal[name] and a.shape == b.shape:
            equal_after_cast[name] = bool(torch.equal(a.to(b.dtype), b))
            differs = a.double() != b.double()
            line += (f'; differing elements {int(differs.sum())} of {differs.numel()}, '
                     f'max abs difference {float((a.double() - b.double()).abs().nan_to_num(nan=float("inf")).max()):.3e}, '
                     f'equal after casting legacy to {b.dtype}: {equal_after_cast[name]}')
            if name == 'targets':
                line += f', differing elements by column {differs.sum(dim=0).tolist()}'
                masked = new[4]
                line += f', of which on valid entries {int((differs & masked).sum())}'
        print(line)

    others_equal = all(equal[name] for name in NAMES if name != 'targets')
    if all(equal.values()):
        print('DIAGNOSIS: all five tensors are equal here; the deployed failure was not reproduced.')
        return 1
    if not (others_equal and equal_after_cast['targets'] and old[2].dtype != new[2].dtype):
        print('DIAGNOSIS: the difference is NOT explained by float32 rounding of the stored targets. Stop and report.')
        return 1
    print(f'DIAGNOSIS: rows, feature columns, padding and masks are identical. The only difference is the target dtype: '
          f'the cache stores {arrays["train_targets"].dtype}, the legacy path keeps it, and the research path reads float32. '
          f'The research targets equal the float32 rounding of the stored targets exactly.')

    print('5. Rerunning the deployed parity check with the legacy targets cast to float32 in memory:')
    original = tool.train_collate_fn

    def collate_with_float32_targets(batch):
        shared, horizon, targets, padding, masks = original(batch)
        return shared, horizon, targets.float(), padding, masks

    tool.train_collate_fn = collate_with_float32_targets
    tool.main(argparse.Namespace(cache_dir=cli.cache_dir, extension_dir=cli.extension_dir, year=cli.year,
                                 date_index=cli.date_index, max_securities=cli.max_securities))
    print('RESULT: parity passed with float32 legacy targets (deployed model, loss and gradient checks unchanged).')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
