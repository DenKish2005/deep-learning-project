"""Match prediction exports by original ID and verify paired inputs or a replay."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from src.evaluate import build_conditions
from src.evaluate_v2 import condition_id, read_condition
from src.checkpoints import _atomic_output


def compare_inputs(left, right):
    first, ids, y, _, hashes = left
    second, other_ids, other_y, _, other_hashes = right
    if (first['condition_hash'] != second['condition_hash'] or not np.array_equal(ids, other_ids)
            or not np.array_equal(y, other_y) or not np.array_equal(hashes, other_hashes)):
        raise ValueError('paired rows have different inputs, targets or original IDs')


def paired_groups(ids, y, baseline_logits, other_logits):
    base = baseline_logits.argmax(axis=1)
    other = other_logits.argmax(axis=1)
    correct0, correct1 = base == y, other == y
    group = np.select((~correct0 & correct1, correct0 & ~correct1, ~correct0 & ~correct1),
                      ('corrected', 'harmed', 'both_wrong'), default='both_correct')
    return [{'id': int(ids[i]), 'target': int(y[i]), 'baseline_prediction': int(base[i]),
             'comparison_prediction': int(other[i]), 'group': str(group[i]),
             'baseline_logits': baseline_logits[i].tolist(),
             'comparison_logits': other_logits[i].tolist()} for i in np.argsort(ids)]


def replay_differences(left, right, *, atol, rtol):
    base, ids, y, logits, hashes = left
    replay, other_ids, other_y, other_logits, other_hashes = right
    if base['checkpoint_sha256'] != replay['checkpoint_sha256']:
        raise ValueError('independent replay must score the same checkpoint')
    if not np.array_equal(ids, other_ids):
        raise ValueError('independent replay returned different original IDs')
    labels = logits.argmax(axis=1) != other_logits.argmax(axis=1)
    both = np.abs(other_logits.astype(np.float64) - logits)
    return {'n': len(ids), 'condition_hash_equal': base['condition_hash'] == replay['condition_hash'],
            'input_hash_mismatches': int((hashes != other_hashes).sum()),
            'target_mismatches': int((y != other_y).sum()), 'label_mismatches': int(labels.sum()),
            'logits_outside_tolerance': int((both > atol + rtol * np.abs(logits)).sum()),
            'max_absolute_logit_difference': float(both.max())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--atol', type=float)
    parser.add_argument('--rtol', type=float)
    args = parser.parse_args(argv)
    if args.replay and any(v is None or v < 0 or not np.isfinite(v) for v in (args.atol, args.rtol)):
        parser.error('replay requires predeclared, finite nonnegative --atol and --rtol')
    ids = np.arange(10000, dtype=np.int64)
    rows = []
    for condition in build_conditions():
        if not args.replay and condition['severity'] not in (3, 5):
            continue
        name = condition_id(condition)
        left = read_condition(args.baseline / name, condition, ids)
        right = read_condition(args.comparison / name, condition, ids)
        if args.replay:
            rows.append({'condition': name, 'atol': args.atol, 'rtol': args.rtol,
                         **replay_differences(left, right, atol=args.atol, rtol=args.rtol)})
        else:
            compare_inputs(left, right)
            _, original_ids, y, base_logits, _ = left
            groups = paired_groups(original_ids, y, base_logits, right[3])
            for group in ('corrected', 'harmed', 'both_wrong', 'both_correct'):
                examples = [row for row in groups if row['group'] == group]
                if examples:
                    rows.extend({'condition': name, 'group_size': len(examples), **row} for row in examples[:4])
                else:
                    rows.append({'condition': name, 'group_size': 0, 'group': group})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with _atomic_output(args.output, 'w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    if args.replay and any(
        not row['condition_hash_equal'] or any(row[key] for key in ('input_hash_mismatches',
        'target_mismatches', 'label_mismatches', 'logits_outside_tolerance')) for row in rows
    ):
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
