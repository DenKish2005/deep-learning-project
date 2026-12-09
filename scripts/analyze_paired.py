"""Match prediction exports by original ID and verify paired inputs or a replay."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from src.evaluate import build_conditions
from src.evaluate_v2 import condition_id, read_condition
from src.checkpoints import _atomic_output


REPLAY_DETAIL_FIELDS = (
    'condition', 'id', 'baseline_input_sha256', 'replay_input_sha256',
    'baseline_target', 'replay_target', 'baseline_prediction', 'replay_prediction',
    'logit_classes_outside_tolerance', 'max_absolute_logit_difference',
)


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


def replay_differences(left, right, *, atol, rtol, details=None):
    base, ids, y, logits, hashes = left
    replay, other_ids, other_y, other_logits, other_hashes = right
    if base['checkpoint_sha256'] != replay['checkpoint_sha256']:
        raise ValueError('independent replay must score the same checkpoint')
    if not np.array_equal(ids, other_ids):
        raise ValueError('independent replay returned different original IDs')
    baseline_labels, replay_labels = logits.argmax(axis=1), other_logits.argmax(axis=1)
    label_mismatch = baseline_labels != replay_labels
    input_mismatch, target_mismatch = hashes != other_hashes, y != other_y
    delta = np.abs(other_logits.astype(np.float64) - logits)
    outside = delta > atol + rtol * np.abs(logits.astype(np.float64))
    if details is not None:
        mismatched_ids = np.flatnonzero(input_mismatch | target_mismatch | label_mismatch
                                       | outside.any(axis=1))
        for i in mismatched_ids:
            details.append({
                'id': int(ids[i]),
                'baseline_input_sha256': hashes[i].decode('ascii'),
                'replay_input_sha256': other_hashes[i].decode('ascii'),
                'baseline_target': int(y[i]),
                'replay_target': int(other_y[i]),
                'baseline_prediction': int(baseline_labels[i]),
                'replay_prediction': int(replay_labels[i]),
                'logit_classes_outside_tolerance': np.flatnonzero(outside[i]).tolist(),
                'max_absolute_logit_difference': float(delta[i].max()),
            })
    return {'n': len(ids), 'condition_hash_equal': base['condition_hash'] == replay['condition_hash'],
            'input_hash_mismatches': int(input_mismatch.sum()),
            'target_mismatches': int(target_mismatch.sum()), 'label_mismatches': int(label_mismatch.sum()),
            'logits_outside_tolerance': int(outside.sum()),
            'max_absolute_logit_difference': float(delta.max())}


def _write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with _atomic_output(path, 'w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--atol', type=float)
    parser.add_argument('--rtol', type=float)
    parser.add_argument('--differences', type=Path,
                        help='in replay mode, write a CSV row for each mismatched original ID')
    args = parser.parse_args(argv)
    if args.replay and any(v is None or v < 0 or not np.isfinite(v) for v in (args.atol, args.rtol)):
        parser.error('replay requires predeclared, finite nonnegative --atol and --rtol')
    if args.differences is not None:
        if not args.replay:
            parser.error('--differences requires --replay')
        if args.differences.resolve() == args.output.resolve():
            parser.error('--differences and --output must be different files')
    ids = np.arange(10000, dtype=np.int64)
    rows = []
    details = []
    for condition in build_conditions():
        if not args.replay and condition['severity'] not in (3, 5):
            continue
        name = condition_id(condition)
        left = read_condition(args.baseline / name, condition, ids)
        right = read_condition(args.comparison / name, condition, ids)
        if args.replay:
            condition_details = [] if args.differences else None
            rows.append({'condition': name, 'atol': args.atol, 'rtol': args.rtol,
                         'checkpoint_sha256': left[0]['checkpoint_sha256'],
                         'baseline_environment_id': left[0]['environment_id'],
                         'replay_environment_id': right[0]['environment_id'],
                         **replay_differences(left, right, atol=args.atol, rtol=args.rtol,
                                             details=condition_details)})
            if condition_details:
                details.extend({'condition': name, **row} for row in condition_details)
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
    _write_csv(args.output, rows, list(dict.fromkeys(key for row in rows for key in row)))
    if args.differences is not None:
        _write_csv(args.differences, details, REPLAY_DETAIL_FIELDS)
    if args.replay and any(
        not row['condition_hash_equal'] or any(row[key] for key in ('input_hash_mismatches',
        'target_mismatches', 'label_mismatches', 'logits_outside_tolerance')) for row in rows
    ):
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
