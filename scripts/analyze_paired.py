"""Match prediction exports by original ID and verify paired inputs or a replay."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from scripts.paired_figures import F02_GROUPS, F02_SEVERITIES, render_example_sheets
from src.checkpoints import _atomic_output
from src.config_v2 import DATASET, verify_approval
from src.data import BASE_FOLDER, load_cifar10
from src.evaluate import build_conditions
from src.evaluate_v2 import TEST_SHA256, condition_id, read_condition
from src.utils import sha256_file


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


def _approved_figure_sources(baseline, comparison, approval_path):
    approval = verify_approval(approval_path)
    approval_digest = sha256_file(approval_path)
    sources = []
    for directory in (baseline, comparison):
        manifest = json.loads((directory / 'evaluation_manifest.json').read_text(encoding='utf-8'))
        expected_config = approval['runs'].get(directory.name)
        if (expected_config is None or manifest['run_id'] != directory.name
                or manifest['approval_sha256'] != approval_digest):
            raise ValueError(f'figure source is not an evaluation from the approved matrix: {directory}')
        sources.append((directory, manifest, expected_config))
    return sources


def _verify_figure_provenance(source, condition, summary):
    directory, manifest, expected_config = source
    hashes = manifest['artifacts'][condition]
    if (summary['profile'] != 'core' or summary['run_id'] != manifest['run_id']
            or summary['checkpoint_sha256'] != manifest['checkpoint_sha256']
            or summary['config_hash'] != expected_config
            or summary['normalization_hash'] != DATASET['normalization_sha256']
            or hashes['predictions.npz'] != summary['predictions_sha256']
            or hashes['summary.json'] != sha256_file(directory / condition / 'summary.json')):
        raise ValueError(f'figure source has inconsistent evaluation provenance: {directory}/{condition}')


def _render_verified_figures(rows, destination, models):
    normalization_path = Path(DATASET['normalization_path'])
    root = Path(DATASET['root'])
    if (sha256_file(normalization_path) != DATASET['normalization_sha256']
            or sha256_file(root / BASE_FOLDER / 'test_batch') != TEST_SHA256):
        raise ValueError('figure dataset or normalization differs from the evaluation inputs')
    stats = json.loads(normalization_path.read_text(encoding='utf-8'))['statistics']
    base = load_cifar10(root, train=False)
    render_example_sheets(rows, base, destination, title='Core-v2 approved evaluation',
                          models=models, normalization=stats)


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
    parser.add_argument('--figures', type=Path, help='render one example sheet per F-02 condition')
    parser.add_argument('--approval', type=Path, help='team approval for the evaluated checkpoints')
    args = parser.parse_args(argv)
    if args.replay and any(v is None or v < 0 or not np.isfinite(v) for v in (args.atol, args.rtol)):
        parser.error('replay requires predeclared, finite nonnegative --atol and --rtol')
    if args.differences is not None:
        if not args.replay:
            parser.error('--differences requires --replay')
        if args.differences.resolve() == args.output.resolve():
            parser.error('--differences and --output must be different files')
    if args.figures is not None and (args.replay or args.approval is None):
        parser.error('--figures requires a paired comparison with --approval')
    sources = (_approved_figure_sources(args.baseline, args.comparison, args.approval)
               if args.figures is not None else None)
    ids = np.arange(10000, dtype=np.int64)
    rows = []
    details = []
    models = None
    for condition in build_conditions():
        if not args.replay and condition['severity'] not in F02_SEVERITIES:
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
            input_by_id = {}
            if sources:
                for source, result in zip(sources, (left, right), strict=True):
                    _verify_figure_provenance(source, name, result[0])
                summaries = (left[0], right[0])
                labels = tuple(f"{summary['model_name']} seed {summary['seed']}" for summary in summaries)
                if models is not None and labels != models:
                    raise ValueError('figure models differ between evaluation conditions')
                models = labels
                input_by_id = dict(zip(original_ids, left[4], strict=True))
            groups = paired_groups(original_ids, y, base_logits, right[3])
            for group in F02_GROUPS:
                examples = [row for row in groups if row['group'] == group]
                if examples:
                    if sources:
                        for row in examples[:4]:
                            row['input_sha256'] = input_by_id[row['id']].decode('ascii')
                    rows.extend({'condition': name, 'group_size': len(examples), **row} for row in examples[:4])
                else:
                    rows.append({'condition': name, 'group_size': 0, 'group': group})
    if sources:
        _render_verified_figures(rows, args.figures, models)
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
