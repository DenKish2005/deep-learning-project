"""Rebuild historical F-02 effects and inspect original or replayed V1 predictions."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from scripts.analyze_paired import paired_groups
from scripts.paired_figures import F02_GROUPS, F02_SEVERITIES, example_pixels, render_example_sheets
from src.corruption_policy_v2 import FAMILIES
from src.data import (CLASSES, PARTITION_SIZE, _read_partition, load_cifar10,
                      validate_normalization, verify_cifar10_files)
from src.evaluate import (EvaluationProvenance, _EVAL_SEED, _apply_test_corruption,
                          _condition_hash, _input_digest, build_conditions)
from src.utils import json_sha256, sha256_file


SOURCE = Path('report/core_v1/raw_results.csv')
OUT = Path('report/core_v2/tables')
NORMALIZATION = Path('data/splits/normalization.json')
F02_CONDITIONS = {f"{condition['corruption']}-s{condition['severity']}": condition
                  for condition in build_conditions() if condition['severity'] in F02_SEVERITIES}


def historical_headroom(source=SOURCE):
    rows = pd.read_csv(source)
    rows = rows[rows['corruption'].isin(FAMILIES)]
    keys = ['model_name', 'seed', 'corruption', 'severity']
    expected = {(model, seed, family, severity) for model in ('clean_cnn', 'robust_cnn')
                for seed in (42, 123, 2026) for family in FAMILIES for severity in range(1, 6)}
    if rows.duplicated(keys).any() or set(rows[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError('historical results are incomplete or contain duplicate conditions')
    values = rows[['n_correct', 'n_samples', 'accuracy']]
    if not np.allclose(values['n_correct'] / values['n_samples'], values['accuracy'], atol=1e-15, rtol=0):
        raise ValueError('historical accuracy does not agree with saved counts')
    by_seed = rows.pivot_table(index=['corruption', 'seed'], columns='model_name',
                               values='accuracy', aggfunc='mean').reset_index()
    overall = by_seed.groupby('corruption')[['clean_cnn', 'robust_cnn']].mean().reset_index()
    combined = pd.concat((by_seed, overall.assign(seed='mean')), ignore_index=True)
    combined['headroom_pp'] = 100 * (1 - combined['clean_cnn'])
    combined['gain_pp'] = 100 * (combined['robust_cnn'] - combined['clean_cnn'])
    combined['relative_error_reduction_pct'] = 100 * combined['gain_pp'] / combined['headroom_pp']
    return combined.rename(columns={'clean_cnn': 'baseline_accuracy', 'robust_cnn': 'robust_accuracy'})


def _examples_for_condition(condition, ids, targets, clean, robust):
    groups = paired_groups(ids, targets, clean, robust)
    examples = []
    for group in F02_GROUPS:
        members = [row for row in groups if row['group'] == group]
        examples.extend({'condition': condition, 'group_size': len(members), **row}
                        for row in members[:4] or [{'group': group}])
    return examples


def audit_replay(replay, source=SOURCE):
    evidence = []
    examples = []
    predictions = {}
    with Path(source).open(encoding='utf-8', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if int(row['seed']) == 42]
    for row in rows:
        run = row['run_id']
        condition = f"{row['corruption']}-s{row['severity']}"
        original = Path(row['predictions_path'])
        original_valid = original.is_file() and sha256_file(original) == row['predictions_sha256']
        summary_path = replay / 'metrics' / run / f'{condition}.json'
        recorded = json.loads(summary_path.read_text(encoding='utf-8'))
        rebuilt = replay / 'predictions' / run / f'{condition}.npz'
        digest = sha256_file(rebuilt)
        if (digest != recorded['predictions_sha256']
                or recorded['checkpoint_sha256'] != row['checkpoint_sha256']
                or recorded['config_hash'] != row['config_hash']
                or recorded['corruption'] != row['corruption']
                or int(recorded['severity']) != int(row['severity'])):
            raise ValueError(f'replayed predictions do not match provenance: {run}/{condition}')
        evidence.append({
            'model_name': row['model_name'], 'run_id': run, 'condition': condition,
            'checkpoint_sha256': row['checkpoint_sha256'], 'config_hash': row['config_hash'],
            'original_npz_available_and_verified': original_valid,
            'original_npz_sha256': row['predictions_sha256'], 'replay_npz_sha256': digest,
            'original_condition_hash': row['condition_hash'], 'replay_condition_hash': recorded['condition_hash'],
            'original_accuracy': float(row['accuracy']), 'replay_accuracy': recorded['accuracy'],
            'n_correct_delta': recorded['n_correct'] - int(row['n_correct']),
            'original_environment_id': row['environment_id'], 'replay_environment_id': recorded['environment_id'],
        })
        if int(row['severity']) in F02_SEVERITIES:
            with np.load(rebuilt, allow_pickle=False) as npz:
                predictions[condition, row['model_name']] = (
                    recorded['condition_hash'], npz['indices'], npz['targets'], npz['logits'])

    for condition in sorted({key[0] for key in predictions}):
        digest0, ids, y, clean = predictions[condition, 'clean_cnn']
        digest1, other_ids, other_y, robust = predictions[condition, 'robust_cnn']
        if (digest0 != digest1 or not np.array_equal(ids, other_ids) or not np.array_equal(y, other_y)
                or not np.array_equal(ids, np.arange(10000))):
            raise ValueError(f'nonmatching replay inputs for {condition}')
        examples.extend(_examples_for_condition(condition, ids, y, clean, robust))
    return pd.DataFrame(evidence), pd.DataFrame(examples)


def _original_rows(source, conditions):
    rows = {}
    models = ('clean_cnn', 'robust_cnn')
    expected = {(name, model) for name in conditions for model in models}
    with source.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            name = f"{row['corruption']}-s{row['severity']}"
            key = name, row['model_name']
            if row['seed'] != '42' or key not in expected:
                continue
            if (key in rows or row['profile'] != 'core' or row['status'] != 'complete'
                    or int(row['n_samples']) != PARTITION_SIZE[False]
                    or int(row['eval_seed']) != _EVAL_SEED):
                raise ValueError(f'invalid or duplicate original result: {key}')
            rows[key] = row
    if missing := expected - rows.keys():
        raise ValueError(f'missing original results: {sorted(missing)}')
    return {name: tuple(rows[name, model] for model in models) for name in conditions}


def _read_original_prediction(row, targets):
    path = Path(row['predictions_path'])
    if not path.is_file() or sha256_file(path) != row['predictions_sha256']:
        raise ValueError(f'original prediction SHA-256 mismatch or missing file: {path}')
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != {'indices', 'targets', 'logits'}:
            raise ValueError(f'invalid original prediction fields: {path}')
        ids, labels, logits = (saved[key] for key in ('indices', 'targets', 'logits'))
    if (ids.dtype != np.int64 or not np.array_equal(ids, np.arange(len(targets)))
            or labels.dtype != np.int64 or not np.array_equal(labels, targets)
            or logits.dtype != np.float32 or logits.shape != (len(targets), len(CLASSES))
            or not np.isfinite(logits).all()):
        raise ValueError(f'original predictions disagree with the verified test partition: {path}')
    n_correct = np.count_nonzero(logits.argmax(axis=1) == targets)
    if n_correct != int(row['n_correct']) or n_correct / len(targets) != float(row['accuracy']):
        raise ValueError(f'original predictions disagree with the published accuracy: {path}')
    return ids, logits


def _reconstructed_condition_hash(condition, row, base, ids, targets, normalization):
    provenance = EvaluationProvenance(
        run_id=row['run_id'], model_name=row['model_name'], seed=int(row['seed']),
        dataset=row['dataset'], checkpoint_sha256=row['checkpoint_sha256'],
        config_hash=row['config_hash'], split_hash=row['split_hash'],
        normalization_hash=row['normalization_hash'], git_sha=row['git_sha'],
        environment_id=row['environment_id'],
    )
    mean = torch.tensor(normalization['mean'], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(normalization['std'], dtype=torch.float32).view(3, 1, 1)
    digests = []
    for original_id, raw in zip(ids.tolist(), base.data, strict=True):
        pixel = torch.from_numpy(raw.copy()).permute(2, 0, 1).contiguous().to(torch.float32).div_(255.)
        corrupted = _apply_test_corruption(pixel, original_id, condition['corruption'], condition['severity'])
        digests.append(_input_digest(corrupted, (corrupted - mean) / std))
    return _condition_hash(condition, provenance, ids, targets, digests)


def analyze_originals(source, output, conditions, command):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'original-analysis output already exists: {output}')
    source_digest = sha256_file(source)
    rows = _original_rows(source, conditions)
    root = Path('data/raw')
    files = verify_cifar10_files(root)['files']
    dataset = 'cifar10:' + json_sha256({name: info['sha256'] for name, info in files.items()})
    normalization_bytes = NORMALIZATION.read_bytes()
    normalization_digest = sha256(normalization_bytes).hexdigest()
    normalization = json.loads(normalization_bytes)['statistics']
    validate_normalization(normalization)
    base = _read_partition(root, train=False)
    targets = np.asarray(base.targets, dtype=np.int64)
    examples, evidence, notes = [], {}, {}
    for name, (clean, robust) in rows.items():
        if (any(row['dataset'] != dataset or row['normalization_hash'] != normalization_digest
                for row in (clean, robust)) or clean['split_hash'] != robust['split_hash']
                or clean['condition_hash'] != robust['condition_hash']):
            raise ValueError(f'original predictions have different or unexpected inputs: {name}')
        ids, clean_logits = _read_original_prediction(clean, targets)
        _, robust_logits = _read_original_prediction(robust, targets)
        examples.extend(_examples_for_condition(name, ids, targets, clean_logits, robust_logits))
        actual_hash = _reconstructed_condition_hash(conditions[name], clean, base, ids, targets, normalization)
        matched = actual_hash == clean['condition_hash']
        notes[name] = ('Reconstructed images. Normalized inputs match the published condition hash.' if matched
                       else 'Illustrative reconstruction. Normalized inputs differ from the published condition hash.')
        evidence[name] = {
            'published_condition_hash': clean['condition_hash'],
            'reconstructed_condition_hash': actual_hash,
            'normalized_inputs_match': matched,
            'predictions': [{key: row[key] for key in ('model_name', 'run_id', 'environment_id',
                                                      'predictions_path', 'predictions_sha256')}
                            for row in (clean, robust)],
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{output.name}.', dir=output.parent) as directory:
        staged = Path(directory)
        pd.DataFrame(examples).to_csv(staged / 'examples.csv', index=False)
        render_example_sheets(examples, base, staged / 'figures', title='Core-v1 original predictions · seed 42',
                              models=('Clean', 'Robust'), conditions=conditions.values(), input_notes=notes)
        manifest = {
            'command': command,
            'results_csv': str(source),
            'results_csv_sha256': source_digest,
            'dataset': dataset,
            'normalization_sha256': normalization_digest,
            'torch_version': str(torch.__version__),
            'torch_threads': torch.get_num_threads(),
            'conditions': evidence,
            'artifacts': {str(path.relative_to(staged)): sha256_file(path)
                          for path in sorted(staged.rglob('*')) if path.is_file()},
        }
        (staged / 'provenance.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        staged.rename(output)


def plot_examples(examples, figure_path, base):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 4, figsize=(10.8, 8.7), layout='constrained')
    for i, (family, label) in enumerate(zip(FAMILIES, ('Noise', 'Blur', 'Darkening'), strict=True)):
        condition = f'{family}-s5'
        for j, group in enumerate(('corrected', 'harmed')):
            panels = axes[i, 2*j:2*j + 2]
            for panel in panels:
                panel.axis('off')
            rows = examples[(examples['condition'] == condition) & (examples['group'] == group)]
            if rows.empty or not rows.iloc[0]['group_size']:
                panels[0].set_title(f'{label} · {group} (empty)')
                continue
            row = rows.iloc[0]
            original_id = int(row['id'])
            raw, corrupted = example_pixels(base, row, {'corruption': family, 'severity': 5})
            y = CLASSES[int(row['target'])]
            before = CLASSES[int(row['baseline_prediction'])]
            after = CLASSES[int(row['comparison_prediction'])]
            panels[0].imshow(raw, interpolation='nearest')
            panels[1].imshow(corrupted, interpolation='nearest')
            panels[0].set_title(f'{label} · {group}\n#{original_id} · true {y}', fontsize=10)
            panels[1].set_title(f's5 · Clean → Robust\n{before} → {after}', fontsize=10)
    figure.suptitle('Core-v1 seed 42, CPU replay. First original ID in each group')
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=156)
    plt.close(figure)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--replay-root', type=Path)
    mode.add_argument('--original', action='store_true', help='build a new report from the saved V1 predictions')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--condition', choices=F02_CONDITIONS, help='limit --original to one condition for a trial')
    parser.add_argument('--figures', action='store_true')
    args = parser.parse_args(argv)
    if args.original:
        if args.output is None:
            parser.error('--original requires --output with a new directory')
        conditions = ({args.condition: F02_CONDITIONS[args.condition]} if args.condition else F02_CONDITIONS)
        command = shlex.join([sys.executable, '-m', 'scripts.analyze_f02', *argv])
        analyze_originals(args.source, args.output, conditions, command)
        return
    if args.condition:
        parser.error('--condition requires --original')
    if args.figures and args.replay_root is None:
        parser.error('--figures requires --replay-root')
    if args.output is None:
        args.output = OUT
    args.output.mkdir(parents=True, exist_ok=True)
    historical_headroom(args.source).to_csv(args.output / 'f02_v1_headroom.csv', index=False)
    if args.replay_root:
        evidence, examples = audit_replay(args.replay_root, args.source)
        evidence.to_csv(args.output / 'f02_v1_replay.csv', index=False)
        examples.to_csv(args.output / 'f02_v1_examples.csv', index=False)
        if args.figures:
            base = load_cifar10(Path('data/raw'), train=False)
            directory = args.output.parent / 'figures'
            plot_examples(examples, directory / 'f02_v1_examples.png', base)
            render_example_sheets(examples.to_dict('records'), base, directory / 'f02_v1_pairs',
                                  title='Core-v1 CPU replay · seed 42', models=('Clean', 'Robust'))


if __name__ == '__main__':
    main()
