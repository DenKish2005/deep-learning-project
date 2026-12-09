"""Rebuild historical F-02 effects and audit regenerated v1 prediction files."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_paired import paired_groups
from src.corruption_policy_v2 import FAMILIES
from src.utils import sha256_file


SOURCE = Path('report/core_v1/raw_results.csv')
OUT = Path('report/core_v2/tables')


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
        if int(row['severity']) in (3, 5):
            with np.load(rebuilt, allow_pickle=False) as npz:
                predictions[condition, row['model_name']] = (
                    recorded['condition_hash'], npz['indices'], npz['targets'], npz['logits'])

    for condition in sorted({key[0] for key in predictions}):
        digest0, ids, y, clean = predictions[condition, 'clean_cnn']
        digest1, other_ids, other_y, robust = predictions[condition, 'robust_cnn']
        if (digest0 != digest1 or not np.array_equal(ids, other_ids) or not np.array_equal(y, other_y)
                or not np.array_equal(ids, np.arange(10000))):
            raise ValueError(f'nonmatching replay inputs for {condition}')
        groups = paired_groups(ids, y, clean, robust)
        for group in ('corrected', 'harmed', 'both_wrong', 'both_correct'):
            members = [row for row in groups if row['group'] == group]
            examples.extend({'condition': condition, 'group_size': len(members), **row}
                            for row in members[:4] or [{'group': group}])
    return pd.DataFrame(evidence), pd.DataFrame(examples)


def plot_examples(examples, figure_path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import torch

    from src.corruptions import apply_corruption, keyed_test_generator
    from src.data import CLASSES, load_cifar10

    base = load_cifar10(Path('data/raw'), train=False)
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
            raw = torch.from_numpy(base.data[original_id].copy()).permute(2, 0, 1).float().div_(255.)
            generator = keyed_test_generator(original_id, namespace='cifar10-python/original-test') \
                if family == 'gaussian_noise' else None
            corrupted = apply_corruption(raw, family, 5, generator)
            y = CLASSES[int(row['target'])]
            before = CLASSES[int(row['baseline_prediction'])]
            after = CLASSES[int(row['comparison_prediction'])]
            panels[0].imshow(raw.permute(1, 2, 0), interpolation='nearest')
            panels[1].imshow(corrupted.permute(1, 2, 0), interpolation='nearest')
            panels[0].set_title(f'{label} · {group}\n#{original_id} · true {y}', fontsize=10)
            panels[1].set_title(f's5 · Clean → Robust\n{before} → {after}', fontsize=10)
    figure.suptitle('Core-v1 seed 42, CPU replay. First original ID in each group')
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=156)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--replay-root', type=Path)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--figures', action='store_true')
    args = parser.parse_args(argv)
    if args.figures and args.replay_root is None:
        parser.error('--figures requires --replay-root')
    args.output.mkdir(parents=True, exist_ok=True)
    historical_headroom(args.source).to_csv(args.output / 'f02_v1_headroom.csv', index=False)
    if args.replay_root:
        evidence, examples = audit_replay(args.replay_root, args.source)
        evidence.to_csv(args.output / 'f02_v1_replay.csv', index=False)
        examples.to_csv(args.output / 'f02_v1_examples.csv', index=False)
        if args.figures:
            plot_examples(examples, args.output.parent / 'figures' / 'f02_v1_examples.png')


if __name__ == '__main__':
    main()
