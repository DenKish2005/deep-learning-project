"""Rebuild core-v2 condition metrics, LOCO effects and training curves."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from scripts.analyze_paired import compare_inputs
from src.config_v2 import verify_approval
from src.corruption_policy_v2 import FAMILIES, HOLDOUT
from src.evaluate import build_conditions
from src.evaluate_v2 import PREDICTION_ROOT, approved_run, condition_id, read_condition
from src.train_v2 import CHECKPOINT_ROOT
from src.utils import sha256_file


def read_matrix(approved, eval_root, training_root, approval):
    rows, histories = [], []
    references = {}
    targets = None
    ids = np.arange(10000, dtype=np.int64)
    conditions = build_conditions()
    names = {condition_id(condition) for condition in conditions}
    for run_id, config_hash in approved.items():
        training = training_root / run_id
        run = approved_run(training, approval)
        config = run['config']
        evaluation = eval_root / run_id
        record = json.loads((evaluation / 'evaluation_manifest.json').read_text(encoding='utf-8'))
        if (run['identity']['config_hash'] != config_hash or record['run_id'] != run_id
                or record['checkpoint_sha256'] != run['artifacts']['best.pt']
                or record['approval_sha256'] != run['approval_sha256']
                or set(record['artifacts']) != names
                or {entry.name for entry in evaluation.iterdir() if entry.is_dir()
                    and not entry.name.startswith('.')} != names):
            raise ValueError(f'incomplete or inconsistent evaluation matrix: {run_id}')
        for condition in conditions:
            name = condition_id(condition)
            folder = evaluation / name
            artifacts = record['artifacts'][name]
            if (set(artifacts) != {'summary.json', 'predictions.npz'}
                    or any(sha256_file(folder / file) != digest for file, digest in artifacts.items())):
                raise ValueError(f'evaluation artifact mismatch: {run_id}/{name}')
            exported = read_condition(folder, condition, ids)
            summary, original_ids, y, _, hashes = exported
            if (summary['run_id'] != run_id or summary['config_hash'] != config_hash
                    or summary['checkpoint_sha256'] != record['checkpoint_sha256']
                    or summary['profile'] != 'core' or summary['seed'] != config['seed']
                    or summary['model_name'] != config['variant']):
                raise ValueError(f'evaluation provenance mismatch: {run_id}/{name}')
            if targets is None:
                targets = y
            elif not np.array_equal(targets, y):
                raise ValueError(f'targets differ between conditions: {run_id}/{name}')
            reference = references.setdefault(name, (summary, original_ids, y, None, hashes))
            compare_inputs(reference, exported)
            rows.append({**summary, 'variant': config['variant'], 'policy': config['policy'],
                         'held_out': HOLDOUT.get(config['policy']), 'best_epoch': run['best_epoch']})
        history = pd.read_csv(training / 'history.csv')
        histories.append(history.assign(variant=config['variant']))
    return pd.DataFrame(rows), pd.concat(histories, ignore_index=True)


def _paired_row(variant, ref, index, seed, family, scope):
    key = (variant, seed, family)
    ref_key = (ref, seed, family)
    if key not in index or ref_key not in index:
        return None
    a, b = index[key], index[ref_key]
    return {'scope': scope, 'variant': variant, 'reference': ref, 'family': family, 'seed': seed,
            'accuracy': a, 'reference_accuracy': b, 'delta_pp': 100 * (a - b)}


def aggregate_results(rows):
    expected = {(condition['corruption'], condition['severity']) for condition in build_conditions()}
    keys = ['variant', 'seed', 'corruption', 'severity']
    values = rows[['accuracy', 'macro_f1']].to_numpy()
    if (rows.empty or rows.duplicated(keys).any() or not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))):
        raise ValueError('empty matrix, duplicate variant/seed/condition, or invalid metric units')
    if any(set(zip(group['corruption'], group['severity'], strict=True)) != expected
           for _, group in rows.groupby(['variant', 'seed'])):
        raise ValueError('incomplete set of conditions for at least one variant and seed')
    by_family = rows.groupby(['variant', 'seed', 'corruption'], sort=True)['accuracy'].mean()
    index = by_family.to_dict()
    pairs = []
    runs = []
    transfer = []
    for (variant, seed), group in rows.groupby(['variant', 'seed'], sort=True):
        clean = index[variant, seed, 'clean']
        corrupted = group[group['corruption'] != 'clean']
        family = {name: index[variant, seed, name] for name in FAMILIES}
        runs.append({'variant': variant, 'seed': seed, 'clean_accuracy': clean,
                     'mca': corrupted['accuracy'].mean(), 'worst_family_accuracy': min(family.values()),
                     'worst_condition_accuracy': corrupted['accuracy'].min(),
                     'clean_macro_f1': group.loc[group['corruption'] == 'clean', 'macro_f1'].item(),
                     'clean_minus_mca_pp': 100 * (clean - corrupted['accuracy'].mean()),
                     'best_epoch': group['best_epoch'].iloc[0], **family})
        if variant.startswith('L'):
            mode = (int(variant[1:]) - 1) // 3
            offset = 1 + 3 * mode
            excluded = tuple(HOLDOUT.values())[mode]
            for name, accuracy in family.items():
                transfer.append({'variant': variant, 'seed': seed, 'held_out': excluded, 'family': name,
                                 'seen': name != excluded, 'accuracy': accuracy})
            pair_specs = [('M01', excluded, 'loco_vs_clean')]
            if (int(variant[1:]) - 1) % 3 == 2:
                pair_specs.extend([(f'L{offset + 1:02d}', excluded, 'primary'),
                                   (f'L{offset:02d}', excluded, 'loco_vs_robust')])
        else:
            controls = {'M02': 'M01', 'M03': 'M02', 'M04': 'M03', 'M05': 'M03', 'M06': 'M03',
                        'M07': 'M06', 'M08': 'M07'}
            pair_specs = [(controls[variant], name, 'ablation') for name in ('clean', *FAMILIES)
                          if variant in controls]
            if variant == 'M02':
                pair_specs.append(('M01', 'clean', 'clean_gap'))
            if variant == 'M08':
                pair_specs.extend([('M02', 'clean', 'full_clean_gap'),
                                   ('M04', 'clean', 'capacity_control')])
                pair_specs.extend(('M04', name, 'capacity_control') for name in FAMILIES)
        for reference, name, scope in pair_specs:
            pair = _paired_row(variant, reference, index, seed, name, scope)
            if pair is not None:
                pairs.append(pair)
    run_frame = pd.DataFrame(runs)
    run_summary = run_frame.groupby('variant')[list(run_frame.columns[2:])].agg(['mean', 'std', 'count'])
    run_summary.columns = ['_'.join(key) for key in run_summary.columns]
    pair_columns = ['scope', 'variant', 'reference', 'family', 'seed', 'accuracy',
                    'reference_accuracy', 'delta_pp']
    pair_frame = pd.DataFrame(pairs, columns=pair_columns)
    paired_summary = pair_frame.groupby(pair_columns[:4])['delta_pp'].agg(
        mean_pp='mean', sample_sd_pp='std', n='count').reset_index()
    primary = pair_frame[pair_frame['scope'] == 'primary']
    by_seed = primary.groupby('seed')['delta_pp'].agg(mean_delta_pp='mean', n_families='size').reset_index()
    complete = by_seed.loc[by_seed['n_families'] == 3, 'mean_delta_pp']
    overall = pd.DataFrame([{'n_seeds_all_families': len(complete), 'n_pairs': len(primary),
                             'mean_pp': complete.mean(), 'sample_sd_pp': complete.std(ddof=1)}])
    return {'run_metrics': run_frame, 'run_summary': run_summary.reset_index(),
            'loco_transfer': pd.DataFrame(transfer, columns=('variant', 'seed', 'held_out', 'family',
                                                           'seen', 'accuracy')),
            'paired_deltas': pair_frame, 'paired_summary': paired_summary, 'primary_by_seed': by_seed,
            'primary_overall': overall}


def plot_curves(history, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    selection = history[history['variant'].isin(('M01', 'M02'))]
    if selection.empty:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for (variant, seed), group in selection.groupby(['variant', 'seed']):
        best = group[group['epoch'] == group['best_epoch'].iloc[-1]]
        for ax, name, label in zip(axes, ('accuracy', 'loss'), ('Accuracy (%)', 'Cross-entropy'), strict=True):
            factor = 100 if name == 'accuracy' else 1
            line, = ax.plot(group['epoch'], factor * group[f'val_{name}'], label=f'{variant}, seed {seed}')
            ax.scatter(best['epoch'], factor * best[f'val_{name}'], color=line.get_color(), s=18)
            ax.set(xlabel='Epoch', ylabel=label)
    axes[0].legend(fontsize=7)
    fig.suptitle('Core-v2 clean validation, 100 epochs')
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approval', type=Path, required=True)
    parser.add_argument('--evaluation-root', type=Path, default=PREDICTION_ROOT)
    parser.add_argument('--training-root', type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument('--output', type=Path, default=Path('report/core_v2/tables'))
    args = parser.parse_args(argv)
    approved = verify_approval(args.approval)
    rows, histories = read_matrix(approved['runs'], args.evaluation_root, args.training_root, args.approval)
    tables = aggregate_results(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in {**tables, 'conditions': rows, 'history': histories}.items():
        table.to_csv(args.output / f'{name}.csv', index=False)
    plot_curves(histories, args.output.parent / 'figures' / 'validation_100_epochs.png')
    print(f'{len(rows)} verified evaluations from {len(approved["runs"])} approved runs')
    return 0


if __name__ == '__main__':
    sys.exit(main())
