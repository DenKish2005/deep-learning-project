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
from src.evaluate_v2 import (PREDICTION_ROOT, approved_run, condition_id, load_local_evaluation_plan,
                            read_condition, verify_local_run)
from src.train_v2 import CHECKPOINT_ROOT
from src.utils import sha256_file, write_json_atomic


def historical_f03_runs():
    """Recover the six baseline measurements from the verified v1 archive."""
    from scripts.plot_core_figures import read_inputs

    histories, summaries, _ = read_inputs()
    accuracy = summaries['run_summary']['clean_accuracy']
    variants = {'clean_cnn': 'M01', 'robust_cnn': 'M02'}
    return pd.DataFrame([
        {'variant': variants[model], 'seed': seed, 'best_epoch': best_epoch,
         'clean_accuracy': accuracy.loc[model, seed]}
        for (model, seed), (_, best_epoch) in histories.items()
    ])


def f03_tables(historical, current=None):
    """Keep the two cosine budgets separate and pair Clean/Robust by seed."""
    sources = [('core-v1', 40, historical)]
    if current is not None:
        sources.append(('core-v2', 100, current))
    detail, overview = [], []
    for protocol, epochs, runs in sources:
        columns = ['seed', 'clean_accuracy', 'best_epoch']
        clean = runs.loc[runs['variant'] == 'M01', columns].rename(
            columns={'best_epoch': 'clean_best_epoch'})
        robust = runs.loc[runs['variant'] == 'M02', columns].rename(
            columns={'clean_accuracy': 'robust_accuracy', 'best_epoch': 'robust_best_epoch'})
        pairs = clean.merge(robust, on='seed', how='outer', validate='one_to_one').sort_values('seed')
        pairs['gap_pp'] = 100 * (pairs['robust_accuracy'] - pairs['clean_accuracy'])
        pairs.insert(0, 'epochs', epochs)
        pairs.insert(0, 'protocol', protocol)
        complete = pairs.dropna(subset=['gap_pp'])
        if not pairs.empty:
            detail.append(pairs)
        overview.append({'protocol': protocol, 'epochs': epochs, 'n_pairs': len(complete),
                         'n_unpaired_seeds': len(pairs) - len(complete),
                         'clean_mean_pct': 100 * complete['clean_accuracy'].mean(),
                         'robust_mean_pct': 100 * complete['robust_accuracy'].mean(),
                         'gap_mean_pp': complete['gap_pp'].mean(),
                         'gap_sample_sd_pp': complete['gap_pp'].std(ddof=1)})
    return {'clean_gap_by_seed': pd.concat(detail, ignore_index=True),
            'clean_gap_summary': pd.DataFrame(overview)}


def read_matrix(expected_runs, eval_root, training_root, approval=None, *, local_plan=None):
    rows, histories = [], []
    references = {}
    targets = None
    ids = np.arange(10000, dtype=np.int64)
    conditions = build_conditions()
    names = {condition_id(condition) for condition in conditions}
    local_plan_sha = local_plan[1] if local_plan is not None else None
    for run_id, config_hash in expected_runs.items():
        training = training_root / run_id
        run = (approved_run(training, approval) if local_plan is None
               else verify_local_run(training, local_plan[0]))
        config = run['config']
        evaluation = eval_root / run_id
        record = json.loads((evaluation / 'evaluation_manifest.json').read_text(encoding='utf-8'))
        if (run['identity']['config_hash'] != config_hash or record['run_id'] != run_id
                or record['checkpoint_sha256'] != run['artifacts']['best.pt']
                or record['approval_sha256'] != run['approval_sha256']
                or record.get('local_plan_sha256') != local_plan_sha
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
    from matplotlib.lines import Line2D

    selection = history[history['variant'].isin(('M01', 'M02'))]
    if selection.empty:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    seeds = sorted(selection['seed'].unique())
    colors = {'M01': '#3569a6', 'M02': '#b66428'}
    fig, axes = plt.subplots(2, len(seeds), figsize=(3.9 * len(seeds), 6.0), squeeze=False,
                             sharex='col', sharey='row', layout='constrained')
    for column, seed in enumerate(seeds):
        axes[0, column].set_title(f'Seed {seed}')
        axes[1, column].set(xlabel='Epoch', xlim=(1, 100), xticks=(1, 20, 40, 60, 80, 100))
        for variant, group in selection[selection['seed'] == seed].groupby('variant'):
            group = group.sort_values('epoch')
            best = group[group['epoch'] == group['best_epoch'].iloc[-1]]
            for row, (name, factor) in enumerate((('accuracy', 100), ('loss', 1))):
                for split, style in (('train', '-'), ('val', '--')):
                    axes[row, column].plot(group['epoch'], factor * group[f'{split}_{name}'],
                                           style, color=colors[variant], linewidth=1.5)
                axes[row, column].scatter(best['epoch'], factor * best[f'val_{name}'],
                                          color=colors[variant], edgecolors='white', marker='D', s=42, zorder=3)
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].set_ylabel('Cross-entropy')
    handles = [Line2D([], [], color=colors[model], label=label) for model, label in
               (('M01', 'M01 Clean'), ('M02', 'M02 Robust')) if model in selection['variant'].values]
    handles.extend([Line2D([], [], color='#414751', label='Train'),
                    Line2D([], [], color='#414751', linestyle='--', label='Clean validation'),
                    Line2D([], [], color='#414751', marker='D', linestyle='none', label='Selected epoch')])
    fig.legend(handles=handles, loc='outside lower center', ncols=min(3, len(handles)), frameon=False)
    fig.suptitle('Core-v2 baselines · 100 epochs')
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--approval', type=Path)
    source.add_argument('--local-plan', type=Path, help='aggregate results from an exported local evaluation plan')
    source.add_argument('--historical-f03', action='store_true',
                        help='rebuild F-03 baseline tables from archived core-v1 files')
    parser.add_argument('--evaluation-root', type=Path, default=PREDICTION_ROOT)
    parser.add_argument('--training-root', type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.local_plan and (args.output is None or args.output.exists() or args.output.is_symlink()):
        parser.error('--local-plan requires --output with a new directory')
    if args.output is None:
        args.output = Path('report/core_v2/tables')
    if args.historical_f03:
        tables = f03_tables(historical_f03_runs())
        args.output.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(args.output / f'f03_v1_{name}.csv', index=False)
        print('Verified F-03 historical baseline: three paired seeds at 40 epochs')
        return 0
    local_plan = load_local_evaluation_plan(args.local_plan) if args.local_plan else None
    if local_plan is None:
        expected_runs = verify_approval(args.approval)['runs']
    else:
        expected_runs = {name: run['config_sha256'] for name, run in local_plan[0].items()}
    rows, histories = read_matrix(expected_runs, args.evaluation_root, args.training_root,
                                  args.approval, local_plan=local_plan)
    tables = aggregate_results(rows)
    comparison = f03_tables(historical_f03_runs(), tables['run_metrics'])
    tables.update({f'f03_{name}': table for name, table in comparison.items()})
    args.output.mkdir(parents=True, exist_ok=True)
    exports = {**tables, 'conditions': rows, 'history': histories}
    for name, table in exports.items():
        table.to_csv(args.output / f'{name}.csv', index=False)
    figure = args.output.parent / 'figures' / 'validation_100_epochs.png'
    plot_curves(histories, figure)
    if local_plan is not None:
        write_json_atomic(args.output / 'local_aggregation_manifest.json', {
            'schema_version': 1, 'local_plan_sha256': local_plan[1],
            'runs': len(expected_runs), 'conditions': len(rows),
            'tables': {f'{name}.csv': sha256_file(args.output / f'{name}.csv') for name in exports},
            'figure_sha256': sha256_file(figure) if histories['variant'].isin(('M01', 'M02')).any() else None,
        })
    scope = 'local' if local_plan is not None else 'approved'
    print(f'{len(rows)} verified evaluations from {len(expected_runs)} {scope} runs')
    return 0


if __name__ == '__main__':
    sys.exit(main())
