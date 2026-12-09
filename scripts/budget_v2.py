"""Project training and evaluation cost from the one-epoch validation pilots."""

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from scripts.run_v2 import build_plan, plan_record
from src.config_v2 import run_id
from src.train_v2 import verify_run


REDUCED = ('M01', 'M02', 'L02', 'L03', 'L05', 'L06', 'L08', 'L09')


def summarize(root, benchmark_path, report):
    measured = {}
    inventory = {}
    for folder in sorted(root.glob('core-v2-pilot-M*-s42-*')):
        run = verify_run(folder)
        variant = run['config']['variant']
        if variant in measured or run['config']['training']['train_limit'] is not None:
            raise ValueError(f'expected one full-training-partition pilot for {variant}')
        with (folder / 'history.csv').open(encoding='utf-8', newline='') as stream:
            row, = csv.DictReader(stream)
        if (int(row['num_train']), int(row['num_val']), int(row['optimizer_steps'])) != (45000, 5000, 352):
            raise ValueError(f'wrong batch or partition budget: {folder}')
        measured[variant] = {
            'variant': variant, 'seed': run['config']['seed'],
            'epoch_seconds': float(row['epoch_seconds']),
            'training_seconds': float(row['train_seconds']),
            'validation_seconds': float(row['validation_seconds']),
            'peak_vram_mib': int(row['peak_vram_bytes']) / 2**20 if row['peak_vram_bytes'] else None,
            'validation_accuracy': float(row['val_accuracy']),
            'validation_images_per_second': 5000 / float(row['validation_seconds']),
            'optimizer_steps': int(row['optimizer_steps']), 'parameters': run['cost']['parameters'],
            'macs_per_image': run['cost']['macs'], 'training_views': run['cost']['views'],
            'forward_calls_per_update': run['cost']['forward_calls_per_update'],
            'batch_norm': run['cost']['batch_norm'],
        }
        inventory[variant] = {'run_id': folder.name, 'config': run['config'], 'identity': run['identity'],
                              'artifacts': run['artifacts'], 'environment': run['environment'],
                              'policy': run['policy']}
    if len(measured) != 8:
        raise ValueError('all eight main variants require one completed pilot each')
    bench = pd.DataFrame(json.loads(benchmark_path.read_text(encoding='utf-8'))['rows'])
    evaluation_costs = {}
    for variant, group in bench.groupby('variant'):
        if set(group['condition']) != {'clean-s0', 'gaussian_noise-s3', 'gaussian_blur-s3', 'brightness-s3'}:
            raise ValueError(f'incomplete validation throughput benchmark: {variant}')
        evaluation_costs[variant] = sum(
            10000 * (1 if row.condition == 'clean-s0' else 5) / row.images_per_second
            for row in group.itertuples())
    tables, manifests = report / 'tables', report / 'manifests'
    tables.mkdir(parents=True, exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(measured.values()).to_csv(tables / 'pilot_budget.csv', index=False)
    bench.to_csv(tables / 'evaluation_throughput.csv', index=False)
    all_costs = []
    for scope, variants in (('full-p0', None), ('reduced-p0', REDUCED)):
        plan = build_plan(variants=variants, device='cuda')
        (manifests / f'{scope}_plan.json').write_text(
            json.dumps(plan_record(plan), indent=2) + '\n', encoding='utf-8')
        for config in plan:
            variant = config['variant']
            measured_as = variant
            if variant.startswith('L'):
                measured_as = ('M02', 'M03', 'M08')[(int(variant[1:]) - 1) % 3]
            proxy = 'M08' if config['model'] == 'adaptive' else 'M01' if config['views'] == 1 else 'M03'
            all_costs.append({'scope': scope, 'run_id': run_id(config), 'variant': variant,
                              'seed': config['seed'], 'policy': config['policy'],
                              'measured_as': measured_as, 'evaluation_proxy': proxy,
                              'training_gpu_hours': measured[measured_as]['epoch_seconds'] * 100 / 3600,
                              'evaluation_wall_hours': evaluation_costs[proxy] / 3600})
    costs = pd.DataFrame(all_costs)
    costs.to_csv(tables / 'queue_budget.csv', index=False)
    costs.groupby('scope').agg(
        runs=('run_id', 'size'), training_gpu_hours=('training_gpu_hours', 'sum'),
        evaluation_wall_hours=('evaluation_wall_hours', 'sum'),
    ).to_csv(tables / 'budget_summary.csv')
    (manifests / 'pilots.json').write_text(json.dumps(inventory, indent=2) + '\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-root', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=Path('report/core_v2'))
    args = parser.parse_args(argv)
    summarize(args.pilot_root, args.benchmark, args.report)


if __name__ == '__main__':
    main()
