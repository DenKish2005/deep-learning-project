"""Plan and resume the core-v2 training queue."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

from src.config_v2 import (CORE_TRAINING, DATASET, SEEDS, VARIANTS, ZERO_LOSS, read_yaml,
                           run_id, validate_v2_config, verify_approval)
from src.corruption_policy_v2 import HOLDOUT
from src.evaluate import build_conditions
from src.train_v2 import CHECKPOINT_ROOT, train_run, verify_run
from src.utils import config_hash, sha256_file, write_json_atomic


MATRIX = Path('configs/v2/p0.yaml')


def build_plan(matrix=MATRIX, *, variants=None, seeds=None, pilot_epochs=None,
               train_limit=None, val_limit=None, device='auto', workers=0):
    doc = read_yaml(matrix)
    if not isinstance(doc, dict) or doc.keys() != {'schema_version', 'variants'} or doc['schema_version'] != 2:
        raise ValueError('invalid v2 matrix schema')
    rows = doc['variants']
    if not isinstance(rows, dict) or set(rows) != set(VARIANTS):
        raise ValueError('v2 matrix requires M01–M08 and L01–L09')
    if variants is None:
        variants = VARIANTS
    if seeds is None:
        seeds = SEEDS if pilot_epochs is None else SEEDS[:1]
    if not variants or any(variant not in VARIANTS for variant in variants) or not seeds:
        raise ValueError('invalid or empty variant/seed selection')
    if pilot_epochs is None and (train_limit is not None or val_limit is not None):
        raise ValueError('sample limits are only allowed in pilots')
    settings = {}
    for variant in VARIANTS:
        row = rows[variant]
        if not isinstance(row, dict):
            raise ValueError(f'invalid matrix row: {variant}')
        if variant.startswith('L'):
            mode, model = divmod(int(variant[1:]) - 1, 3)
            if row != {'base': ('M02', 'M03', 'M08')[model], 'policy': tuple(HOLDOUT)[mode]}:
                raise ValueError(f'invalid LOCO baseline or exclusion: {variant}')
            base = settings[row['base']]
            settings[variant] = {**base, 'policy': row['policy']}
        else:
            if (not {'model', 'policy', 'views'} <= row.keys()
                    or row.keys() - {'model', 'policy', 'views', 'width', *ZERO_LOSS}):
                raise ValueError(f'invalid main matrix row: {variant}')
            settings[variant] = {**{key: row[key] for key in ('model', 'policy', 'views')},
                                 'width': row.get('width', 32),
                                 'loss': {key: row.get(key, 0.) for key in ZERO_LOSS}}
    profile = 'core' if pilot_epochs is None else 'pilot'
    training = CORE_TRAINING if profile == 'core' else {
        **CORE_TRAINING, 'epochs': pilot_epochs, 'train_limit': train_limit, 'val_limit': val_limit,
    }
    configs = []
    for variant in variants:
        for seed in seeds:
            cfg = {'schema_version': 2, 'profile': profile, 'variant': variant,
                   'seed': seed, **settings[variant], 'dataset': DATASET.copy(),
                   'training': training.copy(), 'runtime': {'device': device, 'num_workers': workers}}
            validate_v2_config(cfg)
            configs.append(cfg)
    if len({run_id(cfg) for cfg in configs}) != len(configs):
        raise ValueError('duplicate run ID in queue')
    return configs


def plan_record(configs):
    return {'schema_version': 2, 'conditions': build_conditions(),
            'training_runs': len(configs), 'evaluation_rows': len(configs) * len(build_conditions()),
            'runs': {run_id(cfg): {'config_sha256': config_hash(cfg), 'config': cfg} for cfg in configs}}


def run_queue(configs, root, approval, *, verify_only=False, local_training=False):
    core = configs[0]['profile'] == 'core'
    if local_training and (not core or approval is not None):
        raise ValueError('local training requires a core queue and no approval file')
    approval_sha = None
    if core and not local_training:
        record = verify_approval(approval)
        planned = {run_id(cfg): config_hash(cfg) for cfg in configs}
        if record['runs'] != planned:
            raise ValueError('queue selection differs from the approved run IDs and config hashes')
        approval_sha = sha256_file(Path(approval))
    root.mkdir(parents=True, exist_ok=True)
    results = {}
    for cfg in configs:
        name = run_id(cfg)
        try:
            if verify_only:
                manifest = verify_run(root / name)
                if core and manifest['approval_sha256'] != approval_sha:
                    raise ValueError(f'run was trained under a different approval: {name}')
            else:
                train_run(cfg, root=root, approval=approval, local_training=local_training)
        except (OSError, ValueError, RuntimeError) as exc:
            results[name] = {'status': 'failed', 'error': str(exc)}
            print(f'{name}: {exc}', file=sys.stderr, flush=True)
        else:
            results[name] = {'status': 'complete'}
    created = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    write_json_atomic(root / f'queue-{created}.json', {
        'schema_version': 2, 'argv': sys.argv[1:], 'results': results,
        'verify_only': verify_only, 'complete': sum(r['status'] == 'complete' for r in results.values()),
        'expected': len(configs),
    })
    return all(r['status'] == 'complete' for r in results.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, default=MATRIX)
    parser.add_argument('--root', type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument('--approval', type=Path)
    parser.add_argument('--local-training', action='store_true',
                        help='run or verify a local core training queue without a team approval record')
    parser.add_argument('--variants', nargs='+', choices=VARIANTS)
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--pilot-epochs', type=int, choices=(1, 2))
    parser.add_argument('--train-limit', type=int)
    parser.add_argument('--val-limit', type=int)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--export-plan', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        configs = build_plan(args.matrix, variants=args.variants, seeds=args.seeds,
                             pilot_epochs=args.pilot_epochs, train_limit=args.train_limit,
                             val_limit=args.val_limit, device=args.device, workers=args.workers)
        plan = plan_record(configs)
        if args.export_plan:
            args.export_plan.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(args.export_plan, plan)
        print(f"{plan['training_runs']} training runs, {plan['evaluation_rows']} evaluation rows",
              flush=True)
        if args.dry_run:
            for name, row in plan['runs'].items():
                print(name, row['config']['policy'], row['config_sha256'])
            return 0
        return 0 if run_queue(configs, args.root, args.approval, verify_only=args.verify_only,
                              local_training=args.local_training) else 1
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    sys.exit(main())
