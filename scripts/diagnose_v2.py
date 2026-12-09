"""Run the 64-image check or benchmark inference on validation images."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from src.adaptive_model import make_model
from src.config_v2 import DATASET
from src.checkpoints import load_checkpoint
from src.evaluate import EvaluationProvenance, _raw_test_batches, build_conditions, evaluate_condition
from src.evaluate_v2 import InferenceLogits, condition_id
from src.paired_data import load_training_data
from src.train import _training_runtime
from src.train_v2 import verify_run
from src.utils import capture_code_identity, capture_environment, write_json_atomic


def overfit(device):
    base, train, _, stats = load_training_data(DATASET)
    ids = np.sort(train)[:64]
    seed = 42
    with _training_runtime(device, seed):
        raw = torch.tensor(base.data[ids], dtype=torch.float32, device=device).permute(0, 3, 1, 2) / 255.
        norm = ((raw - raw.new_tensor(stats['mean'])[None, :, None, None])
                / raw.new_tensor(stats['std'])[None, :, None, None])
        labels = torch.as_tensor(np.asarray(base.targets)[ids], dtype=torch.long, device=device)
        model = make_model({'model': 'adaptive', 'seed': seed, 'policy': 'full'}, dropout=0.).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        rows = []
        for step in range(301):
            if step % 5 == 0:
                model.eval()
                with torch.inference_mode():
                    logits = model(raw, norm).logits
                    accuracy = (logits.argmax(1) == labels).float().mean().item()
                    rows.append({'step': step, 'accuracy': accuracy,
                                 'loss': F.cross_entropy(logits, labels).item()})
                if accuracy >= .95:
                    break
            if step < 300:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(model(raw, norm).logits, labels).backward()
                optimizer.step()
        return {'train_ids': ids.tolist(), 'seed': seed, 'threshold': .95,
                'history': rows, 'passed': rows[-1]['accuracy'] >= .95,
                'environment': capture_environment(device),
                'code': capture_code_identity(Path(__file__).resolve().parents[1])}


def benchmark(root, device):
    base, _, val, stats = load_training_data(DATASET)
    ids = val[val < 10000][:512]
    dataset = SimpleNamespace(base=base, indices=ids, labels=np.asarray(base.targets))
    conditions = [condition for condition in build_conditions() if condition['severity'] in (0, 3)]
    rows = []
    seed = 42
    with _training_runtime(device, seed):
        environment = capture_environment(device)
        code = capture_code_identity(Path(__file__).resolve().parents[1])
        for variant in ('M01', 'M03', 'M08'):
            directory, = root.glob(f'core-v2-pilot-{variant}-s42-*')
            run = verify_run(directory)
            model = make_model(run['config'])
            model.load_state_dict(load_checkpoint(directory / 'best.pt', kind='best')['model'])
            inference = InferenceLogits(model)
            provenance = EvaluationProvenance(
                directory.name, variant, seed, 'CIFAR-10 validation throughput',
                run['artifacts']['best.pt'], run['identity']['config_hash'], DATASET['split_sha256'],
                DATASET['normalization_sha256'], code['git_sha'], environment['environment_id'],
            )
            for condition in conditions:
                timings = []
                # Discard the first pass to exclude device setup and cold kernels.
                for _ in range(3):
                    result = evaluate_condition(inference, _raw_test_batches(dataset, 256), condition,
                                                normalization=stats, expected_indices=ids,
                                                provenance=provenance, device=device, include_raw=True)
                    timings.append(result.summary['duration_seconds'])
                seconds = float(np.median(timings[1:]))
                rows.append({'variant': variant, 'condition': condition_id(condition),
                             'n': len(ids), 'seconds': seconds, 'images_per_second': len(ids) / seconds,
                             'checkpoint_sha256': run['artifacts']['best.pt']})
    return {'validation_ids': ids.tolist(), 'batch_size': 256, 'rows': rows,
            'environment': environment, 'code': code}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--benchmark-root', type=Path)
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    record = benchmark(args.benchmark_root, device) if args.benchmark_root else overfit(device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output, record)
    if args.benchmark_root:
        print(json.dumps(record['rows']))
        return 0
    print(json.dumps(record['history'][-1]))
    return 0 if record['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
