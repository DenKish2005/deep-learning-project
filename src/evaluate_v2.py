"""Evaluate core-v2 checkpoints and verify their prediction exports."""

import argparse
from dataclasses import fields
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from src.adaptive_model import make_model
from src.checkpoints import checkpoint_directory, load_checkpoint
from src.config_v2 import run_id, validate_v2_config, verify_approval
from src.data import BASE_FOLDER, IndexedCIFAR10, load_cifar10
from src.evaluate import (EvaluationProvenance, _condition_hash, _ordered_ids, _raw_test_batches,
                          build_conditions, evaluate_condition, save_predictions)
from src.metrics import classification_metrics
from src.train import _resolve_training_device, _training_runtime
from src.train_v2 import verify_run
from src.utils import capture_code_identity, capture_environment, config_hash, sha256_file, write_json_atomic


PREDICTION_ROOT = Path('outputs/predictions/core-v2')
TEST_SHA256 = 'f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831'


class InferenceLogits(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, raw, norm):
        return self.model(raw, norm).logits


def condition_id(condition):
    return f"{condition['corruption']}-s{condition['severity']}"


def write_condition(directory, result):
    """Publish the summary and its NPZ together within one directory."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.condition-', dir=directory.parent) as staging:
        stage = Path(staging)
        predictions = stage / 'predictions.npz'
        save_predictions(predictions, result.indices, result.targets, result.logits,
                         input_hashes=result.input_hashes)
        summary = {**result.summary, 'schema_version': 2, 'status': 'complete',
                   'predictions_sha256': sha256_file(predictions)}
        write_json_atomic(stage / 'summary.json', summary)
        stage.rename(directory)


def read_condition(directory, condition, expected_ids):
    """Verify and reconstruct metrics from sorted, complete NPZ exports."""
    directory = Path(directory)
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    provenance = EvaluationProvenance(**{field.name: summary[field.name]
                                         for field in fields(EvaluationProvenance)})
    if (summary['schema_version'] != 2 or summary['status'] != 'complete'
            or any(summary[key] != value for key, value in condition.items())):
        raise ValueError(f'invalid condition summary: {directory}')
    predictions = directory / 'predictions.npz'
    if sha256_file(predictions) != summary['predictions_sha256']:
        raise ValueError(f'prediction digest mismatch: {directory}')
    with np.load(predictions, allow_pickle=False) as npz:
        if set(npz.files) != {'indices', 'targets', 'logits', 'input_hashes'}:
            raise ValueError(f'invalid NPZ fields: {directory}')
        ids, targets, logits, hashes = (npz[name] for name in ('indices', 'targets', 'logits', 'input_hashes'))
    if (ids.dtype != np.int64 or not np.array_equal(ids, _ordered_ids(expected_ids))
            or targets.dtype != np.int64 or targets.shape != ids.shape
            or logits.dtype != np.float32 or logits.shape != (len(ids), 10) or not np.isfinite(logits).all()
            or hashes.dtype != np.dtype('S64') or hashes.shape != ids.shape):
        raise ValueError(f'invalid prediction arrays or missing/duplicate IDs: {directory}')
    digests = [bytes.fromhex(value.decode('ascii')) for value in hashes]
    if any(len(digest) != 32 for digest in digests):
        raise ValueError(f'invalid per-image input hash: {directory}')
    if _condition_hash(condition, provenance, ids, targets, digests, include_raw=True) != summary['condition_hash']:
        raise ValueError(f'condition input hash mismatch: {directory}')
    rebuilt = classification_metrics(targets, logits.argmax(1))
    for name in ('n_samples', 'n_correct', 'accuracy', 'macro_f1', 'per_class_accuracy', 'confusion_matrix'):
        if not np.array_equal(summary[name], rebuilt[name]):
            raise ValueError(f'{name} cannot be reconstructed from predictions: {directory}')
    loss = torch.nn.functional.cross_entropy(torch.from_numpy(logits).double(), torch.from_numpy(targets))
    if not math.isclose(loss.item(), summary['loss'], rel_tol=0, abs_tol=1e-12):
        raise ValueError(f'loss cannot be reconstructed from predictions: {directory}')
    return summary, ids, targets, logits, hashes


def approved_run(run_directory, approval):
    run = verify_run(run_directory)
    if run['config']['profile'] != 'core':
        raise ValueError('official test evaluation requires a finalized core run')
    verify_approval(approval, run['config'])
    if sha256_file(Path(approval)) != run['approval_sha256']:
        raise ValueError('evaluation approval differs from the training approval')
    return run


def load_local_evaluation_plan(path):
    raw = Path(path).read_bytes()
    plan = json.loads(raw)
    if not isinstance(plan, dict) or plan.get('schema_version') != 2:
        raise ValueError('local evaluation requires an exported core-v2 plan')
    runs = plan.get('runs')
    conditions = build_conditions()
    if (not isinstance(runs, dict) or not runs or plan.get('training_runs') != len(runs)
            or plan.get('conditions') != conditions or plan.get('evaluation_rows') != len(runs) * len(conditions)):
        raise ValueError('local evaluation plan has inconsistent queue or condition counts')
    for name, entry in runs.items():
        if not isinstance(entry, dict) or set(entry) != {'config', 'config_sha256'}:
            raise ValueError(f'invalid local evaluation plan entry: {name}')
        config = entry['config']
        validate_v2_config(config)
        if config['profile'] != 'core' or run_id(config) != name or config_hash(config) != entry['config_sha256']:
            raise ValueError(f'local evaluation plan entry has a mismatched run ID or config digest: {name}')
    return runs, sha256(raw).hexdigest()


def verify_local_run(run_directory, planned_runs):
    run_directory = Path(run_directory)
    planned = planned_runs.get(run_directory.name)
    if planned is None:
        raise ValueError(f'run is absent from the local evaluation plan: {run_directory.name}')
    run = verify_run(run_directory)
    if (run['config'] != planned['config'] or run['identity']['config_hash'] != planned['config_sha256']
            or run['approval_sha256'] is not None):
        raise ValueError(f'checkpoint does not match the local evaluation plan: {run_directory.name}')
    return run


def evaluate_run(run_directory, output_root, approval=None, *, device='auto', batch_size=256, local_plan=None):
    run_directory = Path(run_directory)
    if local_plan is None:
        run = approved_run(run_directory, approval)
    else:
        if approval is not None:
            raise ValueError('local evaluation and team approval are mutually exclusive')
        planned_runs, plan_sha = local_plan
        run = verify_local_run(run_directory, planned_runs)
    config = run['config']
    paths = config['dataset']
    normalization = Path(paths['normalization_path'])
    if sha256_file(normalization) != paths['normalization_sha256']:
        raise ValueError('evaluation normalization hash differs from the frozen artifact')
    root = Path(paths['root'])
    if sha256_file(root / BASE_FOLDER / 'test_batch') != TEST_SHA256:
        raise ValueError('evaluation dataset does not match the verified CIFAR-10 test partition')
    base = load_cifar10(root, train=False)
    stats = json.loads(normalization.read_text(encoding='utf-8'))['statistics']
    device = _resolve_training_device({'runtime': {'device': device}})
    checkpoint_sha256 = run['artifacts']['best.pt']
    state = load_checkpoint(run_directory / 'best.pt', identity=run['identity'], kind='best')
    model = make_model(config)
    model.load_state_dict(state['model'])
    model = InferenceLogits(model)
    expected_ids = np.arange(len(base), dtype=np.int64)
    dataset = IndexedCIFAR10(base, expected_ids, 'test', stats, config['seed'])
    conditions = build_conditions()
    destination = Path(output_root) / run_directory.name
    with checkpoint_directory(destination, resume=destination.exists()), _training_runtime(device, config['seed']):
        environment = capture_environment(device)
        code = capture_code_identity(Path(__file__).resolve().parents[1])
        provenance = EvaluationProvenance(
            run_directory.name, config['variant'], config['seed'], 'CIFAR-10', checkpoint_sha256,
            run['identity']['config_hash'], paths['split_sha256'], paths['normalization_sha256'],
            code['git_sha'], environment['environment_id'],
        )
        eval_path = destination / 'evaluation_manifest.json'
        intent = {'schema_version': 2, 'run_id': run_directory.name,
                  'checkpoint_sha256': checkpoint_sha256, 'device': str(device), 'batch_size': batch_size,
                  'environment': environment, 'code': code, 'approval_sha256': run['approval_sha256']}
        if local_plan is not None:
            intent['local_plan_sha256'] = plan_sha
        intent_path = destination / 'evaluation_intent.json'
        if intent_path.exists():
            if json.loads(intent_path.read_text(encoding='utf-8')) != intent:
                raise ValueError('evaluation resume requires the original backend, batch size and checkpoint')
        elif any(destination.iterdir()):
            raise ValueError(f'evaluation directory is missing its original intent: {destination}')
        else:
            write_json_atomic(intent_path, intent)
        artifacts = {}
        for condition in conditions:
            name = condition_id(condition)
            folder = destination / name
            if not folder.exists():
                if eval_path.exists():
                    raise ValueError(f'completed evaluation is missing {folder}')
                result = evaluate_condition(model, _raw_test_batches(dataset, batch_size), condition,
                                            normalization=stats, expected_indices=expected_ids,
                                            provenance=provenance, device=device, profile='core',
                                            include_raw=True)
                write_condition(folder, result)
            summary, _, targets, _, _ = read_condition(folder, condition, expected_ids)
            if (any(summary[field.name] != getattr(provenance, field.name)
                    for field in fields(EvaluationProvenance))
                    or not np.array_equal(targets, dataset.labels)):
                raise ValueError(f'evaluation provenance or targets differ: {folder}')
            artifacts[name] = {file: sha256_file(folder / file) for file in ('summary.json', 'predictions.npz')}
        record = {**intent, 'artifacts': artifacts}
        if eval_path.exists():
            if json.loads(eval_path.read_text(encoding='utf-8')) != record:
                raise ValueError('evaluation manifest changed since the original evaluation')
        else:
            write_json_atomic(eval_path, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--run', type=Path)
    selection.add_argument('--training-root', type=Path, help='verify all selected runs, then evaluate the matrix')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--approval', type=Path)
    source.add_argument('--local-plan', type=Path, help='evaluate checkpoints from an exported local training plan')
    parser.add_argument('--output-root', type=Path, default=PREDICTION_ROOT)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    try:
        local_plan = load_local_evaluation_plan(args.local_plan) if args.local_plan else None
        if args.run is not None:
            runs = [args.run]
        elif local_plan is not None:
            planned_runs, _ = local_plan
            runs = [args.training_root / name for name in planned_runs]
            for run in runs:
                verify_local_run(run, planned_runs)
        else:
            approval = verify_approval(args.approval)
            runs = [args.training_root / name for name in approval['runs']]
            for run in runs:
                approved_run(run, args.approval)
        print(f'Evaluating {len(runs)} checkpoint(s)', flush=True)
        for run in runs:
            print(f'Starting {run.name}', flush=True)
            result = evaluate_run(run, args.output_root, args.approval, device=args.device,
                                  batch_size=args.batch_size, local_plan=local_plan)
            print(result['run_id'], len(result['artifacts']), 'conditions', flush=True)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    sys.exit(main())
