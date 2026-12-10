"""Deterministic single/paired training, selected checkpoints and run records."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch.nn import functional as F

from src.adaptive_model import ModelOutput, make_model, model_cost
from src.checkpoints import CheckpointRun, capture_rng, checkpoint_directory, load_checkpoint, restore_rng
from src.config_v2 import load_v2_config, run_id, validate_v2_config, verify_approval
from src.corruption_policy_v2 import CorruptionPolicyV2, HOLDOUT
from src.losses_v2 import compute_losses
from src.paired_data import TRAIN_FILES, make_v2_loaders
from src.train import _initial_state_sha256, _resolve_training_device, _training_runtime
from src.utils import (capture_code_identity, capture_environment, config_hash, json_sha256,
                       sha256_file, write_json_atomic)


CHECKPOINT_ROOT = Path('outputs/checkpoints/core-v2')
ARTIFACTS = ('intent.json', 'history.csv', 'best.pt', 'last.pt')


def _split_outputs(output):
    chunks = [tensor.chunk(2) if tensor is not None else (None, None) for tensor in output]
    return tuple(ModelOutput(*view) for view in zip(*chunks, strict=True))


def run_epoch(model, loader, device, config, optimizer=None):
    train = optimizer is not None
    model.train(train)
    paired = train and config['views'] == 2
    sums = torch.zeros(7, device=device, dtype=torch.float64)
    event_counts = torch.zeros(len(loader.dataset.pair_policy.events), dtype=torch.long)
    started = perf_counter()
    with torch.set_grad_enabled(train):
        for batch in loader:
            y = batch.y.to(device, non_blocking=True)
            if paired:
                raw = torch.cat((batch.raw0, batch.raw1)).to(device)
                norm = torch.cat((batch.norm0, batch.norm1)).to(device)
                out0, out1 = _split_outputs(model(raw, norm))
                meta = batch._replace(y=y, event=batch.event.to(device),
                                      severity=batch.severity.to(device))
                losses = compute_losses(out0, out1, meta, config['loss'])
                logits = out1.logits
            else:
                raw, norm = batch.raw1.to(device, non_blocking=True), batch.norm1.to(device, non_blocking=True)
                logits = model(raw, norm).logits
                ce = F.cross_entropy(logits, y)
                losses = {'total': ce, 'cls': ce, **dict.fromkeys(('con', 'event', 'sev'), ce.new_zeros(()))}
            if train:
                optimizer.zero_grad(set_to_none=True)
                losses['total'].backward()
                optimizer.step()
            event_counts += torch.bincount(batch.event, minlength=len(event_counts))
            n_corrupted = (batch.severity > 0).sum().item()
            sums += torch.stack((losses['total'].detach() * len(y), losses['cls'].detach() * len(y),
                                 losses['con'].detach() * n_corrupted, losses['event'].detach() * len(y),
                                 losses['sev'].detach() * n_corrupted, (logits.argmax(1) == y).sum(),
                                 y.new_tensor(len(y))))
    total, cls, con, event, sev, correct, count = sums.tolist()
    corrupted = event_counts[1:].sum().item()
    expected = len(loader.dataset)
    if count != expected or not all(math.isfinite(v) for v in (total, cls, con, event, sev)):
        raise RuntimeError('incomplete epoch or non-finite losses')
    return {
        'loss': total / count, 'cls': cls / count, 'con': con / max(1, corrupted),
        'event': event / count, 'sev': sev / max(1, corrupted), 'accuracy': correct / count,
        'count': int(count), 'seconds': perf_counter() - started, 'event_counts': event_counts.tolist(),
    }


def _train_epochs(model, loaders, config, device, checkpoints, *, last=None, stop_after=None):
    training = config['training']
    train_loader, val_loader = loaders
    optimizer = torch.optim.AdamW(model.parameters(), lr=training['lr'],
                                  weight_decay=training['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training['epochs'])
    history = []
    best_model = None
    best_epoch = None
    best_score = (-1., -float('inf'))
    if last is not None:
        model.load_state_dict(last['model'])
        optimizer.load_state_dict(last['optimizer'])
        scheduler.load_state_dict(last['scheduler'])
        restore_rng(last['rng'], device, loaders)
        history = last['history']
        best_model, best_epoch = last['best_model'], last['best_epoch']
        best_score = (last['best_val_accuracy'], -last['best_val_loss'])
        checkpoints.sync_outputs(last)
    for epoch in range(len(history) + 1, (stop_after or training['epochs']) + 1):
        started = perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        lr = optimizer.param_groups[0]['lr']
        train_loader.dataset.set_epoch(epoch)
        train = run_epoch(model, train_loader, device, config, optimizer)
        val = run_epoch(model, val_loader, device, config)
        peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
        score = (val['accuracy'], -val['loss'])
        improved = score > best_score
        if improved:
            loaded = model.state_dict()
            best_model = {name: value.detach().cpu().clone() if isinstance(value, torch.Tensor)
                          else value for name, value in loaded.items()}
            best_score, best_epoch = score, epoch
        history.append({
            'epoch': epoch, 'learning_rate': lr, 'best_epoch': best_epoch,
            'train_loss': train['loss'], 'train_accuracy': train['accuracy'],
            'val_loss': val['loss'], 'val_accuracy': val['accuracy'],
            'train_seconds': train['seconds'], 'validation_seconds': val['seconds'],
            'epoch_seconds': perf_counter() - started, 'optimizer_steps': len(train_loader),
            'num_train': train['count'], 'num_val': val['count'],
            'peak_vram_bytes': peak, 'train_event_counts': json.dumps(dict(zip(
                train_loader.dataset.pair_policy.events, train['event_counts'], strict=True))),
            **{f'train_{name}': train[name] for name in ('cls', 'con', 'event', 'sev')},
            **{f'lambda_{name}': value for name, value in config['loss'].items()},
        })
        scheduler.step()
        checkpoints.save_epoch({
            'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'rng': capture_rng(device, loaders),
            'history': history, 'best_epoch': best_epoch, 'best_model': best_model,
            'best_val_accuracy': best_score[0], 'best_val_loss': -best_score[1],
        }, improved=improved)
        print(f"{checkpoints.directory.name} epoch {epoch}/{training['epochs']}: "
              f"val_acc={val['accuracy']:.4f}, {history[-1]['epoch_seconds']:.2f}s", flush=True)
    return history


def _verify_training_history(config, manifest, last, best):
    """Check observed counts and recompute checkpoint selection from validation history."""
    training = config['training']
    history = last['history']
    epochs = training['epochs']
    if last['epoch'] != epochs or manifest['epochs'] != epochs:
        raise ValueError('run is incomplete')
    sizes = (45000, 5000) if config['profile'] == 'core' else (
        training['train_limit'] or history[0]['num_train'],
        training['val_limit'] or history[0]['num_val'],
    )
    train_size, val_size = sizes
    if not 1 <= train_size <= 45000 or not 1 <= val_size <= 5000:
        raise ValueError('invalid train/validation partition sizes')
    steps = math.ceil(train_size / training['batch_size'])
    policy = CorruptionPolicyV2(config['policy'])
    expected_policy = {'events': list(policy.events), 'probabilities': list(policy.probabilities),
                       'held_out': HOLDOUT.get(policy.mode), 'validation': 'clean'}
    if manifest['policy'] != expected_policy:
        raise ValueError('recorded train/validation policy differs from the configured policy')
    selected = None
    best_score = (-1., -math.inf)
    for row in history:
        epoch = row['epoch']
        if (row['num_train'], row['num_val'], row['optimizer_steps']) != (train_size, val_size, steps):
            raise ValueError(f'incorrect partition or optimizer step budget at epoch {epoch}')
        expected_lr = .5 * training['lr'] * (1 + math.cos(math.pi * (epoch - 1) / epochs))
        if not math.isclose(row['learning_rate'], expected_lr, rel_tol=1e-12, abs_tol=0.):
            raise ValueError(f'learning rate differs from the cosine schedule at epoch {epoch}')
        counts = json.loads(row['train_event_counts'])
        if (not isinstance(counts, dict) or set(counts) != set(policy.events)
                or any(type(value) is not int or value < 0 for value in counts.values())
                or sum(counts.values()) != train_size):
            raise ValueError(f'invalid train event counts at epoch {epoch}')
        accuracy, loss = row['val_accuracy'], row['val_loss']
        if not 0 <= accuracy <= 1 or not math.isfinite(loss) or loss < 0:
            raise ValueError(f'invalid validation metrics at epoch {epoch}')
        score = accuracy, -loss
        if score > best_score:
            selected, best_score = row, score
        if row['best_epoch'] != selected['epoch']:
            raise ValueError(f'checkpoint selection differs from validation history at epoch {epoch}')
    if (best['epoch'], last['best_epoch'], manifest['best_epoch']) != (selected['epoch'],) * 3:
        raise ValueError('best checkpoint has the wrong selected epoch')
    expected_metrics = selected['val_accuracy'], selected['val_loss']
    if ((best['val_accuracy'], best['val_loss']) != expected_metrics
            or (last['best_val_accuracy'], last['best_val_loss']) != expected_metrics):
        raise ValueError('best checkpoint metrics differ from validation history')
    total = epochs * steps
    state = last['optimizer']['state']
    scheduler = last['scheduler']
    if (manifest['optimizer_steps'] != total or not state
            or any(float(entry['step']) != total for entry in state.values())):
        raise ValueError('optimizer state disagrees with the completed update budget')
    if (scheduler['last_epoch'] != epochs or scheduler['T_max'] != epochs
            or scheduler['_last_lr'] != [0.]):
        raise ValueError('scheduler state disagrees with the completed cosine schedule')


def _same_state_value(actual, expected):
    if isinstance(actual, torch.Tensor) or isinstance(expected, torch.Tensor):
        return (isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor)
                and actual.dtype == expected.dtype and torch.equal(actual, expected))
    return actual == expected


def verify_run(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'run_manifest.json').read_text(encoding='utf-8'))
    config = manifest['config']
    validate_v2_config(config)
    identity = manifest['identity']
    if (manifest['schema_version'] != 2 or manifest['status'] != 'complete'
            or directory.name != run_id(config) or identity['run_id'] != directory.name
            or identity['config_hash'] != config_hash(config)
            or set(manifest['artifacts']) != set(ARTIFACTS)):
        raise ValueError(f'invalid core-v2 run manifest: {directory}')
    for name, digest in manifest['artifacts'].items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f'run artifact changed: {directory / name}')
    intent = json.loads((directory / 'intent.json').read_text(encoding='utf-8'))
    if any(manifest[name] != value for name, value in intent.items()):
        raise ValueError(f'run intent differs from finalized manifest: {directory}')
    best = load_checkpoint(directory / 'best.pt', identity=identity, kind='best')
    last = load_checkpoint(directory / 'last.pt', identity=identity, kind='last')
    _verify_training_history(config, manifest, last, best)
    expected = last['best_model']
    if best['model'].keys() != expected.keys() or any(
        not _same_state_value(value, expected[name]) for name, value in best['model'].items()
    ):
        raise ValueError(f'best weights differ from the selected model in last.pt: {directory}')
    generated = CheckpointRun(directory, identity, config).history_rows(last)
    expected_csv = [{key: '' if value is None else str(value) for key, value in row.items()}
                    for row in generated]
    with (directory / 'history.csv').open(encoding='utf-8', newline='') as stream:
        if list(csv.DictReader(stream)) != expected_csv:
            raise ValueError(f'history.csv differs from last.pt: {directory}')
    return manifest


def train_run(config, *, root=CHECKPOINT_ROOT, approval=None, stop_after=None, local_training=False):
    validate_v2_config(config)
    core = config['profile'] == 'core'
    if local_training and (not core or approval is not None):
        raise ValueError('local training requires a core config and no approval file')
    approval_sha = None
    if core and not local_training:
        verify_approval(approval, config)
        approval_sha = sha256_file(approval)
    if stop_after is not None and not 1 <= stop_after <= config['training']['epochs']:
        raise ValueError('stop_after must name an epoch in the configured schedule')
    directory = Path(root) / run_id(config)
    with checkpoint_directory(directory, resume=directory.exists()):
        if (directory / 'run_manifest.json').exists():
            manifest = verify_run(directory)
            if core and manifest['approval_sha256'] != approval_sha:
                raise ValueError(f'run was trained under a different approval: {directory}')
            return manifest
        device = _resolve_training_device(config)
        with _training_runtime(device, config['seed']):
            return _train_locked(config, directory, device, approval_sha, stop_after)


def _train_locked(config, directory, device, approval_sha, stop_after):
    env = capture_environment(device, num_workers=config['runtime']['num_workers'])
    model = make_model(config)
    runtime_config = {**config, 'runtime': {**config['runtime'], 'device': str(device)}}
    loaders = make_v2_loaders(runtime_config)
    identity = {
        'run_id': directory.name, 'model_name': config['variant'], 'seed': config['seed'],
        'config_hash': config_hash(config), 'dataset_sha256': json_sha256(TRAIN_FILES),
        'split_hash': config['dataset']['split_sha256'],
        'normalization_hash': config['dataset']['normalization_sha256'],
        'backbone_init_sha256': _initial_state_sha256(model.backbone),
        'init_sha256': _initial_state_sha256(model), 'environment_id': env['environment_id'],
        'device': env['device'], **capture_code_identity(Path(__file__).resolve().parents[1]),
    }
    policy = CorruptionPolicyV2(config['policy'])
    intent = {
        'schema_version': 2, 'identity': identity, 'config': config, 'environment': env,
        'policy': {'events': list(policy.events), 'probabilities': list(policy.probabilities),
                   'held_out': HOLDOUT.get(policy.mode), 'validation': 'clean'},
        'cost': {**model_cost(model), 'views': config['views'],
                 'forward_calls_per_update': 1, 'batch_norm': 'joint' if config['views'] == 2 else 'single'},
        'approval_sha256': approval_sha,
    }
    intent_path = directory / 'intent.json'
    if intent_path.exists():
        recorded = json.loads(intent_path.read_text(encoding='utf-8'))
        if recorded != intent:
            changed = [key for key in intent if recorded.get(key) != intent[key]]
            raise ValueError(f'incompatible resume: {", ".join(changed)}')
    elif any(directory.iterdir()):
        raise ValueError(f'cannot resume without the original intent: {directory}')
    else:
        write_json_atomic(intent_path, intent)
    checkpoints = CheckpointRun(directory, identity, config)
    last = checkpoints.load_last() if (directory / 'last.pt').exists() else None
    if last is None and any((directory / name).exists() for name in ('best.pt', 'history.csv')):
        raise ValueError(f'recovery checkpoint missing: {directory}')
    history = _train_epochs(model.to(device), loaders, config, device, checkpoints,
                            last=last, stop_after=stop_after)
    complete = len(history) == config['training']['epochs']
    if not complete:
        return {**intent, 'status': 'interrupted', 'epochs': len(history)}
    manifest = {**intent, 'status': 'complete', 'epochs': len(history),
                'best_epoch': history[-1]['best_epoch'],
                'optimizer_steps': sum(row['optimizer_steps'] for row in history),
                'artifacts': {name: sha256_file(directory / name) for name in ARTIFACTS}}
    write_json_atomic(directory / 'run_manifest.json', manifest)
    return verify_run(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument('--approval', type=Path)
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args(argv)
    try:
        result = train_run(load_v2_config(args.config), root=args.root, approval=args.approval,
                           stop_after=args.stop_after)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f'{exc}\n')
    print(result['identity']['run_id'], result['status'])


if __name__ == '__main__':
    sys.exit(main())
