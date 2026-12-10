from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import run_v2
from src.checkpoints import load_checkpoint
from src.config_v2 import CORE_TRAINING, DATASET, ZERO_LOSS, run_id
from src.corruption_policy_v2 import CorruptionPolicyV2
from src.data import compute_normalization
from src.paired_data import make_v2_loaders
from src import train_v2
from src.utils import config_hash, sha256_file


def pilot_config():
    return {
        'schema_version': 2, 'profile': 'pilot', 'variant': 'M08', 'seed': 42,
        'model': 'adaptive', 'policy': 'full', 'views': 2, 'width': 32,
        'loss': {'con': .5, 'event': .2, 'sev': .1}, 'dataset': DATASET.copy(),
        'training': {**CORE_TRAINING, 'epochs': 2, 'batch_size': 4},
        'runtime': {'device': 'cpu', 'num_workers': 0},
    }


def test_t06_resume_restores_training_state(tmp_path, monkeypatch):
    rng = np.random.default_rng(47)
    data = rng.integers(0, 256, (16, 32, 32, 3), dtype=np.uint8)
    base = SimpleNamespace(train=True, data=data, targets=np.arange(16) % 10)
    train, val = np.arange(12), np.arange(12, 16)
    fixture = (base, train, val, compute_normalization(data, train))
    monkeypatch.setattr(train_v2, 'make_v2_loaders',
                        lambda cfg: make_v2_loaders(cfg, data=fixture))
    config = pilot_config()
    resume_root = tmp_path / 'resume'
    fresh_root = tmp_path / 'fresh'
    interrupted = train_v2.train_run(config, root=resume_root, stop_after=1)
    assert interrupted['status'] == 'interrupted'
    recovered = train_v2.train_run(config, root=resume_root)
    full = train_v2.train_run(config, root=fresh_root)
    assert recovered['best_epoch'] == full['best_epoch']
    assert recovered['optimizer_steps'] == full['optimizer_steps'] == 6
    directory = resume_root / run_id(config)
    assert train_v2.train_run(config, root=resume_root) == recovered
    replay = load_checkpoint(directory / 'last.pt')
    straight = load_checkpoint(fresh_root / run_id(config) / 'last.pt')
    for name, expected in straight['model'].items():
        actual = replay['model'][name]
        assert torch.equal(actual, expected) if isinstance(expected, torch.Tensor) else actual == expected
    assert torch.equal(replay['rng']['torch_cpu'], straight['rng']['torch_cpu'])
    assert replay['scheduler'] == straight['scheduler']
    for key, moments in straight['optimizer']['state'].items():
        for name, moment in moments.items():
            assert torch.equal(replay['optimizer']['state'][key][name], moment)
    with (directory / 'history.csv').open('a', encoding='utf-8') as stream:
        stream.write('corrupt row\n')
    with pytest.raises(ValueError, match='artifact changed'):
        train_v2.verify_run(directory)
    metadata_file = directory / 'run_manifest.json'
    recovered['artifacts']['history.csv'] = sha256_file(directory / 'history.csv')
    metadata_file.write_text(json.dumps(recovered), encoding='utf-8')
    with pytest.raises(ValueError, match='history.csv differs from last.pt'):
        train_v2.verify_run(directory)


def test_core_requires_team_approval():
    cfg = {**pilot_config(), 'profile': 'core', 'training': CORE_TRAINING}
    with pytest.raises(ValueError, match='team approval'):
        train_v2.train_run(cfg, root=Path('tmp/unused'))


def test_local_core_queue_passes_no_approval_digest(tmp_path, monkeypatch):
    config = run_v2.build_plan(variants=['M01'], seeds=[42], device='cpu')[0]
    calls = []

    def capture_training(cfg, directory, device, approval_sha, stop_after):
        calls.append((cfg, directory, approval_sha))

    monkeypatch.setattr(train_v2, '_train_locked', capture_training)
    root = tmp_path / 'runs'
    with pytest.raises(ValueError, match='team approval'):
        run_v2.run_queue([config], root, None)
    assert run_v2.run_queue([config], root, None, local_training=True)
    assert calls == [(config, root / run_id(config), None)]

    monkeypatch.setattr(run_v2, 'verify_run', lambda _: {'approval_sha256': None})
    assert run_v2.run_queue([config], root, None, verify_only=True, local_training=True)
    with pytest.raises(ValueError, match='no approval file'):
        run_v2.run_queue([config], root, tmp_path / 'approval.json', local_training=True)


def test_core_acceptance_recomputes_budget_policy_and_checkpoint_selection():
    config = run_v2.build_plan(variants=['L03'], seeds=[42])[0]
    policy = CorruptionPolicyV2(config['policy'])
    manifest = {'epochs': 100, 'best_epoch': 2, 'optimizer_steps': 35200,
                'policy': {'events': list(policy.events), 'probabilities': list(policy.probabilities),
                           'held_out': 'gaussian_noise', 'validation': 'clean'}}
    history = []
    for epoch in range(1, 101):
        accuracy = .7 if epoch <= 3 else .6
        loss = 1. if epoch == 1 else .8
        history.append({'epoch': epoch, 'best_epoch': min(epoch, 2),
                        'num_train': 45000, 'num_val': 5000, 'optimizer_steps': 352,
                        'learning_rate': .0005 * (1 + math.cos(math.pi * (epoch - 1) / 100)),
                        'train_event_counts': json.dumps({'identity': 22500, 'gaussian_blur': 11591,
                                                          'brightness': 10909}),
                        'val_accuracy': accuracy, 'val_loss': loss})
    last = {'epoch': 100, 'history': history, 'best_epoch': 2, 'best_val_accuracy': .7,
            'best_val_loss': .8, 'optimizer': {'state': {0: {'step': torch.tensor(35200.)}}},
            'scheduler': {'last_epoch': 100, 'T_max': 100, '_last_lr': [0.]}}
    best = {'epoch': 2, 'val_accuracy': .7, 'val_loss': .8}
    train_v2._verify_training_history(config, manifest, last, best)
    changes = (
        ('optimizer_steps', 351, 'step budget'),
        ('learning_rate', .001, 'cosine schedule'),
        ('train_event_counts', '{"identity": 22500, "gaussian_blur": 11590, '
                               '"brightness": 10909, "gaussian_noise": 1}', 'event counts'),
        ('best_epoch', 3, 'checkpoint selection'),
    )
    for key, value, reason in changes:
        changed = deepcopy(last)
        changed['history'][2][key] = value
        with pytest.raises(ValueError, match=reason):
            train_v2._verify_training_history(config, manifest, changed, best)
    changed = deepcopy(last)
    changed['optimizer']['state'][0]['step'] = torch.tensor(35199.)
    with pytest.raises(ValueError, match='completed update budget'):
        train_v2._verify_training_history(config, manifest, changed, best)


def test_verify_only_rejects_core_run_from_a_different_approval(tmp_path, monkeypatch):
    config = run_v2.build_plan(variants=['M01'], seeds=[42])[0]
    approval = tmp_path / 'approval.json'
    approval.write_text('synthetic approved plan', encoding='utf-8')
    monkeypatch.setattr(run_v2, 'verify_approval',
                        lambda _: {'runs': {run_id(config): config_hash(config)}})
    record = {'approval_sha256': 'f' * 64}
    monkeypatch.setattr(run_v2, 'verify_run', lambda _: record)
    root = tmp_path / 'runs'
    assert not run_v2.run_queue([config], root, approval, verify_only=True)
    failure, = root.glob('queue-*.json')
    result = json.loads(failure.read_text(encoding='utf-8'))['results'][run_id(config)]
    assert result['status'] == 'failed'
    assert 'different approval' in result['error']
    record['approval_sha256'] = sha256_file(approval)
    assert run_v2.run_queue([config], root, approval, verify_only=True)


def test_paired_controls_share_batch_order_and_init():
    cfg = pilot_config()
    pixels = np.random.default_rng(13).integers(0, 256, (16, 32, 32, 3), dtype=np.uint8)
    base = SimpleNamespace(train=True, data=pixels, targets=np.arange(16) % 10)
    train, val = np.arange(12), np.arange(12, 16)
    data = (base, train, val, compute_normalization(pixels, train))
    ctl = {**cfg, 'variant': 'M03', 'model': 'compact', 'loss': ZERO_LOSS}
    a, _ = make_v2_loaders(cfg, data=data)
    b, _ = make_v2_loaders(ctl, data=data)
    a.dataset.set_epoch(2)
    b.dataset.set_epoch(2)
    for full, control in zip(a, b, strict=True):
        assert all(torch.equal(x, y) for x, y in zip(full, control, strict=True))
    assert train_v2._initial_state_sha256(train_v2.make_model(cfg).backbone) == (
        train_v2._initial_state_sha256(train_v2.make_model(ctl).backbone))
