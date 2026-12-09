from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.checkpoints import load_checkpoint
from src.config_v2 import CORE_TRAINING, DATASET, ZERO_LOSS, run_id
from src.data import compute_normalization
from src.paired_data import make_v2_loaders
from src import train_v2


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


def test_core_requires_team_approval():
    cfg = {**pilot_config(), 'profile': 'core', 'training': CORE_TRAINING}
    with pytest.raises(ValueError, match='team approval'):
        train_v2.train_run(cfg, root=Path('tmp/unused'))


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
