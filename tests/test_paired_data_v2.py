from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Subset

from src.corruption_policy_v2 import HOLDOUT, CorruptionPolicyV2
from src.corruptions import CorruptionPolicy
from src.data import BASE_FOLDER, IndexedCIFAR10, compute_normalization
from src.paired_data import TRAIN_FILES, PairedDataset, load_training_data


def fixture():
    rng = np.random.default_rng(12)
    base = SimpleNamespace(train=True, data=rng.integers(
        0, 256, (16, 32, 32, 3), dtype=np.uint8), targets=np.arange(16) % 10)
    ids = np.arange(16)
    return base, ids, compute_normalization(base.data, ids)


def by_id(loader):
    return {int(sample.id): sample for batch in loader for sample in map(
        batch.__class__._make, zip(*batch, strict=True))}


def test_t02_views_and_workers():
    base, ids, stats = fixture()
    paired = PairedDataset(base, ids, 'train', stats, 42, epoch=2,
                           policy=CorruptionPolicyV2('full'))
    v1 = IndexedCIFAR10(base, ids, 'train', stats, 42, epoch=2,
                       policy=CorruptionPolicy((.50, .17, .17, .16)))
    direct = by_id(DataLoader(paired, batch_size=4))
    reversed_workers = by_id(DataLoader(Subset(paired, list(reversed(range(len(ids))))),
                                      batch_size=5, num_workers=2,
                                      multiprocessing_context='spawn'))
    assert direct.keys() == reversed_workers.keys()
    for original_id, sample in direct.items():
        assert all(torch.equal(a, b) for a, b in zip(sample, reversed_workers[original_id], strict=True))
        assert torch.equal(sample.norm1, v1[original_id][0])
        assert sample.y == base.targets[original_id]
        assert torch.equal(sample.norm0, (sample.raw0 - paired.mean) / paired.std)
        if sample.event == 0:
            assert sample.severity == 0 and torch.equal(sample.raw0, sample.raw1)
    with pytest.raises(ValueError, match='clean views'):
        PairedDataset(base, ids, 'val', stats, 42, policy=CorruptionPolicyV2('LOCO-N'))
    with pytest.raises(ValueError, match='train/val'):
        PairedDataset(base, ids, 'test', stats, 42, policy=CorruptionPolicyV2('clean'))


@pytest.mark.parametrize('mode', HOLDOUT)
def test_t03_loco_never_samples_excluded_family_and_preserves_mass(mode):
    policy = CorruptionPolicyV2(mode)
    assert HOLDOUT[mode] not in policy.events
    assert policy.probabilities[0] == .5
    assert sum(policy.probabilities) == pytest.approx(1)
    assert policy.probabilities[1:] == pytest.approx(
        (.25, .25) if mode == 'LOCO-D' else (.5 * 17 / 33, .5 * 16 / 33))
    generator = torch.Generator().manual_seed(57)
    counts = np.zeros((3, 4), dtype=int)
    pixels = torch.full((3, 8, 8), .5)
    for _ in range(2500):
        raw, event, severity = policy(pixels, generator=generator)
        counts[event, severity] += 1
        assert bool(((raw >= 0) & (raw <= 1)).all())
    assert counts.sum(axis=1) / counts.sum() == pytest.approx(policy.probabilities, abs=.04)
    assert counts[0, 1:].sum() == counts[1:, 0].sum() == 0
    assert (counts[1:, 1:] > 0).all()


def test_t01_frozen_data_loads_with_no_test_file(tmp_path):
    source = Path('data/raw') / BASE_FOLDER
    if not source.is_dir():
        pytest.skip('local verified CIFAR-10 train files are required')
    train_only = tmp_path / BASE_FOLDER
    train_only.mkdir()
    for name in TRAIN_FILES:
        shutil.copyfile(source / name, train_only / name)
    _, train, val, stats = load_training_data({
        'root': str(tmp_path), 'split_path': 'data/splits/cifar10_split_v1.npz',
        'normalization_path': 'data/splits/normalization.json',
    })
    assert (len(train), len(val)) == (45000, 5000)
    assert np.array_equal(np.union1d(train, val), np.arange(50000))
    assert stats['samples'] == len(train)
