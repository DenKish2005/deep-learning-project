"""Aligned core-v2 views and a train/validation-only CIFAR-10 entry point."""

from pathlib import Path
from typing import NamedTuple

import torch
from torchvision.datasets import CIFAR10

from src.corruption_policy_v2 import CorruptionPolicyV2
from src.data import (BASE_FOLDER, FILE_MD5, DataIntegrityError, IndexedCIFAR10,
                      _check_torchvision_contract, _make_loader, _validate_partition,
                      _verify_file, load_normalization, load_split)
from src.utils import sha256_file, stable_seed


TRAIN_FILES = {
    'batches.meta': 'f962466ef690d46b226450fb9aadc74ba4bc64a76aa526b5827fe4bc5c7125cb',
    'data_batch_1': '54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd',
    'data_batch_2': '766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8',
    'data_batch_3': '0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9',
    'data_batch_4': '3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b',
    'data_batch_5': 'd91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154',
}
SPLIT_SHA256 = '1dc8e61a237d7e8fd3ac3c2dea4787e6a82f8f235d74993386af9074f6e1d284'
SPLIT_MANIFEST_SHA256 = '8742e5d48e4001e7f6a61f924bc524ab33f2276a256bc716407a98fc9bc86a21'
NORMALIZATION_SHA256 = '332c2958a59036b68b6db2b71020dcd2aa0ab021f2a91a32cb351bf446095688'


class _TrainingCIFAR10(CIFAR10):
    # torchvision otherwise checks both partitions when constructing either one.
    test_list = []


class PairedSample(NamedTuple):
    raw0: torch.Tensor
    raw1: torch.Tensor
    norm0: torch.Tensor
    norm1: torch.Tensor
    y: int
    id: int
    event: int
    severity: int


class PairedDataset(IndexedCIFAR10):
    """Produce two views of one original train ID and clean-only validation."""

    def __init__(self, base, indices, mode, normalization, run_seed, *, policy, epoch=0):
        if mode not in ('train', 'val') or not isinstance(policy, CorruptionPolicyV2):
            raise ValueError('paired data requires a train/val partition and a v2 policy')
        if mode == 'val' and policy.mode != 'clean':
            raise ValueError('validation selection uses only clean views')
        super().__init__(base, indices, mode, normalization, run_seed, epoch)
        self.pair_policy = policy

    def __getitem__(self, position):
        original_id = int(self.indices[position])
        raw0 = self._raw_view(original_id)
        if self.pair_policy.mode == 'clean':
            raw1, event, severity = raw0, 0, 0
        else:
            generator = torch.Generator().manual_seed(stable_seed(
                self.run_seed, self.epoch, original_id, 'train_corruption'))
            raw1, event, severity = self.pair_policy(raw0, generator=generator)
        norm0 = (raw0 - self.mean) / self.std
        norm1 = (raw1 - self.mean) / self.std if event else norm0
        return PairedSample(raw0, raw1, norm0, norm1, int(self.labels[original_id]),
                            original_id, event, severity)


def load_training_data(paths):
    """Verify only original-train files, then load frozen IDs and statistics."""
    root = Path(paths['root'])
    split = Path(paths['split_path'])
    normalization = Path(paths['normalization_path'])
    for path, expected in (
        (split, SPLIT_SHA256),
        (split.with_name('split_manifest.json'), SPLIT_MANIFEST_SHA256),
        (normalization, NORMALIZATION_SHA256),
    ):
        if path.is_symlink() or not path.is_file() or sha256_file(path) != expected:
            raise DataIntegrityError(f'core-v2 frozen artifact mismatch: {path}')
    _check_torchvision_contract()
    for name, expected in TRAIN_FILES.items():
        if _verify_file(root / BASE_FOLDER / name, FILE_MD5[name])['sha256'] != expected:
            raise DataIntegrityError(f'core-v2 training file SHA-256 mismatch: {name}')
    base = _TrainingCIFAR10(root=root, train=True, download=False)
    _validate_partition(base, True)
    train, val = load_split(split, base.targets)
    stats = load_normalization(base.data, base.targets, split, normalization)['statistics']
    return base, train, val, stats


def make_v2_loaders(config, *, data=None):
    """Construct only training and clean validation loaders."""
    base, train, val, stats = load_training_data(config['dataset']) if data is None else data
    training = config['training']
    runtime = config['runtime']
    if training.get('train_limit') is not None:
        train = train[:training['train_limit']]
    if training.get('val_limit') is not None:
        val = val[:training['val_limit']]
    train_data = PairedDataset(base, train, 'train', stats, config['seed'],
                               policy=CorruptionPolicyV2(config['policy']))
    val_data = PairedDataset(base, val, 'val', stats, config['seed'],
                             policy=CorruptionPolicyV2('clean'))
    return tuple(_make_loader(dataset, training['batch_size'], runtime['num_workers'],
                              runtime['device']) for dataset in (train_data, val_data))
