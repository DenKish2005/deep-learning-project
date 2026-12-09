"""Schema and approval checks for core-v2 experiment configurations."""

from datetime import date
import json
from pathlib import Path
import re

import yaml

from src.corruption_policy_v2 import POLICIES
from src.paired_data import NORMALIZATION_SHA256, SPLIT_SHA256
from src.utils import (ConfigError, _UniqueKeyLoader, _choice, _integer, _nonnegative, _path,
                       _positive, _positive_int, _range, _seed, _validate_tree, config_hash,
                       sha256_file)


SEEDS = (42, 123, 2026)
VARIANTS = tuple(f'M{i:02d}' for i in range(1, 9)) + tuple(f'L{i:02d}' for i in range(1, 10))
ZERO_LOSS = {'con': 0., 'event': 0., 'sev': 0.}
CORE_TRAINING = {
    'epochs': 100, 'batch_size': 128, 'lr': .001, 'weight_decay': .0001,
    'train_limit': None, 'val_limit': None,
}
DATASET = {
    'root': 'data/raw',
    'split_path': 'data/splits/cifar10_split_v1.npz', 'split_sha256': SPLIT_SHA256,
    'normalization_path': 'data/splits/normalization.json',
    'normalization_sha256': NORMALIZATION_SHA256,
}


def _limit(upper):
    def check(value, path):
        if value is not None:
            _range(_integer, 1, upper)(value, path)
    return check


_SCHEMA = {
    'schema_version': _choice(2), 'profile': _choice('pilot', 'core'),
    'variant': _choice(*VARIANTS), 'seed': _seed,
    'model': _choice('compact', 'wide', 'adaptive'),
    'policy': _choice(*POLICIES), 'views': _choice(1, 2), 'width': _range(_integer, 1, 128),
    'loss': {name: _nonnegative for name in ZERO_LOSS},
    'dataset': {
        'root': _path, 'split_path': _path, 'split_sha256': _choice(SPLIT_SHA256),
        'normalization_path': _path, 'normalization_sha256': _choice(NORMALIZATION_SHA256),
    },
    'training': {
        'epochs': _positive_int, 'batch_size': _positive_int, 'lr': _positive,
        'weight_decay': _nonnegative, 'train_limit': _limit(45000), 'val_limit': _limit(5000),
    },
    'runtime': {'device': _choice('cpu', 'cuda', 'auto'), 'num_workers': _range(_integer, 0)},
}


def validate_v2_config(config):
    _validate_tree(config, _SCHEMA)
    training = config['training']
    if config['model'] != 'wide' and config['width'] != 32:
        raise ConfigError('width may only change for the capacity control')
    if config['model'] != 'adaptive' and any(config['loss'][name] for name in ('event', 'sev')):
        raise ConfigError('event and severity losses require AdaptiveCNN')
    if config['views'] == 1 and any(config['loss'].values()):
        raise ConfigError('single-view training cannot use paired objectives')
    if config['profile'] == 'core':
        if config['seed'] not in SEEDS or training != CORE_TRAINING:
            raise ConfigError('core runs require frozen seeds and the 100-epoch CRS budget')
    elif training['epochs'] > 2:
        raise ConfigError('pilot runs are limited to two epochs')


def read_yaml(path):
    try:
        return yaml.load(Path(path).read_text(encoding='utf-8'), Loader=_UniqueKeyLoader)
    except (OSError, UnicodeError, yaml.YAMLError, ConfigError) as exc:
        raise ConfigError(f'cannot read {path}: {exc}') from exc


def load_v2_config(path):
    config = read_yaml(path)
    validate_v2_config(config)
    return config


def run_id(config):
    return (f"core-v2-{config['profile']}-{config['variant']}-s{config['seed']}-"
            f"{config_hash(config)[:12]}")


def verify_approval(path, config=None):
    """Check a team-supplied record of approved protocol and exact run hashes."""
    if path is None:
        raise ConfigError('core-v2 requires the documented team approval (--approval)')
    record = json.loads(Path(path).read_text(encoding='utf-8'))
    required = {'schema_version', 'date', 'lead', 'reviewer', 'protocol_sha256',
                'runs', 'scope', 'decision'}
    if not isinstance(record, dict) or record.keys() != required or record['schema_version'] != 1:
        raise ConfigError('invalid core-v2 approval schema')
    text_fields = ('date', 'lead', 'reviewer', 'decision')
    if any(not isinstance(record[field], str) or not record[field].strip() for field in text_fields):
        raise ConfigError('approval requires a date, two named participants and a decision reference')
    date.fromisoformat(record['date'])
    if record['lead'].strip().casefold() == record['reviewer'].strip().casefold():
        raise ConfigError('approval requires an independent reviewer')
    if record['protocol_sha256'] != sha256_file(Path('docs/v2/PROTOCOL.md')):
        raise ConfigError('approval points to a different protocol')
    runs = record['runs']
    if (record['scope'] not in ('full-p0', 'reduced-p0') or not isinstance(runs, dict) or not runs
            or any(not isinstance(key, str) or not isinstance(value, str)
                   or re.fullmatch(r'[0-9a-f]{64}', value) is None for key, value in runs.items())
            or (record['scope'] == 'full-p0' and len(runs) != 51)):
        raise ConfigError('approval requires the exact run IDs and full config digests')
    if config is not None and runs.get(run_id(config)) != config_hash(config):
        raise ConfigError(f'run is absent from the approved matrix: {run_id(config)}')
    return record
