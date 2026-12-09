import json
from zipfile import ZipFile

import pytest

from scripts import package_v2
from src.utils import sha256_file


def _training_fixture(root, run_id, *, approval_sha256=None):
    directory = root / run_id
    directory.mkdir(parents=True)
    for name in package_v2.TRAIN_FILES:
        (directory / name).write_text(name, encoding='utf-8')
    (directory / 'unlisted.log').write_text('scratch file', encoding='utf-8')
    profile = 'pilot' if approval_sha256 is None else 'core'
    return {
        'config': {'profile': profile},
        'artifacts': {name: sha256_file(directory / name) for name in package_v2.ARTIFACTS},
        'identity': {'config_hash': 'b' * 64, 'environment_id': 'synthetic'},
        'epochs': 1 if profile == 'pilot' else 100,
        'approval_sha256': approval_sha256,
    }


def test_pilot_archive_checks_members_and_restores_exact_files(tmp_path, monkeypatch):
    root = tmp_path / 'runs'
    run_id = 'core-v2-pilot-M01-s42-123456789012'
    run = _training_fixture(root, run_id)
    monkeypatch.setattr(package_v2, 'verify_run', lambda _: run)
    archive = tmp_path / 'pilots.zip'
    manifest = package_v2.create_archive(archive, root, pilots=True)
    assert len(manifest['files']) == len(package_v2.TRAIN_FILES)
    assert not any(name.endswith('unlisted.log') for name in manifest['files'])
    digest = sha256_file(archive)
    duplicate = tmp_path / 'pilots_again.zip'
    package_v2.create_archive(duplicate, root, pilots=True)
    assert sha256_file(duplicate) == digest
    restored = tmp_path / 'restored'
    assert package_v2.verify_archive(archive, expected_sha256=digest.upper(),
                                     restore=restored) == (manifest, digest)
    for path, expected in manifest['files'].items():
        assert sha256_file(restored / path) == expected
    with pytest.raises(FileExistsError):
        package_v2.verify_archive(archive, restore=restored)
    with pytest.raises(FileExistsError):
        package_v2.create_archive(archive, root, pilots=True)
    with pytest.raises(ValueError, match='does not match the transfer record'):
        package_v2.verify_archive(archive, expected_sha256='a' * 64)

    changed = tmp_path / 'damaged.zip'
    with ZipFile(archive) as original, ZipFile(changed, 'x') as damaged:
        for name in original.namelist():
            damaged.writestr(name, b'changed' if name.endswith('/best.pt') else original.read(name))
    destination = tmp_path / 'damaged_restore'
    with pytest.raises(ValueError, match='member SHA-256 differs'):
        package_v2.verify_archive(changed, restore=destination)
    assert not destination.exists()


def test_core_archive_binds_predictions_to_the_approved_run(tmp_path, monkeypatch):
    training_root = tmp_path / 'runs'
    evaluation_root = tmp_path / 'eval'
    approval = tmp_path / 'approval.json'
    approval.write_text('synthetic approval', encoding='utf-8')
    run_id = 'core-v2-core-M08-s42-123456789012'
    run = _training_fixture(training_root, run_id, approval_sha256=sha256_file(approval))
    monkeypatch.setattr(package_v2, 'verify_approval', lambda _: {'runs': {run_id: 'b' * 64}})
    monkeypatch.setattr(package_v2, 'approved_run', lambda *_: run)
    directory = evaluation_root / run_id
    artifacts = {}
    for condition in package_v2._condition_names():
        folder = directory / condition
        folder.mkdir(parents=True)
        for name in package_v2.EVAL_FILES:
            (folder / name).write_text(condition + name, encoding='utf-8')
        artifacts[condition] = {name: sha256_file(folder / name) for name in package_v2.EVAL_FILES}
    intent = {'schema_version': 2, 'run_id': run_id, 'checkpoint_sha256': run['artifacts']['best.pt'],
              'approval_sha256': run['approval_sha256']}
    (directory / 'evaluation_intent.json').write_text(json.dumps(intent), encoding='utf-8')
    manifest_file = directory / 'evaluation_manifest.json'
    manifest_file.write_text(json.dumps({**intent, 'artifacts': artifacts}), encoding='utf-8')
    archive = tmp_path / 'core.zip'
    manifest = package_v2.create_archive(archive, training_root, approval=approval,
                                         evaluation_root=evaluation_root)
    assert manifest['includes_predictions']
    assert manifest['files']['approval.json'] == run['approval_sha256']
    assert sum(name.endswith('predictions.npz') for name in manifest['files']) == 16
    assert package_v2.verify_archive(archive)[0] == manifest

    manifest_file.write_text(json.dumps({**intent, 'checkpoint_sha256': 'f' * 64,
                                         'artifacts': artifacts}), encoding='utf-8')
    rejected = tmp_path / 'rejected.zip'
    with pytest.raises(ValueError, match='does not belong to the completed run'):
        package_v2.create_archive(rejected, training_root, approval=approval,
                                  evaluation_root=evaluation_root)
    assert not rejected.exists()
