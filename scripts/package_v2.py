"""Create, verify and restore a transfer archive for completed core-v2 runs."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZipInfo

from src.config_v2 import verify_approval
from src.evaluate import build_conditions
from src.evaluate_v2 import approved_run, condition_id
from src.train_v2 import ARTIFACTS, CHECKPOINT_ROOT, verify_run
from src.utils import sha256_file


MANIFEST = 'archive_manifest.json'
RUN_PATTERN = re.compile(r'core-v2-(core|pilot)-(?:M0[1-8]|L0[1-9])-s\d+-[0-9a-f]{12}')
TRAIN_FILES = (*ARTIFACTS, 'run_manifest.json')
EVAL_FILES = ('summary.json', 'predictions.npz')
EVAL_METADATA = ('evaluation_intent.json', 'evaluation_manifest.json')


def _condition_names():
    return tuple(condition_id(condition) for condition in build_conditions())


def _run_record(run):
    return {'best_checkpoint_sha256': run['artifacts']['best.pt'],
            'config_sha256': run['identity']['config_hash'],
            'environment_id': run['identity']['environment_id'], 'epochs': run['epochs']}


def _evaluation_files(directory, run):
    manifest_path = directory / 'evaluation_manifest.json'
    intent_path = directory / 'evaluation_intent.json'
    manifest = json.loads(manifest_path.read_bytes())
    intent = json.loads(intent_path.read_bytes())
    expected = {key: value for key, value in manifest.items() if key != 'artifacts'}
    if (manifest['schema_version'] != 2 or manifest['run_id'] != directory.name
            or manifest['checkpoint_sha256'] != run['artifacts']['best.pt']
            or manifest['approval_sha256'] != run['approval_sha256']
            or intent != expected or set(manifest['artifacts']) != set(_condition_names())):
        raise ValueError(f'evaluation does not belong to the completed run: {directory}')
    paths = {intent_path: sha256_file(intent_path), manifest_path: sha256_file(manifest_path)}
    for condition, artifacts in manifest['artifacts'].items():
        if set(artifacts) != set(EVAL_FILES):
            raise ValueError(f'incomplete evaluation artifacts: {directory}/{condition}')
        paths.update({directory / condition / name: digest for name, digest in artifacts.items()})
    return paths


def _run_ids(root, pilots, approval, selection):
    if pilots:
        available = {entry.name for entry in root.iterdir()
                     if entry.is_dir() and entry.name.startswith('core-v2-pilot-')}
    else:
        available = set(verify_approval(approval)['runs'])
    selected = sorted(available) if selection is None else sorted(selection)
    if (not selected or len(selected) != len(set(selected)) or not set(selected) <= available
            or any(RUN_PATTERN.fullmatch(name) is None for name in selected)):
        raise ValueError('archive requires unique run IDs from the selected profile')
    return selected


def _archive_sources(training_root, *, pilots, approval, evaluation_root, selection):
    if pilots and evaluation_root is not None:
        raise ValueError('pilot archives contain train/validation artifacts only')
    run_ids = _run_ids(training_root, pilots, approval, selection)
    sources = {}
    runs = {}
    for run_id in run_ids:
        directory = training_root / run_id
        run = verify_run(directory) if pilots else approved_run(directory, approval)
        if run['config']['profile'] != ('pilot' if pilots else 'core'):
            raise ValueError(f'run profile disagrees with archive: {directory}')
        manifest_path = directory / 'run_manifest.json'
        sources.update({f'checkpoints/{run_id}/{name}': (directory / name, digest)
                        for name, digest in run['artifacts'].items()})
        sources[f'checkpoints/{run_id}/run_manifest.json'] = (manifest_path, sha256_file(manifest_path))
        runs[run_id] = _run_record(run)
        if evaluation_root is not None:
            evaluation = evaluation_root / run_id
            sources.update({f'predictions/{run_id}/{path.relative_to(evaluation).as_posix()}': (path, digest)
                            for path, digest in _evaluation_files(evaluation, run).items()})
    if not pilots:
        sources['approval.json'] = (approval, sha256_file(approval))
    return {'schema_version': 1, 'profile': 'pilot' if pilots else 'core', 'runs': runs,
            'includes_predictions': evaluation_root is not None,
            'files': {name: digest for name, (_, digest) in sorted(sources.items())}}, sources


def _validate_manifest(manifest):
    fields = {'schema_version', 'profile', 'runs', 'includes_predictions', 'files'}
    if (not isinstance(manifest, dict) or set(manifest) != fields
            or not isinstance(manifest['runs'], dict) or not isinstance(manifest['files'], dict)):
        raise ValueError('invalid archive manifest')
    profile = manifest['profile']
    if manifest['schema_version'] != 1 or profile not in ('core', 'pilot') or not manifest['runs']:
        raise ValueError('invalid archive manifest')
    if type(manifest['includes_predictions']) is not bool or (
        profile == 'pilot' and manifest['includes_predictions']
    ):
        raise ValueError('invalid prediction scope in archive')
    allowed = {'approval.json'} if profile == 'core' else set()
    for run_id, run in manifest['runs'].items():
        match = RUN_PATTERN.fullmatch(run_id)
        if match is None or match.group(1) != profile:
            raise ValueError(f'invalid run ID in archive: {run_id}')
        allowed.update(f'checkpoints/{run_id}/{name}' for name in TRAIN_FILES)
        if (not isinstance(run, dict)
                or run.get('best_checkpoint_sha256') != manifest['files'].get(f'checkpoints/{run_id}/best.pt')):
            raise ValueError(f'inconsistent checkpoint SHA-256 in archive: {run_id}')
        if manifest['includes_predictions']:
            allowed.update(f'predictions/{run_id}/{name}' for name in EVAL_METADATA)
            allowed.update(f'predictions/{run_id}/{condition}/{name}'
                           for condition in _condition_names() for name in EVAL_FILES)
    if (set(manifest['files']) != allowed
            or any(not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None
                   for digest in manifest['files'].values())):
        raise ValueError('archive manifest contains an unexpected file or invalid SHA-256')


def _verified_payload(archive, destination=None):
    with ZipFile(archive, 'r') as bundle:
        raw = bundle.read(MANIFEST)
        manifest = json.loads(raw)
        _validate_manifest(manifest)
        names = bundle.namelist()
        if len(names) != len(set(names)) or set(names) != {MANIFEST, *manifest['files']}:
            raise ValueError('archive contains missing, duplicate or unexpected members')
        for name, expected in manifest['files'].items():
            digest = sha256()
            with bundle.open(name) as source:
                if destination is None:
                    for chunk in iter(lambda: source.read(1024 * 1024), b''):
                        digest.update(chunk)
                else:
                    path = destination / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open('xb') as output:
                        for chunk in iter(lambda: source.read(1024 * 1024), b''):
                            digest.update(chunk)
                            output.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f'archive member SHA-256 differs: {name}')
        if destination is not None:
            (destination / MANIFEST).write_bytes(raw)
    return manifest


def create_archive(archive, training_root, *, pilots=False, approval=None,
                   evaluation_root=None, selection=None):
    if pilots == (approval is not None):
        raise ValueError('select the pilot profile or provide team approval')
    if archive.exists() or archive.is_symlink():
        raise FileExistsError(archive)
    manifest, sources = _archive_sources(training_root, pilots=pilots, approval=approval,
                                         evaluation_root=evaluation_root, selection=selection)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.bundle-', dir=archive.parent) as temporary:
        candidate = Path(temporary) / 'bundle.zip'
        with ZipFile(candidate, 'x') as bundle:
            bundle.writestr(ZipInfo(MANIFEST), json.dumps(manifest, indent=2, sort_keys=True) + '\n')
            for name, (path, _) in sorted(sources.items()):
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f'archive source must be a regular file: {path}')
                with path.open('rb') as source, bundle.open(ZipInfo(name), 'w', force_zip64=True) as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
        _verified_payload(candidate)
        os.link(candidate, archive)
    return manifest


def verify_archive(archive, *, expected_sha256=None, restore=None):
    digest = sha256_file(archive)
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError('archive SHA-256 does not match the transfer record')
    if restore is None:
        manifest = _verified_payload(archive)
    else:
        if restore.exists() or restore.is_symlink():
            raise FileExistsError(restore)
        restore.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.bundle-', dir=restore.parent) as temporary:
            staged = Path(temporary) / 'restore'
            staged.mkdir()
            manifest = _verified_payload(archive, staged)
            for run_id in manifest['runs']:
                run = verify_run(staged / 'checkpoints' / run_id)
                if (_run_record(run) != manifest['runs'][run_id]
                        or run['approval_sha256'] != manifest['files'].get('approval.json')):
                    raise ValueError(f'archive metadata differs from restored run: {run_id}')
            if restore.exists() or restore.is_symlink():
                raise FileExistsError(restore)
            if sha256_file(archive) != digest:
                raise ValueError('archive changed during verification')
            staged.rename(restore)
    return manifest, digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('create', help='package completed runs')
    create.add_argument('archive', type=Path)
    create.add_argument('--training-root', type=Path, default=CHECKPOINT_ROOT)
    mode = create.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pilots', action='store_true')
    mode.add_argument('--approval', type=Path)
    create.add_argument('--evaluation-root', type=Path)
    create.add_argument('--run-id', action='append', dest='selection')
    verify = commands.add_parser('verify', help='verify every member and optionally restore runs')
    verify.add_argument('archive', type=Path)
    verify.add_argument('--sha256')
    verify.add_argument('--restore', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == 'create':
            manifest = create_archive(args.archive, args.training_root, pilots=args.pilots,
                                      approval=args.approval, evaluation_root=args.evaluation_root,
                                      selection=args.selection)
            digest = sha256_file(args.archive)
        else:
            manifest, digest = verify_archive(args.archive, expected_sha256=args.sha256,
                                              restore=args.restore)
    except (OSError, BadZipFile, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f'{exc}\n')
    print(f"{manifest['profile']}: {len(manifest['runs'])} runs, "
          f"{len(manifest['files'])} files, SHA-256 {digest}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
