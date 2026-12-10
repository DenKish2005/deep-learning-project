import csv
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from scripts.aggregate_v2 import aggregate_results, f03_tables, historical_f03_runs
from scripts import aggregate_v2, analyze_paired
from scripts.analyze_paired import compare_inputs, paired_groups, replay_differences
from scripts.paired_figures import example_pixels
from scripts.run_v2 import build_plan, plan_record
from src import evaluate_v2
from src.adaptive_model import make_model
from src.evaluate import EvaluationProvenance, build_conditions, evaluate_condition
from src.evaluate_v2 import read_condition, write_condition
from src.data import compute_normalization
from src.utils import sha256_file


class FlatLogits(nn.Module):
    def forward(self, raw, norm):
        assert raw.shape == norm.shape
        return torch.zeros((len(norm), 10), device=norm.device)


def test_t07_condition_metrics_and_per_id_hashes(tmp_path):
    torch.manual_seed(23)
    data = torch.randint(0, 256, (10, 3, 32, 32), dtype=torch.uint8)
    ids = torch.arange(10)
    y = torch.arange(10)
    stats = compute_normalization(data.permute(0, 2, 3, 1).numpy(), ids.numpy())
    condition = build_conditions()[5]
    digest = 'b' * 64
    provenance = EvaluationProvenance('fake', 'test', 42, 'CIFAR-10', digest, digest, digest,
                                      digest, 'git', 'env')
    options = {'normalization': stats, 'expected_indices': ids.numpy(), 'provenance': provenance,
               'include_raw': True}
    rows = [(data[:4], y[:4], ids[:4]), (data[4:], y[4:], ids[4:])]
    first = evaluate_condition(FlatLogits(), rows, condition, **options)
    second = evaluate_condition(FlatLogits(), reversed(rows), condition, **options)
    write_condition(tmp_path / 'a', first)
    write_condition(tmp_path / 'b', second)
    a = read_condition(tmp_path / 'a', condition, ids.numpy())
    b = read_condition(tmp_path / 'b', condition, ids.numpy())
    compare_inputs(a, b)
    assert replay_differences(a, b, atol=0, rtol=0)['max_absolute_logit_difference'] == 0
    assert a[0]['accuracy'] == .1 and a[0]['macro_f1'] == pytest.approx(1 / 55)
    assert sum(a[0]['confusion_matrix'][0]) == 1
    assert a[4].dtype == np.dtype('S64')
    source = SimpleNamespace(data=data.permute(0, 2, 3, 1).numpy(), targets=y.tolist())
    row = {'id': 3, 'target': 3, 'condition': 'gaussian_noise-s5',
           'input_sha256': a[4][3].decode('ascii')}
    original, corrupted = example_pixels(source, row, condition, normalization=stats)
    assert np.array_equal(original, source.data[3].astype(np.float32) / 255.)
    assert not np.array_equal(original, corrupted)
    with pytest.raises(ValueError, match='input hash differs'):
        example_pixels(source, {**row, 'input_sha256': digest}, condition, normalization=stats)
    with pytest.raises(ValueError, match='duplicate'):
        evaluate_condition(FlatLogits(), rows + rows, condition, **options)
    with pytest.raises(ValueError, match='missing'):
        evaluate_condition(FlatLogits(), rows[:1], condition, **options)
    changed = data.clone()
    changed[0].zero_()
    mismatch = evaluate_condition(FlatLogits(), [(changed, y, ids)], condition, **options)
    write_condition(tmp_path / 'different', mismatch)
    with pytest.raises(ValueError, match='different inputs'):
        compare_inputs(a, read_condition(tmp_path / 'different', condition, ids.numpy()))
    summary_path = tmp_path / 'a' / 'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    summary['accuracy'] = .5
    summary_path.write_text(json.dumps(summary), encoding='utf-8')
    with pytest.raises(ValueError, match='cannot be reconstructed'):
        read_condition(tmp_path / 'a', condition, ids.numpy())
    assert sha256_file(tmp_path / 'a' / 'predictions.npz') == a[0]['predictions_sha256']


def test_t08_p0_matrix_coverage_and_statistics():
    plan = build_plan()
    assert len(plan) == plan_record(plan)['training_runs'] == 51
    assert plan_record(plan)['evaluation_rows'] == 816
    with pytest.raises(ValueError, match='duplicate'):
        build_plan(variants=['M08', 'M08'])
    rows = []
    for cfg in plan:
        variant, seed = cfg['variant'], cfg['seed']
        acc = .5 + ({42: .01, 123: .02, 2026: .03}[seed] if variant in ('L03', 'L06', 'L09') else 0)
        for condition in build_conditions():
            rows.append({**condition, 'variant': variant, 'seed': seed, 'accuracy': acc,
                         'macro_f1': acc, 'best_epoch': 100})
    frame = pd.DataFrame(rows)
    table = aggregate_results(frame)
    assert len(table['loco_transfer']) == 81
    assert table['primary_overall']['mean_pp'].item() == pytest.approx(2.)
    assert table['primary_overall']['sample_sd_pp'].item() == pytest.approx(1.)
    assert table['primary_overall']['n_pairs'].item() == 9
    with pytest.raises(ValueError, match='incomplete'):
        aggregate_results(frame.iloc[:-1])
    with pytest.raises(ValueError, match='duplicate'):
        aggregate_results(pd.concat([frame, frame.iloc[:1]]))


def test_f03_compares_budgets_using_only_complete_seed_pairs():
    current = pd.DataFrame([
        ('M01', 42, .90, 81), ('M02', 42, .91, 87),
        ('M01', 123, .92, 83), ('M02', 123, .91, 89),
        ('M01', 2026, .89, 80),
    ], columns=['variant', 'seed', 'clean_accuracy', 'best_epoch'])
    tables = f03_tables(historical_f03_runs(), current)
    detail = tables['clean_gap_by_seed'].set_index(['protocol', 'seed'])
    summary = tables['clean_gap_summary'].set_index('protocol')
    historical = detail.loc['core-v1']
    assert list(historical.index) == [42, 123, 2026]
    assert historical['gap_pp'].tolist() == pytest.approx([-.43, -1.08, -.21])
    assert historical['clean_best_epoch'].tolist() == [35, 38, 34]
    assert historical['robust_best_epoch'].tolist() == [40, 40, 39]
    assert summary.loc['core-v1', 'epochs'] == 40
    assert summary.loc['core-v1', 'n_pairs'] == 3
    assert summary.loc['core-v1', 'gap_mean_pp'] == pytest.approx(-1.72 / 3)
    assert summary.loc['core-v2', 'epochs'] == 100
    assert summary.loc['core-v2', 'n_pairs'] == 2
    assert summary.loc['core-v2', 'n_unpaired_seeds'] == 1
    assert summary.loc['core-v2', 'gap_mean_pp'] == pytest.approx(0)
    assert summary.loc['core-v2', 'gap_sample_sd_pp'] == pytest.approx(np.sqrt(2))
    assert detail.loc[('core-v2', 42), 'robust_best_epoch'] == 87
    assert np.isnan(detail.loc[('core-v2', 2026), 'gap_pp'])
    duplicated = pd.concat([current, current.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match='not unique'):
        f03_tables(historical_f03_runs(), duplicated)


def test_t07_full_condition_id_coverage(tmp_path):
    original_ids = torch.arange(10000)
    target = original_ids % 10
    pixels = torch.randint(0, 256, (10, 3, 32, 32), dtype=torch.uint8)
    normal = compute_normalization(pixels.permute(0, 2, 3, 1).numpy(), np.arange(10))
    digest = '1' * 64
    provenance = EvaluationProvenance('full-test', 'fixture', 42, 'synthetic', digest, digest,
                                      digest, digest, 'git', 'cpu')
    condition = build_conditions()[0]
    batches = ((pixels[labels], labels, ids) for ids, labels in
               zip(original_ids.split(127), target.split(127), strict=True))
    result = evaluate_condition(FlatLogits(), batches, condition, normalization=normal,
                                expected_indices=original_ids.numpy(), provenance=provenance,
                                include_raw=True)
    write_condition(tmp_path / 'synthetic', result)
    exported = read_condition(tmp_path / 'synthetic', condition, original_ids.numpy())
    assert len(exported[1]) == len(set(exported[1])) == 10000
    assert exported[0]['n_correct'] == 1000


def test_paired_groups_follow_original_ids():
    ids = np.array([20, 1, 12, 0])
    targets = np.zeros(4, dtype=int)
    baseline = np.eye(10)[[1, 0, 1, 0]]
    full = np.eye(10)[[0, 1, 1, 0]]
    groups = paired_groups(ids, targets, baseline, full)
    assert [(row['id'], row['group']) for row in groups] == [
        (0, 'both_correct'), (1, 'harmed'), (12, 'both_wrong'), (20, 'corrected')]


def test_f02_figure_provenance_rejects_changed_summary(tmp_path):
    directory = tmp_path / 'approved'
    folder = directory / 'gaussian_noise-s5'
    folder.mkdir(parents=True)
    summary = {'profile': 'core', 'run_id': 'approved', 'checkpoint_sha256': 'c' * 64,
               'config_hash': 'b' * 64, 'predictions_sha256': 'd' * 64,
               'normalization_hash': analyze_paired.DATASET['normalization_sha256']}
    path = folder / 'summary.json'
    path.write_text(json.dumps(summary), encoding='utf-8')
    manifest = {'run_id': summary['run_id'], 'checkpoint_sha256': summary['checkpoint_sha256'],
                'artifacts': {folder.name: {'summary.json': sha256_file(path),
                                            'predictions.npz': summary['predictions_sha256']}}}
    source = directory, manifest, summary['config_hash']
    analyze_paired._verify_figure_provenance(source, folder.name, summary)
    path.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='inconsistent evaluation provenance'):
        analyze_paired._verify_figure_provenance(source, folder.name, summary)


def test_replay_cli_exports_only_mismatches_by_original_id(tmp_path, monkeypatch):
    ids = np.array([12, 20, 43, 55])
    targets = np.zeros(len(ids), dtype=np.int64)
    replay_targets = targets.copy()
    replay_targets[1] = 1
    logits = np.zeros((len(ids), 10), dtype=np.float32)
    logits[:, 0] = 1
    replay_logits = logits.copy()
    replay_logits[2, 1] = 2
    replay_logits[3, 0] += .001
    hashes = np.full(len(ids), b'1' * 64, dtype='S64')
    replay_hashes = hashes.copy()
    replay_hashes[0] = b'2' * 64
    metadata = {'checkpoint_sha256': '3' * 64, 'environment_id': 'original',
                'condition_hash': '4' * 64}
    baseline = metadata, ids, targets, logits, hashes
    replay = ({**metadata, 'environment_id': 'replay', 'condition_hash': '5' * 64},
              ids, replay_targets, replay_logits, replay_hashes)
    monkeypatch.setattr(analyze_paired, 'read_condition',
                        lambda path, *_: baseline if path.parent.name == 'original' else replay)
    output = tmp_path / 'summary.csv'
    differences = tmp_path / 'differences.csv'
    argv = ['original', 'replay', '--replay', '--atol', '.01', '--rtol', '.01',
            '--output', str(output), '--differences', str(differences)]
    assert analyze_paired.main(argv) == 1
    with output.open(newline='', encoding='utf-8') as stream:
        summary = list(csv.DictReader(stream))
    assert len(summary) == 16
    assert summary[0]['baseline_environment_id'] == 'original'
    assert summary[0]['replay_environment_id'] == 'replay'
    assert {name: summary[0][name] for name in
            ('input_hash_mismatches', 'target_mismatches',
             'label_mismatches', 'logits_outside_tolerance')} == {
                 'input_hash_mismatches': '1', 'target_mismatches': '1',
                 'label_mismatches': '1', 'logits_outside_tolerance': '1'}
    with differences.open(newline='', encoding='utf-8') as stream:
        details = list(csv.DictReader(stream))
    assert len(details) == 16 * 3
    assert [row['id'] for row in details if row['condition'] == 'clean-s0'] == ['12', '20', '43']
    assert details[0]['replay_input_sha256'] == '2' * 64
    assert details[1]['replay_target'] == '1'
    assert details[2]['replay_prediction'] == '1'
    assert details[2]['logit_classes_outside_tolerance'] == '[1]'

    monkeypatch.setattr(analyze_paired, 'read_condition', lambda *args: baseline)
    assert analyze_paired.main(argv) == 0
    with differences.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == list(analyze_paired.REPLAY_DETAIL_FIELDS)
        assert list(reader) == []


def test_local_evaluation_plan_checks_config_and_excludes_approved_checkpoints(tmp_path, monkeypatch):
    config, = build_plan(variants=['M01'], seeds=[42], device='cpu')
    plan = plan_record([config])
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan), encoding='utf-8')
    runs, digest = evaluate_v2.load_local_evaluation_plan(path)
    assert runs == plan['runs'] and digest == sha256_file(path)
    name, = runs
    run = {'config': config, 'identity': {'config_hash': runs[name]['config_sha256']},
           'approval_sha256': None}
    monkeypatch.setattr(evaluate_v2, 'verify_run', lambda _: run)
    assert evaluate_v2.verify_local_run(tmp_path / name, runs) == run
    with pytest.raises(ValueError, match='absent from the local evaluation plan'):
        evaluate_v2.verify_local_run(tmp_path / 'another-run', runs)
    run['approval_sha256'] = 'a' * 64
    with pytest.raises(ValueError, match='does not match the local evaluation plan'):
        evaluate_v2.verify_local_run(tmp_path / name, runs)
    plan['runs'][name]['config_sha256'] = '0' * 64
    path.write_text(json.dumps(plan), encoding='utf-8')
    with pytest.raises(ValueError, match='mismatched run ID or config digest'):
        evaluate_v2.load_local_evaluation_plan(path)


def test_local_aggregation_rejects_a_different_evaluation_plan(tmp_path, monkeypatch):
    config, = build_plan(variants=['M01'], seeds=[42], device='cpu')
    planned = plan_record([config])['runs']
    name, = planned
    config_digest = planned[name]['config_sha256']
    checkpoint_digest = '1' * 64
    run = {'config': config, 'identity': {'config_hash': config_digest},
           'artifacts': {'best.pt': checkpoint_digest}, 'approval_sha256': None}
    monkeypatch.setattr(aggregate_v2, 'verify_local_run', lambda *_: run)
    evaluation = tmp_path / 'evaluations'
    (evaluation / name).mkdir(parents=True)
    (evaluation / name / 'evaluation_manifest.json').write_text(json.dumps({
        'run_id': name, 'checkpoint_sha256': checkpoint_digest,
        'approval_sha256': None, 'local_plan_sha256': '2' * 64,
    }), encoding='utf-8')
    with pytest.raises(ValueError, match='inconsistent evaluation matrix'):
        aggregate_v2.read_matrix({name: config_digest}, evaluation, tmp_path / 'training',
                                 local_plan=(planned, '3' * 64))


@pytest.mark.parametrize('local', [False, True])
def test_v2_checkpoint_evaluation_and_resume_on_synthetic_partition(tmp_path, monkeypatch, local):
    class SyntheticPartition:
        train = False
        data = np.random.default_rng(3).integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)
        targets = [0, 1, 2, 3]

        def __len__(self):
            return len(self.targets)

    base = SyntheticPartition()
    dataset_dir = tmp_path / evaluate_v2.BASE_FOLDER
    dataset_dir.mkdir()
    test_file = dataset_dir / 'test_batch'
    test_file.write_bytes(b'synthetic fixture')
    normalization = tmp_path / 'norm.json'
    normalization.write_text(json.dumps({
        'statistics': compute_normalization(base.data, np.arange(len(base))),
    }), encoding='utf-8')
    config, = build_plan(variants=['M08'], seeds=[42], device='cpu')
    config['dataset'].update(root=str(tmp_path), normalization_path=str(normalization),
                             normalization_sha256=sha256_file(normalization))
    artifact = '1' * 64
    run = {'config': config, 'artifacts': {'best.pt': artifact},
           'identity': {'config_hash': artifact}, 'approval_sha256': None if local else artifact}
    state = {'model': make_model(config).state_dict()}
    monkeypatch.setattr(evaluate_v2, 'approved_run', lambda *_: run)
    monkeypatch.setattr(evaluate_v2, 'load_checkpoint', lambda *a, **k: state)
    monkeypatch.setattr(evaluate_v2, 'load_cifar10', lambda *a, **k: base)
    monkeypatch.setattr(evaluate_v2, 'TEST_SHA256', sha256_file(test_file))
    options = {'device': 'cpu', 'batch_size': 2}
    if local:
        monkeypatch.setattr(evaluate_v2, 'verify_run', lambda _: run)
        options['local_plan'] = ({'run': {'config': config, 'config_sha256': artifact}}, '2' * 64)
    first = evaluate_v2.evaluate_run(tmp_path / 'run', tmp_path / 'out', None, **options)
    assert len(first['artifacts']) == 16
    assert first.get('local_plan_sha256') == ('2' * 64 if local else None)
    assert first['approval_sha256'] == (None if local else artifact)
    assert evaluate_v2.evaluate_run(tmp_path / 'run', tmp_path / 'out', None, **options) == first
    with pytest.raises(ValueError, match='original backend'):
        evaluate_v2.evaluate_run(tmp_path / 'run', tmp_path / 'out', None, **{**options, 'batch_size': 4})
