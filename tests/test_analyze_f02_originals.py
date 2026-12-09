from collections import Counter

import numpy as np
import pytest

from scripts.analyze_f02 import _examples_for_condition, _read_original_prediction
from src.utils import sha256_file


@pytest.mark.parametrize(('fault', 'message'), [
    ('digest', 'SHA-256 mismatch'),
    ('ids', 'verified test partition'),
    ('labels', 'verified test partition'),
    ('count', 'published accuracy'),
    (None, None),
])
def test_original_prediction_validates_file_ids_labels_and_accuracy(tmp_path, fault, message):
    path = tmp_path / 'original.npz'
    targets = np.array([2, 6], dtype=np.int64)
    ids = np.arange(2, dtype=np.int64)
    logits = np.eye(10, dtype=np.float32)[[2, 6]]
    np.savez(path, indices=ids[::-1] if fault == 'ids' else ids,
             targets=targets[::-1] if fault == 'labels' else targets, logits=logits)
    row = {
        'predictions_path': str(path),
        'predictions_sha256': '0' * 64 if fault == 'digest' else sha256_file(path),
        'n_correct': '1' if fault == 'count' else '2',
        'accuracy': '1.0',
    }
    if message:
        with pytest.raises(ValueError, match=message):
            _read_original_prediction(row, targets)
        return
    read_ids, read_logits = _read_original_prediction(row, targets)
    np.testing.assert_array_equal(read_ids, ids)
    np.testing.assert_array_equal(read_logits, logits)


def test_fixed_examples_count_all_images_and_keep_lowest_ids_and_empty_groups():
    ids = np.array([8, 4, 5, 3, 6, 1, 7, 2])
    targets = np.zeros(len(ids), dtype=np.int64)
    logits = np.eye(10, dtype=np.float32)
    clean = logits[(ids != 8).astype(int)]
    robust = logits[(ids == 8).astype(int)]
    examples = _examples_for_condition('gaussian_noise-s5', ids, targets, clean, robust)
    groups = Counter(row['group'] for row in examples)
    assert groups == {'corrected': 4, 'harmed': 1, 'both_wrong': 1, 'both_correct': 1}
    assert [row['id'] for row in examples if row['group'] == 'corrected'] == [1, 2, 3, 4]
    assert {row['group']: row['group_size'] for row in examples} == {
        'corrected': 7, 'harmed': 1, 'both_wrong': 0, 'both_correct': 0,
    }
    assert all('id' not in row for row in examples if row['group_size'] == 0)
