"""Render the fixed F-02 examples without selecting cases from the pictures."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.data import CLASSES
from src.evaluate import _apply_test_corruption, _input_digest, build_conditions


F02_GROUPS = ('corrected', 'harmed', 'both_wrong', 'both_correct')
F02_SEVERITIES = (3, 5)
FAMILY_TITLES = {'gaussian_noise': 'Gaussian noise', 'gaussian_blur': 'Gaussian blur',
                 'brightness': 'Darkening'}


def example_pixels(dataset, row, condition, *, normalization=None):
    original_id = int(row['id'])
    if not 0 <= original_id < len(dataset.targets) or int(row['target']) != dataset.targets[original_id]:
        raise ValueError(f'example target does not match the test dataset for ID {original_id}')
    original = torch.from_numpy(dataset.data[original_id].copy()).permute(2, 0, 1).contiguous()
    original = original.to(torch.float32).div_(255.)
    corrupted = _apply_test_corruption(original, original_id, condition['corruption'],
                                      condition['severity'])
    if normalization is not None:
        mean, std = (torch.tensor(normalization[key], dtype=torch.float32).view(3, 1, 1)
                     for key in ('mean', 'std'))
        normalized = (corrupted - mean) / std
        if _input_digest(corrupted, normalized, include_raw=True).hex() != row['input_sha256']:
            raise ValueError(f"reconstructed input hash differs for {row['condition']} ID {original_id}")
    return original.permute(1, 2, 0).numpy(), corrupted.permute(1, 2, 0).numpy()


def _prediction(row, prefix):
    label = int(row[f'{prefix}_prediction'])
    logits = np.asarray(row[f'{prefix}_logits'], dtype=np.float64)
    scores = np.exp(logits - logits.max())
    confidence = scores[label] / scores.sum()
    return f'{CLASSES[label]} {confidence:.0%}'


def render_example_sheets(examples, dataset, destination, *, title, models, normalization=None,
                          conditions=None, input_notes=None):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    grouped = defaultdict(list)
    for row in examples:
        grouped[row['condition'], row['group']].append(row)
    if conditions is None:
        conditions = [condition for condition in build_conditions()
                      if condition['severity'] in F02_SEVERITIES]
    keys = {(f"{condition['corruption']}-s{condition['severity']}", group)
            for condition in conditions for group in F02_GROUPS}
    if grouped.keys() != keys:
        raise ValueError('F-02 examples must cover every requested condition and all four groups')

    # Verify all image pairs before writing any sheets.
    tiles = {}
    for condition in conditions:
        name = f"{condition['corruption']}-s{condition['severity']}"
        for group in F02_GROUPS:
            rows = grouped[name, group]
            count = int(rows[0]['group_size'])
            if len(rows) != max(1, min(4, count)) or any(int(row['group_size']) != count for row in rows):
                raise ValueError(f'example count disagrees with group size: {name}/{group}')
            if count == 0:
                tiles[name, group] = []
                continue
            ids = [int(row['id']) for row in rows]
            if ids != sorted(set(ids)):
                raise ValueError(f'example IDs must be unique and sorted: {name}/{group}')
            tiles[name, group] = [
                (row, example_pixels(dataset, row, condition, normalization=normalization))
                for row in rows
            ]

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    separator = np.ones((32, 2, 3), dtype=np.float32)
    for condition in conditions:
        family, severity = condition['corruption'], condition['severity']
        name = f'{family}-s{severity}'
        fig, axes = plt.subplots(4, 4, figsize=(12, 9.4))
        fig.subplots_adjust(left=.12, right=.985, top=.82, bottom=.045, hspace=.70, wspace=.20)
        fig.suptitle(f'{FAMILY_TITLES[family]} · severity {severity}', x=.12, ha='left',
                     y=.974, fontsize=20, fontweight='bold')
        fig.text(.12, .923, f'{title}  |  Original / corrupted  |  {models[0]} → {models[1]}',
                 fontsize=10)
        fig.text(.12, .895, 'Percentages are softmax scores for the predicted classes.', fontsize=9)
        if input_notes is not None:
            fig.text(.12, .867, input_notes[name], fontsize=9)
        try:
            for group, panels in zip(F02_GROUPS, axes, strict=True):
                count = grouped[name, group][0]['group_size']
                for panel in panels:
                    panel.axis('off')
                panels[0].text(-.08, .56, f"{group.replace('_', ' ').title()}\nn = {count:,}",
                               transform=panels[0].transAxes, fontsize=9, ha='right', va='center')
                if not tiles[name, group]:
                    panels[0].text(.1, .56, 'No examples', transform=panels[0].transAxes)
                for panel, (row, (left, right)) in zip(panels, tiles[name, group]):
                    panel.imshow(np.concatenate((left, separator, right), axis=1),
                                 interpolation='nearest')
                    y = CLASSES[int(row['target'])]
                    before, after = (_prediction(row, prefix) for prefix in ('baseline', 'comparison'))
                    panel.set_title(f"#{int(row['id'])} · true {y}\n{before} → {after}", fontsize=9)
            path = destination / f'{name}.png'
            fig.savefig(path, dpi=150)
        finally:
            plt.close(fig)
