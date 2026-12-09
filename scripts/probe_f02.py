"""Measure spectra and controlled prediction changes on frozen validation IDs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.adaptive_model import make_model
from src.checkpoints import load_checkpoint
from src.config_v2 import DATASET
from src.corruptions import apply_corruption
from src.evaluate import build_conditions
from src.evaluate_v2 import approved_run, condition_id
from src.models import CompactCNN
from src.paired_data import load_training_data
from src.utils import capture_environment, sha256_file, stable_seed


BASE = Path('outputs/checkpoints/core-v1')
NS = 'cifar10-python/original-train/validation-f02'
OUT = Path('report/core_v2')
FREQ = np.fft.fftfreq(32)
RADIUS = np.hypot(FREQ[:, None], FREQ[None, :])
CUTOFF = .25
WINDOW = np.outer(np.hanning(32), np.hanning(32)).astype(np.float32)
BINS = np.linspace(0, RADIUS.max(), 17)


def measure_spectrum(raw):
    image = raw.numpy()
    mean = image.mean(axis=(-1, -2), keepdims=True)
    ac = np.fft.fft2((image - mean) * WINDOW)
    power = (np.abs(ac) ** 2).mean(axis=1)
    low = power[:, (RADIUS < CUTOFF) & (RADIUS > 0)].sum(axis=1)
    high = power[:, RADIUS >= CUTOFF].sum(axis=1)
    dc = np.square(mean.squeeze(axis=(-2, -1))).mean(axis=1)
    return dc, low, high, power


def interventions(raw, target_mean):
    source = raw.numpy()
    spectrum = np.fft.fft2(source)
    mean = source.mean(axis=(-1, -2), keepdims=True)

    def filtered(mask):
        result = np.fft.ifft2(spectrum * mask).real
        return result - result.mean(axis=(-1, -2), keepdims=True) + mean

    yield 'unaltered', raw, 0.
    candidates = (
        ('sham', np.fft.ifft2(spectrum).real),
        ('low_pass', filtered(RADIUS < CUTOFF)),
        ('high_pass', filtered(RADIUS >= CUTOFF)),
        ('brightness_match', source * target_mean / np.maximum(source.mean(axis=(1, 2, 3), keepdims=True), 1e-6)),
    )
    for name, values in candidates:
        # Ignore round-off at the representable endpoints when measuring clipping.
        clipped = ((values < -1e-6) | (values > 1. + 1e-6)).mean()
        yield name, torch.from_numpy(values.clip(0, 1).astype(np.float32)), clipped


def _load_models(full_run, approval):
    models = {}
    hashes = {}
    for directory in sorted(BASE.glob('*-s42-*')):
        checkpoint = directory / 'best.pt'
        state = load_checkpoint(checkpoint, kind='best')
        model = CompactCNN()
        model.load_state_dict(state['model'])
        name = state['identity']['model_name']
        models[name] = model.eval()
        hashes[name] = sha256_file(checkpoint)
    if set(models) != {'clean_cnn', 'robust_cnn'}:
        raise ValueError('both archived core-v1 seed 42 checkpoints are required')
    if full_run is not None:
        run = approved_run(full_run, approval)
        if (run['config']['variant'], run['config']['seed']) != ('M08', 42):
            raise ValueError('Full FFT probe requires the approved M08 seed 42 checkpoint')
        model = make_model(run['config'])
        model.load_state_dict(load_checkpoint(full_run / 'best.pt', kind='best')['model'])
        models['full_v2'] = model.eval()
        hashes['full_v2'] = run['artifacts']['best.pt']
    return models, hashes


def plot_probe(tables, figures):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    spectra = pd.read_csv(tables / 'f02_radial_fft.csv')
    effects = pd.read_csv(tables / 'f02_interventions.csv')
    figures.mkdir(parents=True, exist_ok=True)
    fig, (frequency, controls) = plt.subplots(1, 2, figsize=(11.7, 4.4), layout='constrained')
    labels = {'clean-s0': 'Clean', 'gaussian_noise-s5': 'Noise s5',
              'gaussian_blur-s5': 'Blur s5', 'brightness-s5': 'Darkening s5'}
    for condition, label in labels.items():
        rows = spectra[spectra['condition'] == condition]
        centers = (rows['freq_low'] + rows['freq_high']) * .5
        frequency.plot(centers, rows['mean_power'].clip(lower=1e-9), marker='.', label=label)
    frequency.set(xlabel='Spatial frequency (cycles/pixel)', ylabel='Mean power in radial bin',
                  yscale='log', title='Windowed radial power')
    frequency.legend()
    labels = {('gaussian_noise-s5', 'sham'): 'Noise · sham',
              ('gaussian_noise-s5', 'low_pass'): 'Noise · low-pass',
              ('brightness-s5', 'sham'): 'Darkening · sham',
              ('brightness-s5', 'brightness_match'): 'Darkening · brightness match'}
    x = np.arange(len(labels))
    effects = effects.set_index(['condition', 'transform', 'model'])
    for model, name, offset in (('clean_cnn', 'Clean CNN', -.18), ('robust_cnn', 'Robust CNN', .18)):
        delta = [effects.loc[(*key, model), 'delta_from_unaltered_pp'] for key in labels]
        controls.bar(x + offset, delta, width=.35, label=name)
    controls.set(xlabel='Severity 5 intervention', ylabel='Accuracy change (pp)',
                 title='Changes relative to unaltered input')
    controls.set_xticks(x, labels.values(), rotation=18, ha='right')
    controls.axhline(0., color='0.4', linewidth=.8)
    controls.legend()
    fig.suptitle('Core-v1 seed 42, fixed 1,024-image validation subset')
    fig.savefig(figures / 'f02_fft_controls.png', dpi=160)
    plt.close(fig)


@torch.inference_mode()
def run_probe(full_run, approval, output):
    base, _, val, stats = load_training_data(DATASET)
    ids = np.sort(val)[:1024]
    labels = torch.as_tensor(np.asarray(base.targets)[ids])
    clean = torch.from_numpy(base.data[ids].copy()).permute(0, 3, 1, 2).float().div_(255.).contiguous()
    mean = torch.tensor(stats['mean']).view(3, 1, 1)
    std = torch.tensor(stats['std']).view(3, 1, 1)
    models, hashes = _load_models(full_run, approval)
    curves, summary, matrices = [], [], []
    masks = [(RADIUS >= low) & (RADIUS < high if i < len(BINS) - 2 else RADIUS <= high)
             for i, (low, high) in enumerate(zip(BINS[:-1], BINS[1:], strict=True))]
    for condition in build_conditions():
        if condition['severity'] not in (0, 3, 5):
            continue
        name = condition_id(condition)
        kind, severity = condition['corruption'], condition['severity']
        raw = torch.stack([apply_corruption(x, kind, severity,
                           torch.Generator().manual_seed(stable_seed(100494, NS, int(original_id)))
                           if kind == 'gaussian_noise' else None)
                           for x, original_id in zip(clean, ids, strict=True)])
        dc, low, high, power = measure_spectrum(raw)
        for lower, upper, mask in zip(BINS[:-1], BINS[1:], masks, strict=True):
            curves.append({'condition': name, 'freq_low': lower, 'freq_high': upper,
                           'mean_power': power[:, mask].sum(axis=1).mean(), 'images': len(ids)})
        summary.append({'condition': name, 'images': len(ids), 'mean_dc': dc.mean(),
                        'mean_low_power': low.mean(), 'mean_high_power': high.mean(),
                        'high_to_low_ratio': high.sum() / max(low.sum(), 1e-12)})
        for transform, images, clipped in interventions(raw, float(mean.mean())):
            norm = (images - mean) / std
            for model_name, model in models.items():
                logits = torch.cat([model(a, b).logits if model_name == 'full_v2' else model(b)
                                    for a, b in zip(images.split(128), norm.split(128), strict=True)])
                correct = logits.argmax(1) == labels
                matrices.append({'condition': name, 'transform': transform, 'model': model_name,
                                 'n_correct': int(correct.sum()), 'n': len(ids),
                                 'accuracy': correct.float().mean().item(),
                                 'mean_brightness': images.mean().item(), 'clipped_fraction': clipped})
    tables = output / 'tables'
    manifests = output / 'manifests'
    tables.mkdir(parents=True, exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(curves).to_csv(tables / 'f02_radial_fft.csv', index=False)
    pd.DataFrame(summary).to_csv(tables / 'f02_fft_summary.csv', index=False)
    effects = pd.DataFrame(matrices)
    reference = effects[effects['transform'] == 'unaltered'].set_index(['condition', 'model'])['accuracy']
    effects['delta_from_unaltered_pp'] = 100 * (
        effects['accuracy'].to_numpy() - reference.reindex(list(zip(effects.condition, effects.model))).to_numpy())
    effects.to_csv(tables / 'f02_interventions.csv', index=False)
    plot_probe(tables, output / 'figures')
    files = ('f02_radial_fft.csv', 'f02_fft_summary.csv', 'f02_interventions.csv')
    (manifests / 'f02_probe.json').write_text(json.dumps({
        'validation_ids': ids.tolist(), 'checkpoints': hashes, 'environment': capture_environment('cpu'),
        'cutoff_cycles_per_pixel': CUTOFF, 'brightness_target': float(mean.mean()), 'namespace': NS,
        'split_sha256': DATASET['split_sha256'], 'normalization_sha256': DATASET['normalization_sha256'],
        'tables': {name: sha256_file(tables / name) for name in files},
    }, indent=2) + '\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-run', type=Path)
    parser.add_argument('--approval', type=Path)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args(argv)
    run_probe(args.full_run, args.approval, args.output)


if __name__ == '__main__':
    main()
