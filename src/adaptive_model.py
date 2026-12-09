"""Core-v2 classifier and learned modulation from raw RGB."""

from typing import NamedTuple

import torch
from torch import nn

from src.models import CompactCNN
from src.utils import stable_seed


class ModelOutput(NamedTuple):
    logits: torch.Tensor
    features: torch.Tensor
    event_logits: torch.Tensor | None
    severity_logits: torch.Tensor | None


class WideCompactCNN(CompactCNN):
    architecture = 'wider_compact_cnn_v2'

    def __init__(self, width, dropout=.2):
        self.widths = (width, 2 * width, 4 * width)
        super().__init__(dropout=dropout)

    def get_extra_state(self):
        return {**super().get_extra_state(), 'widths': self.widths}


class PairedCNN(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def _classify(self, activation):
        features = self.backbone.flatten(self.backbone.avgpool(activation))
        logits = self.backbone.classifier(self.backbone.dropout(features))
        return logits, features

    def forward(self, raw, norm):
        logits, features = self._classify(self.backbone.features(norm))
        return ModelOutput(logits, features, None, None)


class FeatureModulation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.coefficients = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 2 * channels))
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)

    def forward(self, features, z):
        scale, bias = (.1 * self.coefficients(z).tanh()).chunk(2, dim=1)
        return (1 + scale[:, :, None, None]) * features + bias[:, :, None, None]


class AdaptiveCNN(PairedCNN):
    def __init__(self, events=4, *, modulation=True, backbone=None):
        if events not in (3, 4):
            raise ValueError('AdaptiveCNN requires 3 LOCO or 4 full event classes')
        super().__init__(CompactCNN() if backbone is None else backbone)
        layers = []
        for n_in, n_out in ((3, 16), (16, 32)):
            layers.extend((nn.Conv2d(n_in, n_out, 3, padding=1), nn.GroupNorm(4, n_out),
                           nn.ReLU(), nn.MaxPool2d(2)))
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
        self.modulation = nn.ModuleList(
            FeatureModulation(width) for width in self.backbone.widths[:2]) if modulation else None
        self.event_head = nn.Linear(32, events)
        self.severity_head = nn.Linear(32, 3)

    def forward(self, raw, norm):
        if (raw.ndim != 4 or raw.shape != norm.shape or raw.shape[1:] != (3, 32, 32)
                or not len(raw) or raw.device != norm.device or raw.dtype != norm.dtype):
            raise ValueError('raw and norm must be aligned N×3×32×32 tensors on the same device')
        z = self.encoder(raw)
        activation = norm
        for index, layer in enumerate(self.backbone.features):
            activation = layer(activation)
            if self.modulation is not None and index in (6, 13):
                activation = self.modulation[index // 7](activation, z)
        logits, features = self._classify(activation)
        return ModelOutput(logits, features, self.event_head(z), self.severity_head(z))


def make_model(config, *, dropout=.2):
    """Isolate initialization from training RNG and match shared backbone weights."""
    with torch.random.fork_rng(devices=[]):
        seed = config['seed']
        torch.default_generator.manual_seed(stable_seed(seed, 'v2_backbone'))
        kind = config['model']
        backbone = (WideCompactCNN(config['width'], dropout) if kind == 'wide'
                    else CompactCNN(dropout=dropout))
        if kind == 'adaptive':
            torch.default_generator.manual_seed(stable_seed(seed, 'v2_encoder'))
            events = 3 if config['policy'].startswith('LOCO-') else 4
            return AdaptiveCNN(events, backbone=backbone)
        return PairedCNN(backbone)


@torch.inference_mode()
def model_cost(model):
    """Count trainable parameters and per-image Conv2d/Linear MACs on 32×32 RGB."""
    macs = 0

    def count(layer, inputs, output):
        nonlocal macs
        if isinstance(layer, nn.Conv2d):
            terms = layer.weight[0].numel()
        else:
            terms = layer.in_features
        macs += output.numel() * terms

    layers = (layer for layer in model.modules() if isinstance(layer, (nn.Conv2d, nn.Linear)))
    handles = [layer.register_forward_hook(count) for layer in layers]
    original_mode = model.training
    try:
        model.eval()
        sample = next(model.parameters()).new_zeros((1, 3, 32, 32))
        model(sample, sample)
    finally:
        for handle in handles:
            handle.remove()
        model.train(original_mode)
    return {'parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'macs': macs}
