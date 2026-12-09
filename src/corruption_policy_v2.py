"""Frozen train policies and local auxiliary event IDs for core-v2."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate

import torch

from src.corruptions import apply_corruption


FAMILIES = ('gaussian_noise', 'gaussian_blur', 'brightness')
HOLDOUT = dict(zip(('LOCO-N', 'LOCO-B', 'LOCO-D'), FAMILIES, strict=True))
POLICIES = ('clean', 'full', *HOLDOUT)


@dataclass(frozen=True)
class CorruptionPolicyV2:
    mode: str

    def __post_init__(self):
        if self.mode not in POLICIES:
            raise ValueError(f'unknown corruption policy: {self.mode}')
        seen = [(family, weight) for family, weight in zip(FAMILIES, (17, 17, 16), strict=True)
                if family != HOLDOUT.get(self.mode) and self.mode != 'clean']
        denominator = sum(weight for _, weight in seen)
        object.__setattr__(self, 'events', ('identity', *(family for family, _ in seen)))
        object.__setattr__(self, 'probabilities',
                           ((.5,) + tuple(.5 * weight / denominator for _, weight in seen))
                           if seen else (1.,))
        object.__setattr__(self, '_cuts',
                           tuple((denominator + weight) / (2 * denominator)
                                 for weight in (0, *accumulate(w for _, w in seen[:-1])))
                           if seen else ())

    def __call__(self, raw, *, generator):
        if self.mode == 'clean':
            return raw, 0, 0
        if not isinstance(generator, torch.Generator) or generator.device != raw.device:
            raise ValueError('an explicit generator on the pixel device is required')
        draw = torch.rand((), generator=generator, device=raw.device, dtype=torch.float64).item()
        event = bisect_right(self._cuts, draw)
        if event == 0:
            return raw, 0, 0
        severity = int(torch.randint(1, 4, (), generator=generator, device=raw.device).item())
        return apply_corruption(raw, self.events[event], severity, generator), event, severity
