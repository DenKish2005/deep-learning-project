from types import SimpleNamespace
import math

import pytest
import torch
from torch.nn import functional as F

from src.adaptive_model import ModelOutput
from src.losses_v2 import compute_losses


def test_t05_numeric_and_backward():
    cls = torch.zeros(2, 10, requires_grad=True)
    feature0 = torch.tensor([[1., 0.], [1., 0.]], requires_grad=True)
    feature1 = torch.tensor([[-1., 0.], [0., 1.]], requires_grad=True)
    event = torch.zeros(2, 4, requires_grad=True)
    severity = torch.zeros(2, 3, requires_grad=True)
    meta = SimpleNamespace(y=torch.tensor([0, 1]), event=torch.tensor([0, 2]),
                           severity=torch.tensor([0, 3]))
    weights = {'con': .5, 'event': .2, 'sev': .1}
    losses = compute_losses(ModelOutput(cls, feature0, None, None),
                            ModelOutput(cls, feature1, event, severity), meta, weights)
    expected = {'cls': math.log(10), 'con': 1., 'event': math.log(4), 'sev': math.log(3)}
    expected['total'] = expected['cls'] + sum(weights[key] * expected[key] for key in weights)
    assert {name: val.item() for name, val in losses.items()} == pytest.approx(expected)
    losses['total'].backward()
    assert all(torch.isfinite(t.grad).all() for t in (cls, feature0, feature1, event, severity))
    assert torch.count_nonzero(severity.grad[0]) == 0


def test_t05_empty_masks_and_disabled_losses():
    meta = SimpleNamespace(y=torch.tensor([2, 1]), event=torch.zeros(2, dtype=torch.long),
                           severity=torch.zeros(2, dtype=torch.long))
    weights = {'con': .5, 'event': .2, 'sev': .1}
    out = ModelOutput(torch.randn(2, 10, requires_grad=True), torch.zeros(2, 128),
                      torch.zeros(2, 4), torch.zeros(2, 3))
    losses = compute_losses(out, out, meta, weights)
    assert losses['con'].item() == losses['sev'].item() == 0
    assert torch.isfinite(losses['total'])
    no_aux = ModelOutput(out.logits, out.features, None, None)
    off = compute_losses(no_aux, no_aux, meta, dict.fromkeys(weights, 0.))
    assert torch.equal(off['total'], F.cross_entropy(no_aux.logits, meta.y))
