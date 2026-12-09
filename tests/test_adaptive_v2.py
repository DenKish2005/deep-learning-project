import torch
from torch.nn import functional as F

from src.adaptive_model import AdaptiveCNN, make_model, model_cost


def test_t04_identity_shapes_and_encoder_gradients():
    config = {'model': 'adaptive', 'seed': 42, 'policy': 'LOCO-N'}
    adaptive = make_model(config).eval()
    baseline = make_model({**config, 'model': 'compact'}).eval()
    for name, tensor in baseline.backbone.state_dict().items():
        other = adaptive.backbone.state_dict()[name]
        assert torch.equal(tensor, other) if isinstance(tensor, torch.Tensor) else tensor == other
    raw = torch.rand(4, 3, 32, 32)
    norm = (raw - .5) / .25
    output = adaptive(raw, norm)
    reference = baseline(raw, norm)
    assert torch.equal(output.logits, reference.logits)
    assert torch.equal(output.features, reference.features)
    assert tuple(t.shape for t in output) == ((4, 10), (4, 128), (4, 3), (4, 3))
    assert all(t.dtype == raw.dtype and t.device == raw.device for t in output)

    optimizer = torch.optim.SGD(adaptive.parameters(), lr=.01)
    target = torch.tensor([0, 1, 2, 0])
    F.cross_entropy(output.logits, target).backward()
    assert torch.count_nonzero(adaptive.encoder[0].weight.grad) == 0
    optimizer.step()
    optimizer.zero_grad()
    F.cross_entropy(adaptive(raw, norm).logits, target).backward()
    assert torch.count_nonzero(adaptive.encoder[0].weight.grad) > 0
    optimizer.zero_grad()
    output = adaptive(raw, norm)
    loss = sum(F.cross_entropy(logits, target) for logits in
               (output.logits, output.event_logits, output.severity_logits))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in adaptive.parameters())


def test_t04_modulation_off_and_cost():
    model = AdaptiveCNN(modulation=False).eval()
    raw = torch.rand(2, 3, 32, 32)
    norm = (raw - .5) / .25
    assert torch.equal(model(raw, norm).logits, model.backbone(norm))
    baseline = make_model({'model': 'compact', 'policy': 'full', 'seed': 123})
    cost = model_cost(baseline)
    assert cost == {'parameters': 288746, 'macs': 38634752}
    assert model_cost(AdaptiveCNN())['macs'] > cost['macs']
