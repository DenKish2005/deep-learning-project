"""Core-v2 classification and degradation objectives."""

from torch.nn import functional as F


def _masked_mean(values, mask):
    return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def compute_losses(out0, out1, meta, weights):
    """Return scalar CE and active regularizers. Severity zero denotes identity."""
    target, event, severity = meta.y, meta.event, meta.severity
    cls = .5 * (F.cross_entropy(out0.logits, target) + F.cross_entropy(out1.logits, target))
    corrupted = severity > 0
    zero = cls.new_zeros(())
    con = zero
    event_loss = zero
    sev = zero
    if weights['con']:
        con = _masked_mean(1 - F.cosine_similarity(out0.features, out1.features), corrupted)
    if weights['event']:
        event_loss = F.cross_entropy(out1.event_logits, event)
    if weights['sev']:
        per_sample = F.cross_entropy(out1.severity_logits, (severity - 1).clamp_min(0), reduction='none')
        sev = _masked_mean(per_sample, corrupted)
    total = cls + weights['con'] * con + weights['event'] * event_loss + weights['sev'] * sev
    return {'total': total, 'cls': cls, 'con': con, 'event': event_loss, 'sev': sev}
