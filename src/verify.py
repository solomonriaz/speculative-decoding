"""The acceptance step of speculative sampling, as a pure function.

Leviathan, Kalman & Matias (2023), "Fast Inference from Transformers via
Speculative Decoding", and Chen et al. (2023), "Accelerating Large Language
Model Decoding with Speculative Sampling". Accepting draft token x with
probability min(1, p(x)/q(x)), and on rejection resampling from the
normalised residual max(0, p - q), makes every emitted token distributed
exactly as the target model p. tests/test_verify.py checks that by
simulation.
"""

import torch


def verify(
    p: torch.Tensor,  # (k+1, vocab) target probabilities at each draft position
    q: torch.Tensor,  # (k, vocab) draft probabilities that produced the drafts
    drafts: torch.Tensor,  # (k,) the draft tokens
    greedy: bool,
    generator: torch.Generator | None = None,
) -> tuple[int, int]:
    """Return (number of drafts accepted, the extra token to append).

    The extra token is the correction on a rejection, or a free "bonus"
    token from the target when every draft is accepted.
    """
    k = len(drafts)
    for i in range(k):
        token = int(drafts[i])
        if greedy:
            if int(p[i].argmax()) != token:
                return i, int(p[i].argmax())
            continue
        ratio = (p[i, token] / q[i, token].clamp_min(1e-20)).clamp(max=1.0)
        if torch.rand((), generator=generator, device=p.device) < ratio:
            continue
        residual = (p[i] - q[i]).clamp_min(0)
        total = residual.sum()
        dist = residual / total if total > 0 else p[i]
        return i, int(torch.multinomial(dist, 1, generator=generator))
    if greedy:
        return k, int(p[k].argmax())
    return k, int(torch.multinomial(p[k], 1, generator=generator))
