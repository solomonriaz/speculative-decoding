"""Plain and speculative decoding with KV caches, written out by hand."""

import torch
from transformers import DynamicCache

from src.verify import verify


def _probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0:
        return torch.softmax(logits.float(), -1)
    return torch.softmax(logits.float() / temperature, -1)


def _crop(cache: DynamicCache, length: int) -> None:
    """Drop cached positions past `length` (this cache API takes the
    number to remove as a negative count)."""
    extra = cache.get_seq_length() - length
    if extra > 0:
        cache.crop(-extra)


@torch.no_grad()
def _extend(model, cache: DynamicCache, tokens: torch.Tensor) -> torch.Tensor:
    """Run new tokens through the model, growing its cache; return logits."""
    out = model(input_ids=tokens[None], past_key_values=cache, use_cache=True)
    return out.logits[0]


@torch.no_grad()
def autoregressive(model, prompt: torch.Tensor, new_tokens: int, temperature: float = 0.0,
                   generator: torch.Generator | None = None) -> tuple[list[int], dict]:
    """The baseline: one target forward pass per generated token."""
    cache = DynamicCache()
    logits = _extend(model, cache, prompt)[-1]
    out: list[int] = []
    for _ in range(new_tokens):
        p = _probs(logits, temperature)
        token = int(p.argmax()) if temperature == 0 else int(torch.multinomial(p, 1, generator=generator))
        out.append(token)
        logits = _extend(model, cache, torch.tensor([token], device=prompt.device))[-1]
    return out, {"target_calls": new_tokens + 1}


@torch.no_grad()
def speculative(target, draft, prompt: torch.Tensor, new_tokens: int, k: int,
                temperature: float = 0.0, generator: torch.Generator | None = None
                ) -> tuple[list[int], dict]:
    """Draft k tokens with the small model, check them in one target pass.

    Each cache holds every token of `seq` except the ones it has not seen
    yet; before each step the unseen tail is fed in, and after a
    rejection the caches are cropped back to the accepted prefix.
    """
    greedy = temperature == 0
    device = prompt.device
    seq = prompt.tolist()
    t_cache, d_cache = DynamicCache(), DynamicCache()
    t_seen = d_seen = 0
    target_calls = proposed = accepted = 0
    start = len(seq)

    while len(seq) - start < new_tokens:
        # 1. Draft k tokens, catching the draft cache up on unseen tokens first.
        logits = _extend(draft, d_cache, torch.tensor(seq[d_seen:], device=device))[-1]
        d_seen = len(seq)
        drafts, qs = [], []
        for i in range(k):
            q = _probs(logits, temperature)
            token = int(q.argmax()) if greedy else int(torch.multinomial(q, 1, generator=generator))
            drafts.append(token)
            qs.append(q)
            if i < k - 1:
                logits = _extend(draft, d_cache, torch.tensor([token], device=device))[-1]
                d_seen += 1

        # 2. One target pass over the unseen tail plus all k drafts.
        tail = seq[t_seen:]
        logits = _extend(target, t_cache, torch.tensor(tail + drafts, device=device))
        target_calls += 1
        p = _probs(logits[len(tail) - 1:], temperature)  # k+1 rows

        # 3. Accept a prefix of the drafts, plus one token from the target.
        n, extra = verify(p, torch.stack(qs), torch.tensor(drafts, device=device), greedy, generator)
        proposed += k
        accepted += n
        seq += drafts[:n] + [extra]

        # 4. Roll caches back to what is still valid: the target saw
        #    tail + all drafts, of which tail + n drafts are kept.
        t_seen = len(seq) - 1
        _crop(t_cache, t_seen)
        d_seen = min(d_seen, len(seq) - 1)
        _crop(d_cache, d_seen)

    out = seq[start:start + new_tokens]
    return out, {"target_calls": target_calls, "proposed": proposed, "accepted": accepted}
