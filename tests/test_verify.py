"""Speculative sampling must not change the output distribution."""

import torch

from src.verify import verify


def test_sampled_tokens_follow_the_target_distribution():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    vocab, trials = 6, 200_000
    p = torch.softmax(torch.randn(2, vocab) * 1.5, -1)
    q = torch.softmax(torch.randn(1, vocab) * 1.5, -1)  # a deliberately different draft
    counts = torch.zeros(vocab)
    for _ in range(trials):
        draft = torch.multinomial(q[0], 1, generator=gen)
        n, extra = verify(p, q, draft, greedy=False, generator=gen)
        first = int(draft[0]) if n == 1 else extra
        counts[first] += 1
    empirical = counts / trials
    assert torch.allclose(empirical, p[0], atol=0.005), (empirical, p[0])


def test_greedy_accepts_only_matching_argmax():
    p = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.5, 0.5]])
    q = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    n, extra = verify(p, q, torch.tensor([1, 1]), greedy=True)
    assert (n, extra) == (1, 0)
