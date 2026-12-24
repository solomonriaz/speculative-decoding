# speculative-decoding

[![tests](https://github.com/solomonriaz/speculative-decoding/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/speculative-decoding/actions/workflows/tests.yml)

Speculative decoding written from scratch in PyTorch: a small GPT-2
drafts k tokens, and GPT-2 Large checks all of them in one forward pass.
It includes the exact acceptance rule from Leviathan et al. and Chen et
al. (2023), hand-managed KV caches that roll back on rejection, and a
benchmark on an Apple M4 (MPS, float32).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Drafting four tokens at a time is fastest. no drafting 22.5; 1 token ahead 29.3; 2 tokens ahead 35.6; 3 tokens ahead 38.1; 4 tokens ahead 41.5; 6 tokens ahead 32.1; 8 tokens ahead 32.4">
</picture>

## Results

From `metrics.json`, written by `python benchmark.py`: 12 prompts,
128 new tokens each. Target: gpt2-large (774M). Plain greedy decoding
runs at 22.5 tokens/s.

| Draft | k | Acceptance | Tokens per target pass | Tokens/s | Speedup |
|---|---:|---:|---:|---:|---:|
| gpt2 (124M) | 1 | 84.0% | 1.84 | 29.3 | 1.30× |
| gpt2 | 2 | 77.2% | 2.53 | 35.6 | 1.58× |
| gpt2 | 3 | 69.4% | 3.04 | 38.1 | 1.70× |
| **gpt2** | **4** | **65.0%** | **3.54** | **41.5** | **1.84×** |
| gpt2 | 6 | 55.0% | 4.20 | 32.1 | 1.43× |
| gpt2 | 8 | 47.4% | 4.71 | 32.4 | 1.44× |
| distilgpt2 (82M) | 4 | 50.9% | 3.01 | 36.2 | 1.61× |
| distilgpt2 | 8 | 34.8% | 3.69 | 32.1 | 1.43× |

**Greedy output is unchanged:** for every setting, all 12 outputs are
token-for-token identical to plain decoding (`identical_to_baseline`).

Sampling at temperature 1 accepts fewer drafts (44.8% at k=4), so the
gain shrinks to 1.19× (19.9 → 23.6 tokens/s). The acceptance rule is
proven to keep GPT-2 Large's distribution exactly. `tests/test_verify.py`
checks the code for that rule on a toy case, not on the GPT-2 models:
one drafted token from a 6-token vocabulary, where 200,000 draws match
the target probabilities to within 0.005.

Speedup peaks at k=4. Past that, drafting costs more than the extra
accepted tokens save, and gpt2 beats the smaller distilgpt2 because it
agrees with the target more often.

## How it works

- `src/verify.py`: accept draft x with probability min(1, p(x)/q(x)). On
  rejection, resample from max(0, p − q), normalised. If all k drafts are
  accepted, the target adds one bonus token.
- `src/decode.py`: both models keep a `DynamicCache`. After each step the
  caches are cropped back to the accepted prefix, so nothing is recomputed.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                      # acceptance-rule tests
python benchmark.py --quick    # 3 prompts, about a minute
python benchmark.py            # full run, writes metrics.json
```

## Limitations

- **One machine and one run.** Timings are wall-clock on an M4 with no
  repeats, and other CPU work was running during part of the benchmark.
  Treat the speedups as about ±10%: for example, distilgpt2 at k=2 being
  slower than at k=1 is most likely noise.
- **Batch size 1, float32, short outputs.** Results differ on GPUs, in
  half precision, and when serving many requests together.
- **Small models.** The draft is 6–10× smaller than the target. Real
  deployments pair models 10–100× apart.

## License

MIT.
