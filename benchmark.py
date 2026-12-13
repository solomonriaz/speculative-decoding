"""Measure speculative decoding against plain decoding on GPT-2.

    python benchmark.py            # full run, writes metrics.json
    python benchmark.py --quick    # 3 prompts, for a smoke test

Target: gpt2-large (774M). Drafts: gpt2 (124M) and distilgpt2 (82M); they
share GPT-2's tokenizer, which speculative decoding requires.
"""

import argparse
import json
import pathlib
import platform
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.decode import autoregressive, speculative

ROOT = pathlib.Path(__file__).resolve().parent
NEW_TOKENS = 128
PROMPTS = [
    "The history of the Roman Empire begins",
    "In machine learning, gradient descent is",
    "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n",
    "The recipe calls for two cups of flour,",
    "Breaking news: scientists have discovered",
    "The main difference between TCP and UDP is",
    "Once upon a time, in a small village by the sea,",
    "The stock market fell sharply on Monday after",
    "To install the package, first run",
    "Photosynthesis is the process by which plants",
    "The football match ended in a draw after",
    "Dear hiring manager, I am writing to apply for",
]


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def sync(dev: str) -> None:
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def timed(fn, dev):
    sync(dev)
    start = time.perf_counter()
    out = fn()
    sync(dev)
    return out, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    prompts = PROMPTS[:3] if args.quick else PROMPTS
    dev = device()
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained("gpt2")
    load = lambda name: AutoModelForCausalLM.from_pretrained(name).to(dev).eval()
    target = load("gpt2-large")
    drafts = {"gpt2": load("gpt2"), "distilgpt2": load("distilgpt2")}
    encoded = [tok(p, return_tensors="pt").input_ids[0].to(dev) for p in prompts]

    # Warm up kernels so the first timed run is not penalised.
    autoregressive(target, encoded[0], 8)
    speculative(target, drafts["gpt2"], encoded[0], 8, k=4)

    base_out, base_time = [], 0.0
    for ids in encoded:
        (out, _), t = timed(lambda: autoregressive(target, ids, NEW_TOKENS), dev)
        base_out.append(out)
        base_time += t
    base_tps = len(encoded) * NEW_TOKENS / base_time

    results = {
        "setup": {
            "device": dev,
            "machine": platform.machine(),
            "target": "gpt2-large",
            "prompts": len(encoded),
            "new_tokens_per_prompt": NEW_TOKENS,
            "dtype": "float32",
        },
        "baseline_greedy": {"tokens_per_second": round(base_tps, 1)},
        "greedy": {},
    }
    for name, draft in drafts.items():
        for k in [1, 2, 3, 4, 5, 6, 8]:
            calls = prop = acc = same = 0
            total = 0.0
            for ids, ref in zip(encoded, base_out):
                (out, stats), t = timed(lambda: speculative(target, draft, ids, NEW_TOKENS, k), dev)
                total += t
                calls += stats["target_calls"]
                prop += stats["proposed"]
                acc += stats["accepted"]
                same += out == ref
            tps = len(encoded) * NEW_TOKENS / total
            results["greedy"][f"{name}_k{k}"] = {
                "draft": name,
                "k": k,
                "acceptance_rate": round(acc / prop, 4),
                "tokens_per_target_call": round(len(encoded) * NEW_TOKENS / calls, 2),
                "tokens_per_second": round(tps, 1),
                "speedup": round(tps / base_tps, 3),
                "identical_to_baseline": f"{same}/{len(encoded)}",
            }
            print(name, k, results["greedy"][f"{name}_k{k}"])

    # Sampling at temperature 1: distribution-preserving, so only speed and
    # acceptance are compared (outputs are random by design).
    gen = torch.Generator(device=dev).manual_seed(0)
    s_base = sum(timed(lambda: autoregressive(target, ids, NEW_TOKENS, 1.0, gen), dev)[1]
                 for ids in encoded)
    s_tps = len(encoded) * NEW_TOKENS / s_base
    results["baseline_sampling_t1"] = {"tokens_per_second": round(s_tps, 1)}
    results["sampling_t1"] = {}
    for k in [2, 4, 6]:
        prop = acc = 0
        total = 0.0
        for ids in encoded:
            (_, stats), t = timed(lambda: speculative(target, drafts["gpt2"], ids, NEW_TOKENS, k, 1.0, gen), dev)
            total += t
            prop += stats["proposed"]
            acc += stats["accepted"]
        tps = len(encoded) * NEW_TOKENS / total
        results["sampling_t1"][f"gpt2_k{k}"] = {
            "acceptance_rate": round(acc / prop, 4),
            "tokens_per_second": round(tps, 1),
            "speedup": round(tps / s_tps, 3),
        }
        print("sample", k, results["sampling_t1"][f"gpt2_k{k}"])

    if not args.quick:
        (ROOT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k != "greedy"}, indent=2))


if __name__ == "__main__":
    main()
