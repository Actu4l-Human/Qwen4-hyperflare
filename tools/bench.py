#!/usr/bin/env python3
"""Prefill and decode benchmark against the running server.

Every prompt is fresh random prose (a new seed per run), so the prompt cache never resumes more than the chat template's
opening, which every prompt shares (44 tokens on v1.1.4), and each prompt looks up n-gram rows it has not touched before.
Reports the server's own prefill seconds, the prefill rate over the tokens it did prefill (prompt minus cached), and decode tokens/s.

Usage: tools/bench.py [label]      (API_URL, default http://127.0.0.1:$PORT with PORT 8888; DECODE_ONLY=1 skips prefill;
                                    API_KEY, when set, is sent as a bearer token by tools/client.py, which also
                                    checks the address, uses no proxy and never follows a redirect; a stream that
                                    ends early, carries an error or is not server-sent events is not a timing)
"""
import http.client
import math
import os
import random
import statistics
import sys
import time

import client

WORDS = ("time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point "
         "home water room mother area money story fact month lot right study book eye job word business issue "
         "side kind head house service friend father power hour game line end member law car city community name "
         "president team minute idea kid body information back parent face others level office door health person "
         "art war history party result change morning reason research girl guy moment air teacher force education "
         "river mountain signal engine garden theory market winter method bridge letter window voice paper field").split()
SIZES = [(8_000, 1), (16_000, 1), (32_000, 1), (64_000, 1)]
# The engine resumes a new conversation from the chat template's opening, which every prompt shares (44 tokens on v1.1.4).
# A prompt of random prose that reuses more than this has hit the prompt cache, and its prefill time says nothing about prefill.
MAX_SHARED_PREFIX = 256


def prose(tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    out = []
    while len(out) < tokens * 0.72:          # ~1.14 tokens a word: the prompt comes out at ~0.82 x tokens
        sentence = [rng.choice(WORDS) for _ in range(rng.randint(6, 16))]
        out += sentence[:-1] + [sentence[-1] + "."]
    return " ".join(out)


def check_fresh(rs: list) -> None:
    """Exit if a prompt of `rs` (results of run) reused more than the template's opening from the prompt cache. Explicit
    checks, not assertions: they hold under `python -O`, and a count that is not a whole number is never compared."""
    for row in rs:
        cached, prompt = row.get("cached"), row.get("prompt_tokens")
        if type(prompt) is not int or prompt <= 0 or type(cached) is not int or not 0 <= cached <= prompt:
            sys.exit("invalid prompt/cache counts: cannot tell whether the prompts are fresh")
        if cached > MAX_SHARED_PREFIX:
            sys.exit(f"prompt cache hit ({cached} tokens reused, more than the {MAX_SHARED_PREFIX} the chat template "
                     "shares): prompts are not fresh")


def prefilled(r: dict) -> int:
    """The prompt tokens the server prefilled: all but the cached ones."""
    return r["prompt_tokens"] - r["cached"]


def run(prompt: str, max_tokens: int, temperature=None) -> dict:
    """One timed streamed request. The model is client.model_id()'s (MODEL, else the listing); the caller has
    resolved it before the first timing, so only the request itself is inside the timing."""
    body = {"model": client.model_id(), "stream": True, "max_tokens": max_tokens,
            "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": prompt}]}
    if temperature is not None:
        body["temperature"] = temperature
    start, first, tf, usage, timings = time.perf_counter(), None, {}, {}, {}
    try:
        with client._open("/v1/chat/completions", body, 3600) as response:
            for chunk in client.stream_events("/v1/chat/completions", response):
                delta = (chunk["choices"][0].get("delta") or {}) if chunk.get("choices") else {}
                if (delta.get("content") or delta.get("reasoning_content")) and first is None:
                    first = time.perf_counter()
                # Runtime stats and usage can arrive in separate chunks.
                tf = chunk.get("tensorfold") or tf
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]
                usage = chunk.get("usage") or usage
        if first is None:
            sys.exit("the stream carried no output token")
        if timings:
            # Hyperflare measures prefill and the intervals *between* generated tokens in ms.
            # usage.prompt_tokens already includes cached tokens; timings.prompt_n does not.
            tf = {"tokens_per_second": timings.get("predicted_per_second"), "cached": timings.get("cache_n")}
            for field, name in (("prompt_ms", "prefill_seconds"), ("predicted_ms", "seconds")):
                ms = timings.get(field)
                if type(ms) in (float, int) and math.isfinite(ms) and ms > 0:
                    tf[name] = ms / 1000
        return normalize(tf, usage, first - start)
    except client.ApiError as exc:
        sys.exit(str(exc))
    except (OSError, http.client.HTTPException) as exc:
        sys.exit(f"the stream did not complete ({type(exc).__name__})")


def normalize(tf: dict, usage: dict, ttft: float) -> dict:
    """Combine server timings in seconds with OpenAI token usage, retaining older receipt formats."""

    def pick(*names):
        return next((tf[n] for n in names if tf.get(n) is not None), None)

    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = tf.get("cached")
    completion = usage.get("completion_tokens", tf.get("completion_tokens"))
    rate = pick("tokens_per_second", "decode_tps")
    elapsed = pick("decode_seconds", "decode_s")
    # Current native `seconds` times the tokens after the first. Keep the legacy full-count fallback.
    legacy = elapsed is not None
    if not legacy:
        elapsed = tf.get("seconds")
    if (rate is None and type(completion) is int and completion > 0
            and type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0):
        rate = (completion if legacy else completion - 1) / elapsed
    return {"prompt_tokens": usage.get("prompt_tokens", tf.get("prompt_tokens")),
            "completion_tokens": completion, "cached": cached,
            "prefill_s": pick("prefill_seconds", "prefill_s"),
            "decode_tps": rate, "decode_s": elapsed, "ttft": ttft}


def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    try:
        client.model_id()  # the server and the model are checked and named before anything is timed
    except client.ApiError as exc:
        sys.exit(str(exc))
    seed = int(time.time())
    print(f"== {label}")
    for tokens, runs in ([] if os.environ.get("DECODE_ONLY") else SIZES):
        rs = [run(prose(tokens, seed + i * 7919 + tokens) + "\n\nSummarize the text above in one sentence.", 16)
              for i in range(runs)]
        missing = [k for k in ("prompt_tokens", "cached", "prefill_s") if any(r[k] is None for r in rs)]
        if missing:
            sys.exit(f"the server's reply carries no {', '.join(missing)}: this script does not know its stats layout")
        check_fresh(rs)
        n = statistics.median(r["prompt_tokens"] for r in rs)
        done = statistics.median(prefilled(r) for r in rs)
        shared = statistics.median(r["cached"] for r in rs)
        pre = statistics.median(r["prefill_s"] for r in rs)
        ttft = statistics.median(r["ttft"] for r in rs)
        each = ", ".join("%.2f" % r["prefill_s"] for r in rs)
        print(f"prefill {n:>7,.0f} tok: {pre:7.2f} s  {done / pre:6.0f} tok/s  TTFT {ttft:6.2f} s"
              f"  ({shared:,.0f} cached; {runs} run{'s' if runs > 1 else ''}, each {each} s)")
    for name, prompt, temp in (("code greedy", "Write a Python quicksort with docstring and tests.", 0),
                               ("chat sampled", "Explain why the sky is blue in a few paragraphs.", None)):
        rs = [run(prompt, 256, temp) for _ in range(5)]
        tps = [r["decode_tps"] for r in rs]
        if not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in tps):
            sys.exit("the server's reply carries no decode speed: this script does not know its stats layout")
        print(f"decode {name:12s}: {statistics.median(tps):5.1f} tok/s (median of 5)")


if __name__ == "__main__":
    main()
