#!/usr/bin/env python3
"""thinking_token_budget: the reply stops thinking at the budget and still answers.

Usage: tools/thinkcheck.py [--budgets 8,32,128]
API_URL / PORT / MODEL / API_KEY as in client.py. Greedy, thinking on, one fixed arithmetic question.

The server cuts the thinking at the budget's token with a closing sequence and decodes the answer on from there, so a
budgeted reply may report up to one reasoning token more than the budget (the cut itself).
Checks:
  1. free:    without a budget the model thinks longer than the largest budget. If it does not, no budget below can
              be shown to bind, and the result is UNCHECKED.
  2. budget:  for each budget, usage.completion_tokens_details.reasoning_tokens is at most budget + 1, the reply has
              an answer after the thinking, and it stopped by itself.
  3. stream:  the same request streamed returns the same tokens, text, reasoning text, finish reason and token counts.
  4. off:     with thinking off, a budget leaves the reply without reasoning.
The evidence is each reply's reasoning and completion token counts and, for the whole and the streamed reply, its
token hash. A count or hash the server does not report leaves that comparison UNCHECKED, never passed. What cannot be
right is a FAIL whatever else is missing: a count that is not a non-negative whole number, reasoning tokens outside
the completion tokens, text in a reply that counts no tokens for it, and a streamed reply that disagrees with the whole
one.
Exit 0 all pass, 1 any fails, 2 could not run, 3 unchecked.
"""
import argparse
import sys

sys.dont_write_bytecode = True
import client  # noqa: E402

ASK = [{"role": "user", "content": "A farmer has 17 sheep, buys 26 more, sells 9, then a third of the flock wanders off. "
                                   "How many remain? Explain your reasoning step by step before answering."}]


def counts(r: client.Reply):
    """usage.completion_tokens and usage.completion_tokens_details.reasoning_tokens as the reply reports them: each
    None when it reports none."""
    details = r.usage.get("completion_tokens_details")
    return r.usage.get("completion_tokens"), details.get("reasoning_tokens") if isinstance(details, dict) else None


def number(v):
    """v when it is a non-negative whole number (a bool is not one), else None."""
    return v if type(v) is int and v >= 0 else None


def missing(r: client.Reply):
    """None, or the token counts the reply does not report, named."""
    names = [name for name, value in zip(("completion", "reasoning"), counts(r)) if value is None]
    return f"{' and '.join(names)} token count{'s' if len(names) > 1 else ''}" if names else None


def count_problem(r: client.Reply):
    """Why the reply's token counts cannot be right, else None."""
    completion, reasoning = counts(r)
    for name, value in (("completion_tokens", completion), ("reasoning_tokens", reasoning)):
        if value is not None and number(value) is None:
            return f"usage.{name} is not a non-negative whole number"
    if number(completion) is None or number(reasoning) is None:
        return None
    if reasoning > completion:
        return f"{reasoning} reasoning tokens outside {completion} completion tokens"
    if r.content.strip() and completion == reasoning:
        return f"answer text in a reply that counts all {completion} completion tokens as reasoning"
    if reasoning == 0 and r.reasoning.strip():
        return "reasoning text in a reply that reports 0 reasoning tokens"
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--budgets", default="8,32,128", help="thinking budgets to try, in tokens")
    a = p.parse_args()
    try:
        budgets = sorted({int(b) for b in a.budgets.split(",")})
    except ValueError:
        raise client.ApiError(f"--budgets takes whole numbers separated by commas, not {a.budgets!r}") from None
    if not budgets or budgets[0] < 1:
        raise client.ApiError("--budgets needs positive numbers")
    failed, unchecked = [], []

    def fail(why):
        failed.append(why)
        print("FAIL " + why, flush=True)

    def uncheck(why):
        unchecked.append(why)
        print("UNCHECKED " + why, flush=True)

    free = client.chat(ASK, max_tokens=max(1024, 4 * budgets[-1]), thinking=True)
    problem, used = count_problem(free), number(counts(free)[1])
    if problem:
        fail(f"free: {problem}")
    elif used is None or number(counts(free)[0]) is None:
        print(f"UNCHECKED free: the reply reports no {missing(free)}, so no budget can be shown to bind")
        print("thinkcheck: UNCHECKED", flush=True)
        return client.UNCHECKED
    elif used <= budgets[-1] + 1:
        print(f"UNCHECKED free: without a budget the model thought for {used} tokens, not more than the largest budget "
              f"{budgets[-1]}; no budget can be shown to bind")
        print("thinkcheck: UNCHECKED", flush=True)
        return client.UNCHECKED
    else:
        print(f"  free: {used} reasoning tokens without a budget")

    for budget in budgets:
        settings = dict(max_tokens=1024, thinking=True, thinking_token_budget=budget)
        whole = client.chat(ASK, **settings)
        completion, reasoning = counts(whole)
        n = number(reasoning)
        problem = count_problem(whole)
        if problem:
            fail(f"budget {budget}: {problem}")
        elif n is None or number(completion) is None:
            uncheck(f"budget {budget}: the reply reports no {missing(whole)}, so the budget cannot be judged")
        elif n > budget + 1:
            fail(f"budget {budget}: {n} reasoning tokens, more than the budget allows")
        elif not whole.content.strip():
            fail(f"budget {budget}: no answer after the thinking (finish {whole.finish_reason}, {n} reasoning tokens)")
        elif whole.finish_reason != "stop":
            fail(f"budget {budget}: finish {whole.finish_reason!r}, not 'stop'")
        else:
            print(f"  budget {budget}: {n} reasoning tokens, then an answer of {number(completion) - n} tokens")
        streamed = client.chat(ASK, stream=True, **settings)
        s_completion, s_reasoning = counts(streamed)
        problem = count_problem(streamed)
        differ = []
        if whole.token_sha and streamed.token_sha and whole.token_sha != streamed.token_sha:
            differ.append("tokens")
        if streamed.content != whole.content:
            differ.append("text")
        if streamed.reasoning != whole.reasoning:
            differ.append("reasoning")
        if streamed.finish_reason != whole.finish_reason:
            differ.append(f"finish {streamed.finish_reason!r} against {whole.finish_reason!r}")
        if s_reasoning is not None and reasoning is not None and s_reasoning != reasoning:
            differ.append(f"{s_reasoning} against {reasoning} reasoning tokens")
        if s_completion is not None and completion is not None and s_completion != completion:
            differ.append(f"{s_completion} against {completion} completion tokens")
        if problem:
            fail(f"budget {budget}: the streamed reply {problem}")
        elif differ:
            fail(f"budget {budget}: the streamed reply differs from the whole one ({'; '.join(differ)})")
        elif not (whole.token_sha and streamed.token_sha):
            uncheck(f"budget {budget}: missing whole or streamed token hash")
        elif s_reasoning is None or s_completion is None:
            uncheck(f"budget {budget}: the replies agree, but the streamed reply reports no {missing(streamed)}, "
                    "so the counts are not compared")

    off = client.chat(ASK, max_tokens=64, thinking=False, thinking_token_budget=budgets[0])
    problem = count_problem(off)
    if problem:
        fail(f"off: {problem}")
    elif number(counts(off)[1]) is None or number(counts(off)[0]) is None:
        uncheck(f"off: the reply reports no {missing(off)}, so the budget's effect on a thinking-off reply is not verified")
    elif number(counts(off)[1]) or off.reasoning.strip():
        fail(f"off: thinking is off, but the reply has {number(counts(off)[1])} reasoning tokens")
    elif not off.content.strip():
        fail("off: thinking is off, and the reply is empty")

    if failed:
        print(f"thinkcheck: FAIL ({len(failed)})", flush=True)
        return client.FAIL
    if unchecked:
        print(f"thinkcheck: UNCHECKED ({len(unchecked)})", flush=True)
        return client.UNCHECKED
    print(f"thinkcheck: PASS: budgets {', '.join(map(str, budgets))} bind (free thinking used {used} tokens); "
          "whole and streamed replies match", flush=True)
    return client.PASS


if __name__ == "__main__":
    client.run(main)
