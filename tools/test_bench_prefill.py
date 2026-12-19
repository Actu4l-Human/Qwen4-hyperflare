"""Offline edge cases for the prefill benchmark, with no configured endpoint contacted."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import random
import threading
import unittest
from unittest.mock import patch

import bench_prefill as bench
import client


def choice(index, code, **message_fields):
    return {"index": index, "finish_reason": "stop", "message": {
        "role": "assistant", "content": f"The requested code is {code}. Reference check complete.", **message_fields,
    }}


class ChoiceTests(unittest.TestCase):
    def test_gateway_measurements_never_stage_at_the_client_or_change_the_paired_inputs(self):
        entries = [('a', '201456789', '213456789'), ('b', '209876543', '221354876')]
        control, automatic = bench.cases_for("gateway", random.Random(71), entries, prefix_size="2k")
        reference = bench.cases_for("staged", random.Random(71), entries, prefix_size="2k")[0]
        self.assertEqual(control.jobs, reference.jobs)
        self.assertEqual(automatic.jobs, reference.jobs)
        self.assertFalse(any(c.staged or c.stagger_s for c in (control, automatic)))
        different = bench.cases_for("gateway", random.Random(71), entries, prefix_size="2k", unrelated=True)
        self.assertEqual(different[0].jobs, different[1].jobs)
        self.assertNotEqual(different[0].jobs[0].messages[0], different[0].jobs[1].messages[0])
        self.assertEqual([(j.seed, j.messages[-1]) for j in control.jobs],
                         [(j.seed, j.messages[-1]) for j in different[0].jobs])

    def test_separate_requests_match_native_choice_seeds_and_share_one_prompt(self):
        entries = [('case', '201456789', '213456789')] * 4
        shared, separate = bench.cases_for("choices", random.Random(71), entries)
        self.assertEqual([j.seed for j in separate.jobs], [shared.jobs[0].seed + i for i in range(4)])
        self.assertTrue(all(j.messages == shared.jobs[0].messages for j in separate.jobs))

    def test_duplicate_choice_index_cannot_replace_missing_choice(self):
        with self.assertRaises(client.ApiError):
            bench.parse_choices({"choices": [choice(0, "201456789"), choice(0, "201456789")]}, 2)

    def test_unexpected_auxiliary_output_does_not_pass(self):
        choices = bench.parse_choices({"choices": [choice(0, "201456789", reasoning_content="hidden")]}, 1)
        self.assertFalse(bench.grade(choices[0], "201456789", set())["correct"])

    def test_unordered_choices_are_graded_independently_without_retaining_text(self):
        raw = {"choices": [choice(1, "209876543"), choice(0, "201456789")]}
        answers = bench.parse_choices(raw, 2)
        self.assertEqual([bench.grade(value, "201456789", set()) for value in answers], [
            {"index": 0, "finish_reason": "stop", "correct": True, "cross_talk": False},
            {"index": 1, "finish_reason": "stop", "correct": False, "cross_talk": False},
        ])

    def test_reply_with_own_and_another_lanes_code_still_flags_cross_talk(self):
        raw = {"choices": [choice(0, "201456789", content=(
            "The requested code is 201456789. Reference check complete. Other lane: 209876543."
        ))]}
        result = bench.grade(bench.parse_choices(raw, 1)[0], "201456789", {"201456789", "209876543"})
        self.assertFalse(result["correct"])
        self.assertTrue(result["cross_talk"])


class UsageTests(unittest.TestCase):
    def test_missing_cache_count_is_not_a_reported_zero(self):
        usage = {"prompt_tokens": 8100, "completion_tokens": 42, "total_tokens": 8142}
        self.assertIsNone(bench.exact_usage(usage)["cached_tokens"])
        usage["prompt_tokens_details"] = {"cached_tokens": 0}
        self.assertEqual(bench.exact_usage(usage)["cached_tokens"], 0)

    def test_invalid_usage_is_not_reported_as_exact(self):
        for changes in ({"prompt_tokens": True}, {"total_tokens": 8143}, {"completion_tokens": None},
                        {"prompt_tokens_details": {"cached_tokens": 8101}}):
            with self.subTest(changes=changes), self.assertRaises(client.ApiError):
                bench.exact_usage({"prompt_tokens": 8100, "completion_tokens": 42, "total_tokens": 8142, **changes})


class ProbeTests(unittest.TestCase):
    def test_dont_certify_a_bypassed_or_timed_out_gateway_as_staging(self):
        for counts in (dict(leaders=0, followers=0, wait_timeouts=0),
                       dict(leaders=4, followers=0, wait_timeouts=0),
                       dict(leaders=1, followers=2, wait_timeouts=0),
                       dict(leaders=1, followers=3, wait_timeouts=1)):
            with self.subTest(counts=counts), self.assertRaises(client.ApiError):
                bench.check_staging(counts, 4, isolated=False)
        with self.assertRaises(client.ApiError):
            bench.check_staging(dict(leaders=1, followers=3, wait_timeouts=0), 4, isolated=True)

    def test_model_advertising_too_few_lanes_cannot_pass_preflight(self):
        replies = {"/health": {"status": "ok"}, "/v1/models": {
            "data": [{"id": "qwen-demo", "flare": {"max_concurrency": 2}}],
        }, "/metrics?format=json": {"active": 0, "pending": 0}}
        with patch.dict("os.environ", {"MODEL": "qwen-demo"}), patch.object(
            client, "get_json", side_effect=lambda path, *_: replies[path]
        ), self.assertRaisesRegex(client.ApiError, "2 lanes"):
            bench.preflight(4)

    def test_explicit_oversubscription_preserves_the_real_lane_count(self):
        replies = {"/health": {"status": "ok"}, "/v1/models": {
            "data": [{"id": "qwen-demo", "flare": {"max_concurrency": 8}}],
        }, "/metrics?format=json": {"active": 0, "pending": 0}}
        with patch.dict("os.environ", {"MODEL": "qwen-demo"}), patch.object(
            client, "get_json", side_effect=lambda path, *_: replies[path]
        ), patch.object(client, "response_bytes", return_value=b'flare_graph_launches_total{kind="prefill"} 2'):
            self.assertEqual(bench.preflight(12, allow_queue=True), ("qwen-demo", 8))

    def test_calibration_refuses_prompt_reuse(self):
        result = client.Reply()
        result.usage = {"prompt_tokens": 120, "prompt_tokens_details": {"cached_tokens": 64}}
        with patch.object(client, "chat", return_value=result), self.assertRaisesRegex(client.ApiError, "cold"):
            bench.calibrate()

    def test_busy_native_runtime_cannot_start_a_burst(self):
        snapshot = {"active": 0, "pending": 1, "sleep": {"is_sleeping": False}, "prefill_tokens": 8000}
        with patch.object(client, "get_json", return_value=snapshot), self.assertRaisesRegex(client.ApiError, "dedicated idle"):
            bench.require_idle()

    def test_template_expanded_short_prompt_must_not_exceed_budget(self):
        message = {"role": "user", "content": "What is the code?"}
        arm = bench.Case("short_simultaneous", (bench.Job([message], "201456789", 1),))
        with patch.object(client, "post_json", return_value={"count": 129}), self.assertRaises(client.ApiError):
            bench.size_jobs("short", [arm], "qwen-demo")


class StreamTests(unittest.TestCase):
    def test_staged_branch_releases_at_visible_content_not_headers_or_finish(self):
        entries = [('a', '201456789', '213456789'), ('b', '209876543', '221354876')]
        simultaneous, staged = bench.cases_for("staged", random.Random(71), entries, prefix_size="8k")
        self.assertEqual(staged.jobs, simultaneous.jobs)
        first, second = staged.jobs
        sizes = {id(job.messages): {'tokenize_prompt_tokens': 8145} for job in staged.jobs}
        follower = threading.Event()
        trace = []

        def frame(fields, finish=None):
            return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish}]}

        def stream(job):
            yield from (f'data: {json.dumps(frame({"role": "assistant"}))}'.encode(), b'')
            if job is first:
                trace.append("lead content")
            else:
                trace.append("follower opened")
                follower.set()
            reply = frame({"content": bench.ANSWER.format(job.marker)})
            yield from (f'data: {json.dumps(reply)}'.encode(), b'')
            if job is first:
                self.assertTrue(follower.wait(timeout=3), "follower was deferred until the end")
                trace.append("lead finish")
            usage = {"prompt_tokens": 8145, "completion_tokens": 19, "total_tokens": 8164}
            for event in (frame({}, "stop"), {"choices": [], "usage": usage}):
                yield from (f'data: {json.dumps(event)}'.encode(), b'')
            yield from (b'data: [DONE]', b'')

        def open_chat(path, body, timeout, **kw):
            return nullcontext(stream(first if body["seed"] == first.seed else second))

        with patch.object(client, "_open", side_effect=open_chat), ThreadPoolExecutor(2) as pool:
            burst = bench.measure(pool, staged, sizes, 1, "test", "qwen-demo")
        self.assertEqual(trace, ["lead content", "follower opened", "lead finish"])
        a, b = burst["requests"]
        self.assertTrue(all(item["choices"][0]["correct"] for item in (a, b)))
        self.assertGreaterEqual(b["dispatch_offset_s"], a["ready_to_first_s"])
        self.assertAlmostEqual(b["ready_to_first_s"], b["dispatch_offset_s"] + b["ttft_s"])

    def test_isolation_control_rejects_a_shared_cache_hit(self):
        entries = [('a', '201456789', '213456789'), ('b', '209876543', '221354876')]
        _, separate = bench.cases_for("choices", random.Random(81), entries)
        observed = []
        sizes = {id(j.messages): {'tokenize_prompt_tokens': 8145} for j in separate.jobs}

        def post(path, body, timeout):
            observed.append(body["cache_salt"])
            return {"choices": [choice(0, '201456789')],
                    "usage": {"prompt_tokens": 8145, "completion_tokens": 12, "total_tokens": 8157,
                              "prompt_tokens_details": {"cached_tokens": 8080}}}

        with patch.object(client, "post_json", side_effect=post), ThreadPoolExecutor(2) as pool:
            with self.assertRaisesRegex(client.ApiError, "zero reused tokens"):
                bench.measure(pool, separate, sizes, 1, "namespace", "local", separate_salts=True)
        self.assertEqual(len(set(observed)), 2)

    def test_staged_lead_transport_error_does_not_submit_or_strand_followers(self):
        entries = [('a', '201456789', '213456789'), ('b', '209876543', '221354876')]
        _, staged = bench.cases_for("staged", random.Random(83), entries)
        requests = []

        def fail(path, body, timeout, **kw):
            requests.append(body["seed"])
            raise client.ApiError("lead unavailable")

        with patch.object(client, "_open", side_effect=fail), ThreadPoolExecutor(2) as pool:
            with self.assertRaisesRegex(client.ApiError, "lead unavailable"):
                bench.measure(pool, staged, {}, 1, "test", "qwen-demo")
        self.assertEqual(requests, [staged.jobs[0].seed])

    def test_progress_usage_is_not_a_final_count(self):
        events = [
            {"choices": [{"index": 0, "delta": {"content": "answer"}, "finish_reason": None}],
             "usage": {"prompt_tokens": 61, "completion_tokens": 1, "total_tokens": 62}},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": None},
        ]
        wire = [line for event in events for line in (f"data: {json.dumps(event)}".encode(), b"")]
        with patch.object(client, "_open", return_value=nullcontext([*wire, b"data: [DONE]", b""])), \
                self.assertRaisesRegex(client.ApiError, "terminal usage"):
            bench.stream_answer({})

    def test_role_and_reasoning_do_not_set_first_visible_content_time(self):
        def delta(fields, finish=None):
            return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish}], "usage": None}

        usage = {"prompt_tokens": 61, "completion_tokens": 13, "total_tokens": 74}

        def wire():
            for event in (delta({"role": "assistant"}), delta({"reasoning_content": "not visible"}),
                          delta({"content": "The requested code"}), delta({}, "stop"),
                          {"choices": [], "usage": usage}):
                if "content" in (event["choices"][0]["delta"] if event["choices"] else {}):
                    self.assertEqual(release, [])
                yield f"data: {json.dumps(event)}".encode()
                yield b""
            yield b"data: [DONE]"
            yield b""

        with patch.object(client, "_open", return_value=nullcontext(wire())), patch.object(
            bench.time, "perf_counter", side_effect=[12.0]
        ):
            release = []
            answer, returned_usage, first = bench.stream_answer({}, on_first=lambda: release.append(True))
        self.assertEqual(release, [True])
        self.assertEqual((answer.text, answer.finish, returned_usage, first), ("The requested code", "stop", usage, 12.0))
        self.assertTrue(answer.auxiliary)


if __name__ == "__main__":
    unittest.main()
