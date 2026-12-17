"""Offline edge cases for the prefill benchmark, with no configured endpoint contacted."""
from contextlib import nullcontext
import json
import random
import unittest
from unittest.mock import patch

import bench_prefill as bench
import client


def choice(index, code, **message_fields):
    return {"index": index, "finish_reason": "stop", "message": {
        "role": "assistant", "content": f"The requested code is {code}. Reference check complete.", **message_fields,
    }}


class ChoiceTests(unittest.TestCase):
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
                yield f"data: {json.dumps(event)}".encode()
                yield b""
            yield b"data: [DONE]"
            yield b""

        with patch.object(client, "_open", return_value=nullcontext(wire())), patch.object(
            bench.time, "perf_counter", side_effect=[12.0]
        ):
            answer, returned_usage, first = bench.stream_answer({})
        self.assertEqual((answer.text, answer.finish, returned_usage, first), ("The requested code", "stop", usage, 12.0))
        self.assertTrue(answer.auxiliary)


if __name__ == "__main__":
    unittest.main()
