import base64
from importlib.util import find_spec
import struct
import unittest

import bench_temporal
import temporal_input as temporal
import client
from media_cases import cases


class TemporalInputTest(unittest.TestCase):
    @staticmethod
    def frames(*times):
        return [{'ms': ms, 'mime': 'image/jpeg',
                 'data': base64.b64encode(b'\xff\xd8\xff' + bytes([i])).decode()}
                for i, ms in enumerate(times)]

    def test_packed_timestamps_and_order(self):
        parts = temporal.paired_parts(self.frames(0, 125, 250, 375))
        self.assertEqual(len(parts), 2)
        for i, part in enumerate(parts):
            prefix, data = part['image_url']['url'].split(',')
            self.assertEqual(prefix, 'data:image/x-qwen-pair;base64')
            self.assertEqual(base64.b64decode(data, validate=True),
                             struct.pack('>III', 250*i, 250*i+125, 4) +
                             b'\xff\xd8\xff' + bytes([2*i]) + b'\xff\xd8\xff' + bytes([2*i+1]))

    def test_rejects_missing_unordered_and_excess_frames(self):
        for times in [(), (0,), (0, 1, 2), (10, 10), (20, 10), (-1, 2), (0, True),
                      (0, 120001), range(18)]:
            with self.subTest(times=times), self.assertRaises(client.ApiError):
                temporal.paired_parts(self.frames(*times))

    def test_bad_frame_is_not_forwarded(self):
        frames = self.frames(0, 1)
        frames[-1]['data'] = 'file:///tmp/nothing'
        with self.assertRaises(client.ApiError):
            temporal.paired_parts(frames)

    @unittest.skipUnless(find_spec('av') and find_spec('PIL'), 'requires media dependencies')
    def test_generated_clip_uses_same_samples_in_both_modes(self):
        case = next(cases(6131, ('video',)))
        still, control = temporal.prepare_video(case.data, 'stills', 4, 'uniform')
        paired, native = temporal.prepare_video(case.data, 'temporal', 4, 'uniform')
        self.assertEqual(control, native)
        self.assertEqual(native['sample_ms'], [0, 1000, 1875, 2875])
        frames = [base64.b64decode(p['image_url']['url'].split(',')[1]) for p in still if p['type'] == 'image_url']
        payloads = [base64.b64decode(p['image_url']['url'].split(',')[1]) for p in paired if p['type'] == 'image_url']
        self.assertEqual([p[12:] for p in payloads], [frames[0]+frames[1], frames[2]+frames[3]])
        self.assertNotEqual(frames[0], frames[3])

    @unittest.skipUnless(find_spec('av') and find_spec('PIL'), 'requires media dependencies')
    def test_timing_and_order_are_graded_separately(self):
        examples = {case.name: case for case in bench_temporal.panel(902)}
        timed, order = examples['video-time'], examples['video-holds']
        self.assertEqual(timed.data, order.data)
        self.assertTrue(timed.correct('1.5'))
        self.assertFalse(timed.correct('0.5, 1.5, 2.5'))
        self.assertFalse(order.correct(', '.join(reversed(order.expected))))
