"""不访问真实摄像头或窗口，保留 OpenCV 画面合成和完整的关卡流程。"""
from itertools import count
import unittest
from unittest.mock import Mock, patch

import numpy as np

from arena import live
from arena.model import Prediction
from arena.protocol import DEADLINE_MS, ROUNDS, is_hit, score


def prediction(label="rock"):
    probs = tuple(0.8 if name == label else 0.1 for name in live.LABELS)
    return Prediction(label, probs, np.zeros((4, 32, 32), np.float32), 2.5)


class LiveTests(unittest.TestCase):
    def test_prompt_is_ground_truth_and_stability_uses_all_frames(self):
        rock, paper = prediction(), prediction("paper")
        row = live._record("normal", "rock", [rock, paper, rock], 42)
        self.assertFalse(row["stable"])
        self.assertFalse(is_hit(row))
        self.assertEqual(row["latency_ms"], rock.elapsed_ms)
        self.assertFalse(is_hit(live._record("normal", "paper", [rock] * 3, 42)))
        self.assertTrue(is_hit(live._record("normal", "rock", [rock] * 3, 42)))

    def test_speed_includes_capture(self):
        sample = [prediction()]
        self.assertTrue(is_hit(live._record("speed", "rock", sample, DEADLINE_MS)))
        late = live._record("speed", "rock", sample, DEADLINE_MS + 0.1)
        self.assertFalse(is_hit(late))
        self.assertEqual(live._verdict(late)[0], "TOO SLOW")

    def _session(self, keys, *, duel=False, camera_ok=True, visible=True):
        camera = Mock()
        camera.read.return_value = (camera_ok, np.zeros((64, 96, 3), np.uint8))
        predictor = Mock()
        predictor.predict.return_value = prediction()
        with patch.multiple(
            live.cv2,
            VideoCapture=Mock(return_value=camera),
            namedWindow=Mock(), resizeWindow=Mock(), destroyWindow=Mock(),
            imshow=lambda name, image: None, waitKey=Mock(side_effect=keys),
            getWindowProperty=Mock(return_value=visible),
        ), patch.object(live, "perf_counter", side_effect=count(0, 2.5)), patch("builtins.print"):
            try:
                return live.run_live(predictor, duel=duel)
            finally:
                camera.release.assert_called_once()

    def test_session_emits_only_round_records(self):
        rows = self._session([ord(" ")] + [-1] * (4 * ROUNDS))
        self.assertEqual([r["stage"] for r in rows], ["normal"] * ROUNDS + ["speed"] * ROUNDS)
        # 常规与极速各 20 轮且类别平衡，协议还会拒绝图片或特征等额外字段。
        result = score("live", rows)
        self.assertTrue(all(not is_hit(row) for row in rows[ROUNDS:]))  # 模拟时钟每次推进 2.5 秒
        self.assertEqual(result["p95_ms"], 2.5)  # 速度分看推理耗时

    def test_cancel_and_free_play_never_upload_partial_results(self):
        self.assertEqual(self._session([ord(" "), -1, -1, ord("q")]), [])
        self.assertEqual(self._session([ord(" "), 27], duel=True), [])
        self.assertEqual(self._session([-1], visible=False), [])

    def test_camera_failure(self):
        with self.assertRaisesRegex(RuntimeError, "摄像头"):
            self._session([], camera_ok=False)


if __name__ == "__main__":
    unittest.main()
