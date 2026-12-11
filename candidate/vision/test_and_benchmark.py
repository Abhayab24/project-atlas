import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from grounder import VisionGrounder
from runner import VisionPipeline
from samples.generate_sample import make_demo_video
from segmenter_tracker import SegmenterTracker


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.tracker = SegmenterTracker(min_area=30)

    def test_mask_geometry(self):
        mask = np.zeros((200, 300), np.uint8)
        cv2.rectangle(mask, (40, 60), (99, 119), 255, -1)

        result = self.tracker._geometry(mask, mask.shape)

        self.assertEqual(result["area_px"], 3600)
        self.assertEqual(result["centroid_px"], [69.5, 89.5])
        self.assertEqual(result["bbox"], [40, 60, 60, 60])
        self.assertAlmostEqual(result["area_pct"], 6.0, places=3)

    def test_rotated_mask_orientation(self):
        mask = np.zeros((240, 320), np.uint8)
        rect = ((160, 120), (100, 30), 30)
        points = cv2.boxPoints(rect).astype(np.int32)
        cv2.fillConvexPoly(mask, points, 255)

        result = self.tracker._geometry(mask, mask.shape)
        angle = result["orientation_deg"]

        # Principal-axis direction is equivalent modulo 180 degrees.
        difference = abs(((angle - 30 + 90) % 180) - 90)
        self.assertLess(difference, 3.0, f"Measured angle: {angle}")
        self.assertIsNotNone(result["obb"])

    def test_absence_reports_lost(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        result, mask = self.tracker.process_frame(
            frame, 0.0, "red object"
        )

        self.assertEqual(result["status"], "LOST")
        self.assertEqual(result["area_px"], 0)
        self.assertEqual(cv2.countNonZero(mask), 0)

    def test_tracking_benchmark(self):
        tracker = SegmenterTracker(min_area=30)
        frames = []

        for i in range(90):
            frame = np.zeros((480, 640, 3), np.uint8)
            x = 100 + i
            cv2.rectangle(frame, (x, 180), (x + 70, 250), (0, 0, 255), -1)
            cv2.circle(frame, (x + 20, 200), 5, (255, 255, 255), -1)
            frames.append(frame)

        self.assertTrue(
            tracker.initialize(frames[0], [100, 180, 71, 71], 0.0),
            "Could not initialize synthetic target",
        )

        latencies = []
        statuses = []

        for i, frame in enumerate(frames[1:], start=1):
            start = time.perf_counter()
            result, _ = tracker.process_frame(
                frame, i / 30.0, "red object"
            )
            latencies.append((time.perf_counter() - start) * 1000.0)
            statuses.append(result["status"])

        avg_latency = float(np.mean(latencies))
        p95_latency = float(np.percentile(latencies, 95))
        fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0

        print("\nCPU TRACKING BENCHMARK")
        print(f"Frames tested : {len(latencies)}")
        print(f"Average       : {avg_latency:.2f} ms")
        print(f"P95           : {p95_latency:.2f} ms")
        print(f"Average FPS   : {fps:.2f}")

        self.assertIn("TRACKING", statuses)
        self.assertGreaterEqual(fps, 15.0)

    def test_geometry_area_is_from_mask(self):
        mask = np.zeros((100, 100), np.uint8)
        cv2.circle(mask, (50, 50), 10, 255, -1)

        result = self.tracker._geometry(mask, mask.shape)

        self.assertEqual(result["area_px"], cv2.countNonZero(mask))
        self.assertEqual(result["centroid_px"], [50.0, 50.0])

    def test_lost_reacquiring_tracking(self):
        tracker = SegmenterTracker(min_area=30)

        frame = np.zeros((240, 320, 3), np.uint8)
        cv2.rectangle(frame, (100, 80), (180, 160), (0, 0, 255), -1)
        cv2.circle(frame, (120, 100), 7, (255, 255, 255), -1)
        cv2.circle(frame, (160, 140), 7, (255, 255, 255), -1)

        self.assertTrue(tracker.initialize(frame, [100, 80, 81, 81], 0.0))
        self.assertEqual(tracker.status, "TRACKING")

        lost_result, _ = tracker._lost_result(frame, 0.1, "red object")
        self.assertEqual(lost_result["status"], "LOST")

        self.assertTrue(tracker.initialize(frame, [100, 80, 81, 81], 0.2))
        self.assertEqual(tracker.status, "REACQUIRING")

        recovery_result, _ = tracker.process_frame(frame, 0.2, "red object")
        self.assertEqual(recovery_result["status"], "REACQUIRING")

        tracking_result, _ = tracker.process_frame(frame, 0.3, "red object")
        self.assertEqual(tracking_result["status"], "TRACKING")

    def test_textureless_object_tracking(self):
        tracker = SegmenterTracker(min_area=30)
        frames = []
        for i in range(25):
            frame = np.full((240, 320, 3), 200, dtype=np.uint8)
            cx = 90 + i * 3
            cv2.circle(frame, (cx, 120), 26, (20, 30, 220), -1)
            frames.append(frame)

        self.assertTrue(tracker.initialize(frames[0], [60, 90, 60, 60], 0.0))
        for i, frame in enumerate(frames[1:], start=1):
            result, _ = tracker.process_frame(frame, i / 30.0, "smooth red ball")
            self.assertEqual(result["status"], "TRACKING")
            self.assertGreater(result["area_px"], 1200)

    def test_nonblocking_async_grounder(self):
        pipeline = VisionPipeline(mock_response='{"found": true, "bbox": [60, 60, 60, 60], "confidence": 0.9}')

        def slow_mock(_desc, _frame):
            time.sleep(0.25)
            return {"found": True, "bbox": [60, 60, 60, 60], "confidence": 0.9}

        pipeline.grounder._request_grounding = slow_mock
        frame = np.zeros((200, 200, 3), np.uint8)
        cv2.rectangle(frame, (60, 60), (120, 120), (0, 0, 255), -1)

        t0 = time.perf_counter()
        res0, _ = pipeline.process_frame(frame, 0.0, "red square")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(dt_ms, 50.0, "process_frame blocked on slow VLM grounding")
        self.assertEqual(res0["status"], "LOST")

        time.sleep(0.32)
        res1, _ = pipeline.process_frame(frame, 0.32, "red square")
        self.assertEqual(res1["status"], "TRACKING")
        self.assertGreater(res1["area_px"], 1000)

    def test_end_to_end_sample_video_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            video_path = make_demo_video(Path(tmp) / "sample.mp4", num_frames=120)
            cap = cv2.VideoCapture(str(video_path))
            pipeline = VisionPipeline()
            statuses = []
            lost_areas = []
            latencies = []

            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t0 = time.perf_counter()
                res, _ = pipeline.process_frame(frame, idx / 30.0, "the red rectangular object")
                latencies.append((time.perf_counter() - t0) * 1000.0)
                if idx == 0:
                    time.sleep(0.05)
                statuses.append(res["status"])
                if res["status"] == "LOST":
                    lost_areas.append(res["area_px"])
                idx += 1
            cap.release()

            # Wait briefly if async mock thread ran on frame 0 so frame 1 picks up.
            self.assertIn("TRACKING", statuses[:50])
            self.assertTrue(all(s == "LOST" for s in statuses[50:80]))
            self.assertTrue(all(a == 0 for a in lost_areas))
            self.assertIn("REACQUIRING", statuses[80:])
            self.assertIn("TRACKING", statuses[81:])

            avg_ms = float(np.mean(latencies))
            fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
            self.assertGreaterEqual(fps, 15.0)

    def test_offline_hair_and_face_grounding(self):
        grounder = VisionGrounder(mode="mock")
        frame = np.full((320, 320, 3), 220, dtype=np.uint8)
        # Warm skin-tone oval face (BGR) + black hair crown above forehead.
        cv2.ellipse(frame, (160, 175), (42, 55), 0, 0, 360, (125, 160, 210), -1)
        cv2.ellipse(frame, (160, 115), (48, 32), 0, 180, 360, (20, 20, 22), -1)
        cv2.rectangle(frame, (112, 115), (126, 170), (20, 20, 22), -1)
        cv2.rectangle(frame, (194, 115), (208, 170), (20, 20, 22), -1)

        face_res = grounder._request_grounding("the person's face", frame)
        self.assertTrue(face_res["found"])
        fx, fy, fw, fh = face_res["bbox"]
        self.assertGreater(fw * fh, 2000)

        black_hair = grounder._request_grounding("black hair", frame)
        self.assertTrue(black_hair["found"])
        hx, hy, hw, hh = black_hair["bbox"]
        self.assertLess(hy, fy + fh // 2)
        self.assertGreater(hw * hh, 500)

        blonde_hair = grounder._request_grounding("blonde hair", frame)
        self.assertFalse(blonde_hair["found"])

    def test_offline_spatial_and_extended_colors(self):
        grounder = VisionGrounder(mode="mock")
        frame = np.full((240, 360, 3), 210, dtype=np.uint8)
        cv2.rectangle(frame, (30, 80), (95, 150), (220, 60, 30), -1)
        cv2.rectangle(frame, (250, 80), (315, 150), (220, 60, 30), -1)

        left_blue = grounder._request_grounding("blue object on the left", frame)
        right_blue = grounder._request_grounding("blue object on the right", frame)
        self.assertTrue(left_blue["found"])
        self.assertTrue(right_blue["found"])
        self.assertLess(left_blue["bbox"][0], 150)
        self.assertGreater(right_blue["bbox"][0], 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
