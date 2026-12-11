import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from grounder import VisionGrounder
from segmenter_tracker import SegmenterTracker


def _bbox_iou(box_a, box_b):
    if not box_a or not box_b:
        return 0.0
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class VisionPipeline:
    """Core non-blocking prompt-driven segmentation and tracking pipeline."""

    def __init__(
        self,
        mock_bbox=None,
        mock_response=None,
        keyframe_interval_s=5.0,
        min_area=80,
    ):
        self.grounder = VisionGrounder(mock_response=mock_response)
        self.tracker = SegmenterTracker(min_area=min_area)
        self.mock_bbox = mock_bbox
        self.keyframe_interval_s = keyframe_interval_s
        self.last_grounding_request = None
        self.last_grounding_stream_ts = None
        self.consumed_result_id = 0
        self.vlm_miss_streak = 0
        self.fps = 0.0
        self.frame_count = 0
        self.started_at = time.perf_counter()

    def _current_tracker_result(self, frame, description, status="TRACKING"):
        geom = self.tracker._geometry(self.tracker.prev_mask, frame.shape[:2])
        geom["orientation_deg"] = self.tracker._stabilize_angle(
            geom["orientation_deg"]
        )
        geom.update({
            "status": status,
            "displacement_px": 0.0,
            "velocity_px_s": 0.0,
            "description": description,
        })
        return geom, self.tracker.prev_mask

    def process_frame(self, frame, timestamp, description):
        """Common processing API for video, camera, stream, and frame-directory input."""
        now = time.perf_counter()
        frame_idx = self.frame_count
        self.frame_count += 1

        elapsed = now - self.started_at
        self.fps = self.frame_count / elapsed if elapsed > 0 else 0.0

        if self.mock_bbox is not None and not self.tracker.ever_initialized:
            if self.tracker.initialize(frame, self.mock_bbox, timestamp):
                result, mask = self._current_tracker_result(
                    frame, description, status="TRACKING"
                )
            else:
                result, mask = self.tracker.process_frame(
                    frame, timestamp, description
                )
        else:
            result, mask = self.tracker.process_frame(
                frame, timestamp, description
            )

        snapshot = self.grounder.snapshot()
        age_ms = snapshot["age_ms"]
        result_id = snapshot["result_id"]

        # Apply each new async VLM grounding result at most once.
        if result_id > self.consumed_result_id and snapshot["result"] is not None:
            self.consumed_result_id = result_id
            grounded = snapshot["result"]

            if self.tracker.status == "LOST":
                if grounded.get("found") and grounded.get("bbox"):
                    was_initialized = self.tracker.ever_initialized
                    if self.tracker.initialize(frame, grounded["bbox"], timestamp):
                        if was_initialized:
                            result, mask = self.tracker.process_frame(
                                frame, timestamp, description
                            )
                        else:
                            result, mask = self._current_tracker_result(
                                frame, description, status="TRACKING"
                            )
                        self.vlm_miss_streak = 0
            elif self.tracker.status == "TRACKING":
                if grounded.get("found") and grounded.get("bbox"):
                    self.vlm_miss_streak = 0
                    iou = _bbox_iou(result.get("bbox"), grounded["bbox"])
                    if iou < 0.15:
                        if self.tracker.initialize(frame, grounded["bbox"], timestamp):
                            result, mask = self.tracker.process_frame(
                                frame, timestamp, description
                            )
                else:
                    self.vlm_miss_streak += 1
                    if self.vlm_miss_streak >= 2:
                        result, mask = self.tracker._lost_result(
                            frame, timestamp, description
                        )

        # Trigger async VLM grounding on LOST or periodic live keyframes. Never block.
        now_wall = time.time()
        wall_elapsed = (
            now_wall - self.last_grounding_request
            if self.last_grounding_request is not None
            else float("inf")
        )
        stream_elapsed = (
            timestamp - self.last_grounding_stream_ts
            if self.last_grounding_stream_ts is not None
            else float("inf")
        )
        effective_elapsed = max(wall_elapsed, stream_elapsed)

        should_request = False
        if self.mock_bbox is None and not snapshot["pending"]:
            if self.tracker.status == "LOST":
                if self.last_grounding_request is None or (
                    effective_elapsed >= 1.5 and wall_elapsed >= 0.25
                ):
                    should_request = True
            elif (
                self.tracker.status == "TRACKING"
                and self.grounder.mode != "mock"
                and self.keyframe_interval_s > 0
                and effective_elapsed >= self.keyframe_interval_s
                and wall_elapsed >= 1.0
            ):
                should_request = True

        if should_request and self.grounder.submit(description, frame):
            self.last_grounding_request = now_wall
            self.last_grounding_stream_ts = timestamp

        result.update({
            "frame_idx": frame_idx,
            "timestamp_ms": round(timestamp * 1000.0, 2),
            "fps_instant": round(self.fps, 2),
            "vlm_sync_age_ms": age_ms,
            "vlm_error": snapshot["error"],
            "frame_processing_ms": round((time.perf_counter() - now) * 1000.0, 3),
        })

        return result, mask

    def annotate(self, frame, result, mask, show_controls=False):
        output = frame.copy()

        if mask is not None and cv2.countNonZero(mask) > 0:
            overlay = output.copy()
            overlay[mask > 0] = (0, 200, 0)
            output = cv2.addWeighted(output, 0.7, overlay, 0.3, 0)

            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(output, contours, -1, (0, 255, 255), 2)

            obb = result.get("obb")
            if obb and len(obb) == 4:
                pts = np.array(obb, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(output, [pts], True, (255, 0, 255), 2)

            center = result.get("centroid_px")
            angle = result.get("orientation_deg")

            if center is not None:
                cx, cy = map(int, center)
                cv2.drawMarker(
                    output, (cx, cy), (0, 0, 255),
                    cv2.MARKER_CROSS, 18, 2,
                )

                if angle is not None:
                    length = 60
                    radians = np.radians(angle)
                    dx = int(length * np.cos(radians))
                    dy = int(length * np.sin(radians))
                    cv2.arrowedLine(
                        output, (cx, cy), (cx + dx, cy + dy),
                        (255, 0, 0), 2, tipLength=0.2,
                    )

        bbox = result.get("bbox")
        if bbox:
            x, y, bw, bh = bbox
            cv2.rectangle(output, (x, y), (x + bw, y + bh), (255, 255, 0), 2)

        status = result.get("status", "LOST")
        fps = result.get("fps_instant", 0.0)
        age_ms = result.get("vlm_sync_age_ms")
        age_text = f" | VLM: {int(age_ms)}ms" if age_ms is not None else ""
        badge_colors = {
            "TRACKING": (0, 180, 0),
            "REACQUIRING": (0, 165, 255),
            "LOST": (0, 0, 200),
        }
        badge_color = badge_colors.get(status, (128, 128, 128))
        label = f"{status} | FPS: {fps:.1f}{age_text}"
        cv2.rectangle(output, (8, 8), (min(output.shape[1] - 8, 420), 40), badge_color, -1)
        cv2.putText(
            output, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (255, 255, 255), 2,
        )

        if show_controls:
            h_out = output.shape[0]
            hint = "[s] Select ROI  [r] Reset  [q] Quit"
            if status == "LOST" and self.grounder.mode == "mock":
                hint = "Mock mode: press [s] to draw box or use color prompt | [q] Quit"
            cv2.putText(
                output, hint, (10, h_out - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (235, 235, 235), 1, cv2.LINE_AA,
            )

        return output


def parse_mock_bbox(value):
    if not value:
        return None
    parts = [int(v.strip()) for v in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("Mock bbox must be x,y,width,height")
    return parts


def video_frames(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 0:
        fps = 30.0
    index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = index / fps
            yield index, timestamp, frame, fps
            index += 1
    finally:
        capture.release()


def live_frames(source):
    folder = Path(source)
    if not source.isdigit() and folder.is_dir():
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in extensions
        )
        start = time.perf_counter()
        for index, path in enumerate(files):
            frame = cv2.imread(str(path))
            if frame is not None:
                yield index, time.perf_counter() - start, frame, 30.0
        return

    if source.isdigit():
        cam_idx = int(source)
        capture = None
        if sys.platform == "win32":
            capture = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            if not capture.isOpened():
                capture.release()
                capture = None
        if capture is None:
            capture = cv2.VideoCapture(cam_idx)
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open camera index {source}.")

        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        if fps <= 0:
            fps = 30.0
        index = 0
        failures = 0
        start = time.perf_counter()
        try:
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= 15:
                        break
                    time.sleep(0.01)
                    continue
                failures = 0
                yield index, time.perf_counter() - start, frame, fps
                index += 1
        finally:
            capture.release()
        return

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(
            f"Cannot open live source '{source}' (camera index, stream URL, or frame dir)."
        )

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 0:
        fps = 30.0
    index = 0
    start = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            yield index, time.perf_counter() - start, frame, fps
            index += 1
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(
        description="Prompt-driven object segmentation and tracking"
    )
    parser.add_argument("--prompt", required=True, help="Plain-English object description")
    parser.add_argument("--video", help="Path to a complete video file")
    parser.add_argument(
        "--live", help="Camera index (e.g. 0), stream URL (rtsp/http), or frame directory"
    )
    parser.add_argument("--mock-bbox", help="Offline test box: x,y,width,height")
    parser.add_argument(
        "--mock-response",
        help="Offline mock VLM JSON string or path to a JSON file",
    )
    parser.add_argument(
        "--keyframe-interval",
        type=float,
        default=5.0,
        help="Seconds between async VLM keyframe verification calls (0 disables)",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame cap")
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Also save annotated.mp4 when running in --live mode",
    )
    parser.add_argument(
        "--select-roi",
        action="store_true",
        help="Interactively draw initial target box on the first frame (requires preview)",
    )
    parser.add_argument("--out-dir", help="Output directory (defaults to candidate/vision/out)")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    if bool(args.video) == bool(args.live):
        parser.error("Choose exactly one of --video or --live.")

    mock_bbox = parse_mock_bbox(args.mock_bbox)
    pipeline = VisionPipeline(
        mock_bbox=mock_bbox,
        mock_response=args.mock_response,
        keyframe_interval_s=args.keyframe_interval,
    )

    output_dir = (
        Path(args.out_dir)
        if args.out_dir
        else Path(__file__).resolve().parent / "out"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    tracks_path = output_dir / "tracks.jsonl"
    annotated_path = output_dir / "annotated.mp4"

    frames = (
        video_frames(args.video)
        if args.video
        else live_frames(args.live)
    )

    writer = None
    processed = 0
    write_video = bool(args.video) or args.save_video
    start = time.perf_counter()

    window_name = "Prompt Object Tracker"
    pending_select_roi = bool(args.select_roi and not args.no_preview)

    with tracks_path.open("w", encoding="utf-8") as tracks:
        try:
            for frame_idx, timestamp, frame, source_fps in frames:
                if args.max_frames and processed >= args.max_frames:
                    break

                if pending_select_roi:
                    pending_select_roi = False
                    roi = cv2.selectROI(
                        window_name, frame, fromCenter=False, showCrosshair=True
                    )
                    if roi[2] > 2 and roi[3] > 2:
                        pipeline.tracker.initialize(frame, list(roi), timestamp)

                result, mask = pipeline.process_frame(
                    frame, timestamp, args.prompt
                )

                result["frame_idx"] = frame_idx
                result["timestamp_ms"] = round(timestamp * 1000.0, 2)

                record = {
                    "frame_idx": result["frame_idx"],
                    "timestamp_ms": result["timestamp_ms"],
                    "status": result["status"],
                    "centroid_px": result["centroid_px"],
                    "centroid_norm": result["centroid_norm"],
                    "bbox": result["bbox"],
                    "obb": result.get("obb"),
                    "orientation_deg": result["orientation_deg"],
                    "area_px": result["area_px"],
                    "area_pct": result["area_pct"],
                    "displacement_px": result.get("displacement_px"),
                    "velocity_px_s": result.get("velocity_px_s"),
                    "fps_instant": result["fps_instant"],
                    "vlm_sync_age_ms": result["vlm_sync_age_ms"],
                    "frame_processing_ms": result["frame_processing_ms"],
                }
                tracks.write(json.dumps(record) + "\n")
                tracks.flush()

                annotated = pipeline.annotate(
                    frame, result, mask, show_controls=not args.no_preview
                )

                if write_video:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(
                            str(annotated_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            float(source_fps),
                            (w, h),
                        )
                    writer.write(annotated)

                if not args.no_preview:
                    cv2.imshow(window_name, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("s"):
                        roi = cv2.selectROI(
                            window_name, frame, fromCenter=False, showCrosshair=True
                        )
                        if roi[2] > 2 and roi[3] > 2:
                            pipeline.tracker.initialize(frame, list(roi), timestamp)
                    elif key == ord("r"):
                        pipeline.tracker._lost_result(frame, timestamp, args.prompt)
                        pipeline.last_grounding_request = None

                processed += 1

        finally:
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start
    average_fps = processed / elapsed if elapsed > 0 else 0.0

    print(f"Grounding mode   : {pipeline.grounder.mode}")
    print(f"Frames processed : {processed}")
    print(f"Elapsed seconds  : {elapsed:.2f}")
    print(f"Average FPS      : {average_fps:.2f}")
    print(f"Tracking output  : {tracks_path}")
    if write_video:
        print(f"Annotated video  : {annotated_path}")


if __name__ == "__main__":
    main()
