from pathlib import Path
import cv2
import numpy as np


def make_demo_video(output_path, num_frames=120, width=640, height=480, fps=30.0):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    base_bg = np.full((height, width, 3), 210, dtype=np.uint8)
    # Subtle textured background + static blue/green distractors.
    noise = rng.integers(-12, 13, size=(height, width, 1), dtype=np.int16)
    base_bg = np.clip(base_bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for gx in range(0, width, 80):
        cv2.line(base_bg, (gx, 0), (gx, height), (190, 190, 190), 1)
    for gy in range(0, height, 80):
        cv2.line(base_bg, (0, gy), (width, gy), (190, 190, 190), 1)

    # Static distractors that must NOT be confused with the red target.
    cv2.rectangle(base_bg, (470, 320), (570, 410), (180, 90, 40), -1)
    cv2.circle(base_bg, (110, 380), 38, (60, 150, 70), -1)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    for idx in range(num_frames):
        frame = base_bg.copy()

        # Frames 0..49: moving & slightly rotating red object.
        # Frames 50..79: object completely absent (tests LOST without hallucination).
        # Frames 80..119: object re-enters at new position (tests REACQUIRING -> TRACKING).
        present = idx < 50 or idx >= 80
        if present:
            if idx < 50:
                cx = 130 + idx * 5.0
                cy = 200 + 35.0 * np.sin(idx * 0.12)
                angle = -20.0 + idx * 0.8
            else:
                t = idx - 80
                cx = 420 - t * 3.5
                cy = 180 + 25.0 * np.cos(t * 0.1)
                angle = 15.0 + t * 0.6

            rect = ((float(cx), float(cy)), (110.0, 48.0), float(angle))
            pts = cv2.boxPoints(rect).astype(np.int32)
            cv2.fillConvexPoly(frame, pts, (30, 35, 220))

            # Add surface markings/features on the target object.
            rad = np.radians(angle)
            ux, uy = np.cos(rad), np.sin(rad)
            p1 = (int(cx - 28 * ux), int(cy - 28 * uy))
            p2 = (int(cx + 28 * ux), int(cy + 28 * uy))
            cv2.circle(frame, p1, 8, (240, 240, 245), -1)
            cv2.circle(frame, p2, 6, (40, 200, 245), -1)

        writer.write(frame)

    writer.release()
    return output_path


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "demo_tracking.mp4"
    make_demo_video(out)
    print(f"Generated {out}")
