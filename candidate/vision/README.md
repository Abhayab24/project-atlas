# Level 3 — Live Prompt-Driven Object Segmentation & Localization

Independent computer vision pipeline in `candidate/vision/` that grounds an arbitrary plain-English object description asynchronously via a pluggable VLM/LLM adapter and tracks + segments the target at high CPU FPS using optical flow, Lab appearance modeling, morphological mask cleaning, and moment/PCA geometry extraction.

## Layout
- `grounder.py` — `VisionGrounder`: async background VLM adapter supporting OpenAI-compatible `chat/completions`, Gemini REST `generateContent`, and offline mock/JSON/heuristic modes.
- `segmenter_tracker.py` — `SegmenterTracker`: ROI-cropped GrabCut initialization, LK optical flow + CamShift motion propagation, Lab foreground-vs-background mask refinement, morphological cleaning, absence rejection (`LOST`), local re-acquisition (`REACQUIRING`), and mask geometry extraction (`centroid_px`, `centroid_norm`, `bbox`, `obb`, `orientation_deg`, `area_px`, `area_pct`).
- `runner.py` — `VisionPipeline` (`process_frame(frame, timestamp, description)`) + CLI supporting `--video` and `--live` (camera index, stream URL, or frame directory).
- `test_and_benchmark.py` — Unit tests, end-to-end `LOST -> REACQUIRING -> TRACKING` verification, non-blocking async test, and CPU FPS benchmark.
- `samples/generate_sample.py` — Generates `samples/demo_tracking.mp4` (moving + rotated target, absence window, and re-entry).
- `.env.example` — Environment template for live API drop-in.

## 1. Install Dependencies (under 1 minute)
From the repository root:
```bash
pip install -r candidate/vision/requirements.txt
```
*(On Windows, use `py -m pip install -r candidate/vision/requirements.txt` if `python`/`pip` is not on `PATH`.)*

## 2. Run Verification & CPU FPS Benchmark
```bash
py candidate/vision/test_and_benchmark.py
```

## 3. Run Offline Demo (Zero API Keys Required)
Generate sample clip (already included if generated) and run:
```bash
py candidate/vision/samples/generate_sample.py
py candidate/vision/runner.py --prompt "the red rectangular object" --video candidate/vision/samples/demo_tracking.mp4 --no-preview
```
Outputs are written to:
- `candidate/vision/out/tracks.jsonl`
- `candidate/vision/out/annotated.mp4`

You can also supply an explicit offline bounding box or pasted VLM JSON response:
```bash
py candidate/vision/runner.py --prompt "the target object" --video candidate/vision/samples/demo_tracking.mp4 --mock-bbox 75,145,110,110 --no-preview
py candidate/vision/runner.py --prompt "the target object" --video candidate/vision/samples/demo_tracking.mp4 --mock-response '{"found": true, "bbox": [75, 145, 110, 110], "confidence": 0.95}' --no-preview
```

## 4. Run Live Evaluation (Evaluator API Key + Unseen Video or Live Stream)
Create `candidate/vision/.env` (or export environment variables directly) with zero code edits:
```env
VISION_MODE=auto
VISION_API_URL=https://api.openai.com/v1/chat/completions
VISION_API_KEY=sk-...
VISION_MODEL=gpt-4o-mini
```
*(Or for Gemini REST: set `VISION_API_KEY=<key>`, `VISION_MODEL=gemini-2.5-flash`, and optionally `VISION_API_URL=https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent`.)*

Then run with any input mode:
- **Video file:**
  ```bash
  py candidate/vision/runner.py --prompt "the silver wrench" --video path/to/video.mp4
  ```
- **Webcam (index `0`):**
  ```bash
  py candidate/vision/runner.py --prompt "black hair" --live 0
  ```
  *(Without an API key, `mock` mode automatically detects **hair/hair color** (`black`, `brown`, `blonde`, `red`, `white`/`gray`), **face/head**, **person/skin/hand**, **13+ colors** with `left`/`right`/`top`/`bottom` spatial hints, or any object you box via `--select-roi` / pressing `s`.)*
- **Frame directory stream:**
  ```bash
  py candidate/vision/runner.py --prompt "the person holding a backpack" --live path/to/frames_dir --save-video
  ```
- **RTSP / HTTP video stream:**
  ```bash
  py candidate/vision/runner.py --prompt "the blue helmet" --live rtsp://host:port/stream
  ```
Press `q` in the preview window to stop (or pass `--no-preview` for headless runs).
