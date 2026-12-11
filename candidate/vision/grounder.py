import base64
import json
import os
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()


def _extract_json_object(text):
    """Extract and parse the first JSON object from an LLM response string."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if "```" in cleaned:
            cleaned = cleaned.rsplit("```", 1)[0]
        cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _clamp_bbox(bbox, width, height):
    """Validate and clamp a [x, y, w, h] pixel bbox to image bounds."""
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError("Grounding API returned an invalid bbox.")

    x, y, bw, bh = [int(round(float(v))) for v in bbox]
    if bw <= 0 or bh <= 0:
        raise ValueError("Grounding API returned an empty bbox.")

    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    bw = max(1, min(bw, width - x))
    bh = max(1, min(bh, height - y))
    return [x, y, bw, bh]


class VisionGrounder:
    """Asynchronous plain-English VLM grounding adapter (OpenAI, Gemini, or offline mock)."""

    def __init__(self, mode=None, mock_response=None):
        env_mode = (mode or os.getenv("VISION_MODE", "auto")).strip().lower()
        self.api_url = os.getenv("VISION_API_URL", "").strip()
        self.api_key = os.getenv("VISION_API_KEY", "").strip()
        self.model = os.getenv("VISION_MODEL", "").strip()
        self.mock_response = (
            mock_response
            if mock_response is not None
            else os.getenv("VISION_MOCK_RESPONSE", "").strip() or None
        )

        if env_mode == "auto":
            if self.mock_response:
                self.mode = "mock"
            elif self.api_key and (self.api_url or self.model):
                self.mode = self._infer_provider()
            else:
                self.mode = "mock"
        elif env_mode == "live":
            self.mode = self._infer_provider()
        else:
            self.mode = env_mode

        self.result = None
        self.result_id = 0
        self.error = None
        self.pending = False
        self.last_update = 0.0
        self.last_request_ts = 0.0
        self.lock = threading.Lock()
        self._hog = None

    def _infer_provider(self):
        url_lower = self.api_url.lower()
        model_lower = self.model.lower()
        if (
            "generativelanguage.googleapis.com" in url_lower
            or ":generatecontent" in url_lower
            or (not self.api_url and model_lower.startswith("gemini"))
        ):
            return "gemini"
        return "openai"

    def _build_prompt(self, description, width, height):
        return (
            f"Find the object described here in the supplied image:\n\n"
            f"{description}\n\n"
            f"Return ONLY valid JSON:\n"
            f'{{\n  "found": true,\n  "bbox": [x, y, width, height],\n  "confidence": 0.0\n}}\n\n'
            f"Coordinates must be pixel coordinates in the original {width}x{height} image. "
            f"The box must tightly surround the described object.\n"
            f'If absent or uncertain, return:\n{{"found": false, "bbox": null, "confidence": 0.0}}\n'
            f"Do not guess if the object is not visible."
        )

    def _parse_payload(self, raw_text, width, height):
        result = _extract_json_object(raw_text)
        if not result.get("found") or result.get("bbox") is None:
            return {
                "found": False,
                "bbox": None,
                "confidence": float(result.get("confidence", 0.0)),
            }

        bbox = _clamp_bbox(result["bbox"], width, height)
        return {
            "found": True,
            "bbox": bbox,
            "confidence": float(result.get("confidence", 0.0)),
        }

    @staticmethod
    def _skin_mask(frame):
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask_ycrcb = cv2.inRange(
            ycrcb, np.array([40, 133, 77]), np.array([255, 178, 130])
        )
        mask_hsv1 = cv2.inRange(hsv, np.array([0, 25, 45]), np.array([25, 255, 255]))
        mask_hsv2 = cv2.inRange(hsv, np.array([168, 25, 45]), np.array([180, 255, 255]))
        skin = mask_ycrcb & (mask_hsv1 | mask_hsv2)
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        return skin

    @classmethod
    def _find_face_region(cls, frame):
        """Locate the most plausible face/head skin region without external XML models."""
        h_img, w_img = frame.shape[:2]
        frame_area = float(h_img * w_img)
        skin = cls._skin_mask(frame)

        count, _, stats, centroids = cv2.connectedComponentsWithStats(
            skin, connectivity=8
        )
        best_bbox = None
        best_score = -1.0

        for idx in range(1, count):
            x, y, bw, bh, area = [int(v) for v in stats[idx]]
            area_ratio = area / frame_area
            if area_ratio < 0.012 or area_ratio > 0.45:
                continue
            aspect = bw / max(1.0, float(bh))
            if aspect < 0.50 or aspect > 1.50:
                continue
            solidity = area / max(1.0, float(bw * bh))
            if solidity < 0.35:
                continue

            # Prefer centered, upper-middle faces of good size.
            cx, cy = centroids[idx]
            center_bias = 1.0 - 0.5 * abs(cx / w_img - 0.5) - 0.3 * abs(cy / h_img - 0.45)
            score = area_ratio * max(0.2, center_bias)
            if score > best_score:
                best_score = score
                best_bbox = [x, y, bw, bh]

        return best_bbox, skin

    @staticmethod
    def _color_mask(hsv, lab, color_name):
        if color_name in ("red", "crimson", "maroon"):
            m1 = cv2.inRange(hsv, np.array([0, 85, 60]), np.array([10, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([168, 85, 60]), np.array([180, 255, 255]))
            return m1 | m2
        if color_name == "orange":
            return cv2.inRange(hsv, np.array([11, 95, 75]), np.array([22, 255, 255]))
        if color_name in ("yellow", "gold", "golden", "blonde", "blond"):
            return cv2.inRange(hsv, np.array([18, 60, 100]), np.array([36, 255, 255]))
        if color_name in ("green", "lime", "olive"):
            return cv2.inRange(hsv, np.array([36, 70, 50]), np.array([85, 255, 255]))
        if color_name in ("cyan", "teal", "turquoise"):
            return cv2.inRange(hsv, np.array([80, 70, 60]), np.array([98, 255, 255]))
        if color_name in ("blue", "navy"):
            return cv2.inRange(hsv, np.array([96, 75, 50]), np.array([132, 255, 255]))
        if color_name in ("purple", "violet", "magenta"):
            return cv2.inRange(hsv, np.array([130, 65, 50]), np.array([162, 255, 255]))
        if color_name == "pink":
            m1 = cv2.inRange(hsv, np.array([150, 45, 110]), np.array([175, 210, 255]))
            m2 = cv2.inRange(hsv, np.array([0, 45, 140]), np.array([10, 175, 255]))
            return m1 | m2
        if color_name in ("brown", "brunette", "chestnut"):
            m_hsv = cv2.inRange(hsv, np.array([4, 35, 35]), np.array([25, 220, 175]))
            m_lab = cv2.inRange(lab, np.array([25, 124, 126]), np.array([155, 165, 175]))
            return m_hsv & m_lab
        if color_name in ("black", "dark", "jet"):
            m_hsv = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 110, 78]))
            m_lab = cv2.inRange(lab, np.array([0, 110, 110]), np.array([85, 146, 146]))
            return m_hsv & m_lab
        if color_name in ("white",):
            return cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 45, 255]))
        if color_name in ("gray", "grey", "silver"):
            return cv2.inRange(hsv, np.array([0, 0, 75]), np.array([180, 48, 200]))
        return None

    @staticmethod
    def _extract_hair_color(desc):
        for color in (
            "black", "dark", "jet",
            "brown", "brunette", "chestnut",
            "blonde", "blond", "golden",
            "red", "ginger", "auburn",
            "white", "gray", "grey", "silver",
        ):
            if re.search(rf"\b{color}\b", desc):
                return color
        return None

    def _find_hair_region(self, frame, desc):
        """Locate hair above/around the detected face, respecting requested hair color."""
        face_bbox, skin_mask = self._find_face_region(frame)
        if face_bbox is None:
            return None

        h_img, w_img = frame.shape[:2]
        fx, fy, fw, fh = face_bbox

        hx0 = max(0, fx - int(0.32 * fw))
        hy0 = max(0, fy - int(0.70 * fh))
        hx1 = min(w_img, fx + fw + int(0.32 * fw))
        hy1 = min(h_img, fy + int(0.75 * fh))

        if hx1 - hx0 < 20 or hy1 - hy0 < 20:
            return None

        roi = frame[hy0:hy1, hx0:hx1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab)
        skin_roi = cv2.dilate(
            skin_mask[hy0:hy1, hx0:hx1], np.ones((7, 7), np.uint8)
        )

        # Exclude the central lower face box (eyes/nose/mouth) while allowing forehead hairline.
        rh, rw = roi.shape[:2]
        inner_face = np.zeros((rh, rw), np.uint8)
        ix0 = max(0, (fx + int(0.15 * fw)) - hx0)
        iy0 = max(0, (fy + int(0.18 * fh)) - hy0)
        ix1 = min(rw, (fx + int(0.85 * fw)) - hx0)
        iy1 = min(rh, (fy + fh) - hy0)
        if ix1 > ix0 and iy1 > iy0:
            inner_face[iy0:iy1, ix0:ix1] = 255

        non_face = cv2.bitwise_not(skin_roi | inner_face)

        hair_color = self._extract_hair_color(desc)
        if hair_color in ("red", "ginger", "auburn"):
            cand = self._color_mask(hsv, lab, "red")
        elif hair_color is not None:
            cand = self._color_mask(hsv, lab, hair_color)
        else:
            # Generic hair: non-skin crown region differing from upper frame border if available.
            border_samples = []
            if hx0 > 8:
                border_samples.append(frame[hy0:hy1, :hx0])
            if hx1 < w_img - 8:
                border_samples.append(frame[hy0:hy1, hx1:])
            if border_samples:
                bg_pixels = np.vstack(
                    [cv2.cvtColor(b, cv2.COLOR_BGR2Lab).reshape(-1, 3) for b in border_samples]
                )
                bg_median = np.median(bg_pixels, axis=0).astype(np.float32)
                dist = np.linalg.norm(lab.astype(np.float32) - bg_median, axis=2)
                cand = np.where(dist >= 20.0, 255, 0).astype(np.uint8)
            else:
                cand = np.where(hsv[:, :, 2] <= 120, 255, 0).astype(np.uint8)

        cand = cand & non_face
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        count, _, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        if count <= 1:
            return None

        min_hair_area = max(140, int(0.08 * fw * fh))
        crown_limit_y = (fy - hy0) + int(0.35 * fh)

        best_bbox = None
        best_area = 0
        for idx in range(1, count):
            sx, sy, sbw, sbh, area = [int(v) for v in stats[idx]]
            if area < min_hair_area:
                continue
            # Hair region must touch or sit above the upper half of the face.
            if sy > crown_limit_y:
                continue
            # Ignore a full-frame background shadow spanning the entire ROI width & height.
            if sbw >= int(0.96 * rw) and sbh >= int(0.95 * rh) and area > 0.75 * rw * rh:
                continue
            if area > best_area:
                best_area = area
                best_bbox = [hx0 + sx, hy0 + sy, sbw, sbh]

        if best_bbox is None:
            return None
        return _clamp_bbox(best_bbox, w_img, h_img)

    @staticmethod
    def _spatial_weight(cx, cy, w_img, h_img, desc):
        nx = cx / max(1.0, float(w_img))
        ny = cy / max(1.0, float(h_img))
        weight = 1.0
        if re.search(r"\bleft\b", desc):
            weight *= max(0.15, 1.25 - nx)
        if re.search(r"\bright\b", desc):
            weight *= max(0.15, 0.25 + nx)
        if re.search(r"\b(top|upper)\b", desc):
            weight *= max(0.15, 1.25 - ny)
        if re.search(r"\b(bottom|lower)\b", desc):
            weight *= max(0.15, 0.25 + ny)
        if re.search(r"\b(center|middle)\b", desc):
            weight *= max(0.2, 1.2 - abs(nx - 0.5) - abs(ny - 0.5))
        return weight

    def _find_person_region(self, frame):
        h_img, w_img = frame.shape[:2]
        face_bbox, _ = self._find_face_region(frame)
        if face_bbox is not None:
            fx, fy, fw, fh = face_bbox
            px0 = max(0, fx - int(0.75 * fw))
            py0 = max(0, fy - int(0.55 * fh))
            px1 = min(w_img, fx + fw + int(0.75 * fw))
            py1 = min(h_img, fy + int(3.0 * fh))
            return _clamp_bbox([px0, py0, px1 - px0, py1 - py0], w_img, h_img)

        if self._hog is None:
            self._hog = cv2.HOGDescriptor()
            self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        rects, weights = self._hog.detectMultiScale(
            frame, winStride=(8, 8), padding=(8, 8), scale=1.05
        )
        if len(rects) > 0:
            best_i = int(np.argmax(weights))
            return _clamp_bbox(list(rects[best_i]), w_img, h_img)
        return None

    def _mock_offline_grounding(self, description, frame):
        """Offline heuristic grounding for hair/face/skin/person and extended color prompts."""
        desc = description.lower()
        h_img, w_img = frame.shape[:2]
        frame_area = float(h_img * w_img)

        if re.search(r"\b(hair|bangs|ponytail|beard|mustache)\b", desc):
            bbox = self._find_hair_region(frame, desc)
            if bbox is not None:
                return {
                    "found": True,
                    "bbox": bbox,
                    "confidence": 0.78,
                    "mode": "mock-hair",
                }
            return {"found": False, "bbox": None, "confidence": 0.0, "mode": "mock-hair"}

        if re.search(r"\b(face|head)\b", desc):
            face_bbox, _ = self._find_face_region(frame)
            if face_bbox is not None:
                return {
                    "found": True,
                    "bbox": _clamp_bbox(face_bbox, w_img, h_img),
                    "confidence": 0.78,
                    "mode": "mock-face",
                }
            return {"found": False, "bbox": None, "confidence": 0.0, "mode": "mock-face"}

        if re.search(r"\b(person|human|man|woman|boy|girl)\b", desc):
            person_bbox = self._find_person_region(frame)
            if person_bbox is not None:
                return {
                    "found": True,
                    "bbox": person_bbox,
                    "confidence": 0.74,
                    "mode": "mock-person",
                }
            return {"found": False, "bbox": None, "confidence": 0.0, "mode": "mock-person"}

        if re.search(r"\b(skin|hand|palm)\b", desc):
            skin = self._skin_mask(frame)
            count, _, stats, centroids = cv2.connectedComponentsWithStats(skin, connectivity=8)
            best_bbox = None
            best_score = -1.0
            for idx in range(1, count):
                x, y, bw, bh, area = [int(v) for v in stats[idx]]
                if area < max(150, int(0.005 * frame_area)) or area > int(0.45 * frame_area):
                    continue
                score = area * self._spatial_weight(*centroids[idx], w_img, h_img, desc)
                if score > best_score:
                    best_score = score
                    best_bbox = [x, y, bw, bh]
            if best_bbox is not None:
                return {
                    "found": True,
                    "bbox": _clamp_bbox(best_bbox, w_img, h_img),
                    "confidence": 0.72,
                    "mode": "mock-skin",
                }
            return {"found": False, "bbox": None, "confidence": 0.0, "mode": "mock-skin"}

        color_keywords = (
            "red", "crimson", "maroon",
            "orange",
            "yellow", "gold", "golden", "blonde", "blond",
            "green", "lime", "olive",
            "cyan", "teal", "turquoise",
            "blue", "navy",
            "purple", "violet", "magenta",
            "pink",
            "brown", "brunette", "chestnut",
            "black", "dark", "jet",
            "white",
            "gray", "grey", "silver",
        )

        matched_color = None
        for color in color_keywords:
            if re.search(rf"\b{color}\b", desc):
                matched_color = color
                break

        if matched_color is None:
            return {
                "found": False,
                "bbox": None,
                "confidence": 0.0,
                "mode": "mock",
                "message": "Mock mode requires --mock-bbox, mock JSON, hair/face/person, or a color prompt.",
            }

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        needs_lab = matched_color in ("brown", "brunette", "chestnut", "black", "dark", "jet")
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab) if needs_lab else None
        mask = self._color_mask(hsv, lab, matched_color)
        if mask is None:
            return {"found": False, "bbox": None, "confidence": 0.0, "mode": "mock"}

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            return {"found": False, "bbox": None, "confidence": 0.0, "mode": "mock"}

        achromatic = matched_color in ("black", "dark", "jet", "white", "gray", "grey", "silver")
        min_area = max(140, int((0.004 if achromatic else 0.0005) * frame_area))
        max_area = int((0.40 if achromatic else 0.85) * frame_area)

        best_bbox = None
        best_score = -1.0
        for idx in range(1, count):
            x, y, bw, bh, area = [int(v) for v in stats[idx]]
            if area < min_area or area > max_area:
                continue
            score = area * self._spatial_weight(*centroids[idx], w_img, h_img, desc)
            if score > best_score:
                best_score = score
                best_bbox = [x, y, bw, bh]

        if best_bbox is None:
            return {"found": False, "bbox": None, "confidence": 0.0, "mode": "mock"}

        return {
            "found": True,
            "bbox": _clamp_bbox(best_bbox, w_img, h_img),
            "confidence": 0.75,
            "mode": "mock-heuristic",
        }

    def _request_mock(self, description, frame):
        height, width = frame.shape[:2]
        if self.mock_response:
            raw = self.mock_response
            path = Path(raw)
            if path.is_file():
                raw = path.read_text(encoding="utf-8")
            parsed = self._parse_payload(raw, width, height)
            parsed["mode"] = "mock-json"
            return parsed

        return self._mock_offline_grounding(description, frame)

    def _request_openai(self, prompt, image_b64, width, height):
        url = self.api_url or "https://api.openai.com/v1/chat/completions"
        if url.rstrip("/").endswith("/v1"):
            url = url.rstrip("/") + "/chat/completions"

        model = self.model or "gpt-4o-mini"
        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_b64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    }
                ],
                "temperature": 0,
            },
            timeout=30,
        )
        response.raise_for_status()

        content = response.json()["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return self._parse_payload(content, width, height)

    def _request_gemini(self, prompt, image_b64, width, height):
        model = self.model or "gemini-2.5-flash"
        url = self.api_url or (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        )
        headers = {"Content-Type": "application/json"}
        if "key=" not in url:
            headers["x-goog-api-key"] = self.api_key

        response = requests.post(
            url,
            headers=headers,
            json={
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {
                                "inline_data": {
                                    "mime_type": "image/jpeg",
                                    "data": image_b64,
                                }
                            },
                        ]
                    }
                ],
                "generationConfig": {
                    "temperature": 0,
                    "responseMimeType": "application/json",
                },
            },
            timeout=30,
        )
        response.raise_for_status()

        data = response.json()
        parts = data["candidates"][0]["content"]["parts"]
        content = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
        return self._parse_payload(content, width, height)

    def _request_grounding(self, description, frame):
        if self.mode == "mock":
            return self._request_mock(description, frame)

        if not self.api_key:
            raise RuntimeError("Set VISION_API_KEY for live grounding mode.")

        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError("Could not encode frame.")

        image_b64 = base64.b64encode(encoded.tobytes()).decode("utf-8")
        height, width = frame.shape[:2]
        prompt = self._build_prompt(description, width, height)

        if self.mode == "gemini":
            return self._request_gemini(prompt, image_b64, width, height)
        return self._request_openai(prompt, image_b64, width, height)

    def submit(self, description, frame):
        with self.lock:
            if self.pending:
                return False
            self.pending = True
            self.error = None
            self.last_request_ts = time.time()

        frame_copy = frame.copy()

        def worker():
            try:
                result = self._request_grounding(description, frame_copy)
                with self.lock:
                    self.result = result
                    self.result_id += 1
                    self.last_update = time.time()
            except Exception as exc:
                with self.lock:
                    self.error = str(exc)
            finally:
                with self.lock:
                    self.pending = False

        threading.Thread(target=worker, daemon=True).start()
        return True

    def snapshot(self):
        with self.lock:
            return {
                "result": self.result,
                "result_id": self.result_id,
                "error": self.error,
                "pending": self.pending,
                "age_ms": (
                    round((time.time() - self.last_update) * 1000, 2)
                    if self.last_update
                    else None
                ),
            }
