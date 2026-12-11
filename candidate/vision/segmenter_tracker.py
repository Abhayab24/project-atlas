import cv2
import numpy as np


class SegmenterTracker:
    """Fast local segmentation, optical-flow + appearance tracking, and mask geometry."""

    def __init__(self, min_area=80, max_working_dim=800, auto_reacquire=True):
        self.min_area = min_area
        self.max_working_dim = max_working_dim
        self.auto_reacquire = auto_reacquire

        self.prev_gray = None
        self.prev_mask = None
        self.prev_points = None
        self.prev_timestamp = None
        self.prev_centroid = None
        self.prev_bbox = None
        self.prev_axis = None

        self.ref_hist = None
        self.bg_hist = None
        self.fg_lut = None
        self.fg_bg_sep = 0.0
        self.ref_patch = None
        self.ref_patch_std = 0.0
        self.ref_area = 0
        self.ref_aspect = 1.0

        self.status = "LOST"
        self.reacquiring = False
        self.ever_initialized = False

    def _clean_mask(self, mask):
        mask = (mask > 0).astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        if count <= 1:
            return np.zeros_like(mask)

        areas = stats[1:, cv2.CC_STAT_AREA]
        best = int(np.argmax(areas)) + 1
        if stats[best, cv2.CC_STAT_AREA] < self.min_area:
            return np.zeros_like(mask)

        return np.where(labels == best, 255, 0).astype(np.uint8)

    @staticmethod
    def _quantize_lab(bgr_roi):
        lab = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2Lab)
        lq = (lab[:, :, 0].astype(np.int32) * 8) >> 8
        aq = (lab[:, :, 1].astype(np.int32) * 12) >> 8
        bq = (lab[:, :, 2].astype(np.int32) * 12) >> 8
        return lq, aq, bq

    @classmethod
    def _lab_histogram(cls, bgr_roi, mask_roi):
        lq, aq, bq = cls._quantize_lab(bgr_roi)
        idx = (lq * 144 + aq * 12 + bq)[mask_roi > 0]
        if idx.size == 0:
            return None
        hist = np.bincount(idx, minlength=8 * 12 * 12).astype(np.float32)
        total = float(hist.sum())
        if total > 0:
            hist /= total
        return hist.reshape((8, 12, 12))

    def _update_appearance_model(self, frame, mask):
        x, y, bw, bh = cv2.boundingRect(mask)
        if bw <= 0 or bh <= 0:
            return

        h, w = frame.shape[:2]
        pad = max(16, int(0.3 * max(bw, bh)))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)

        roi_bgr = frame[y0:y1, x0:x1]
        roi_mask = mask[y0:y1, x0:x1]

        fg_hist = self._lab_histogram(roi_bgr, roi_mask)
        if fg_hist is None:
            return

        dil_outer = cv2.dilate(roi_mask, np.ones((19, 19), np.uint8))
        dil_inner = cv2.dilate(roi_mask, np.ones((5, 5), np.uint8))
        bg_ring = cv2.subtract(dil_outer, dil_inner)
        if cv2.countNonZero(bg_ring) < 20:
            bg_ring = cv2.bitwise_not(dil_inner)

        bg_hist = self._lab_histogram(roi_bgr, bg_ring)
        if bg_hist is None:
            bg_hist = np.full_like(fg_hist, 1.0 / fg_hist.size)

        self.ref_hist = fg_hist
        self.bg_hist = bg_hist
        self.fg_lut = fg_hist / (fg_hist + bg_hist + 1e-6)
        self.fg_bg_sep = float(
            cv2.compareHist(
                fg_hist.reshape(-1), bg_hist.reshape(-1), cv2.HISTCMP_BHATTACHARYYA
            )
        )

        gray_crop = cv2.cvtColor(frame[y:y + bh, x:x + bw], cv2.COLOR_BGR2GRAY)
        self.ref_patch = cv2.resize(gray_crop, (24, 24), interpolation=cv2.INTER_AREA)
        self.ref_patch_std = float(np.std(self.ref_patch))
        self.ref_area = int(cv2.countNonZero(mask))
        self.ref_aspect = bw / max(1.0, float(bh))

    def _fg_prob_roi(self, bgr_roi):
        if self.fg_lut is None:
            return None
        lq, aq, bq = self._quantize_lab(bgr_roi)
        return self.fg_lut[lq, aq, bq]

    def _make_mask(self, frame, bbox):
        h, w = frame.shape[:2]
        x, y, bw, bh = [int(v) for v in bbox]
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))
        x2 = max(x + 1, min(x + bw, w))
        y2 = max(y + 1, min(y + bh, h))

        if x2 - x < 3 or y2 - y < 3:
            return np.zeros((h, w), np.uint8)

        # Crop a padded ROI so GrabCut stays fast even on high-res frames.
        pad = max(16, int(0.3 * max(x2 - x, y2 - y)))
        rx0 = max(0, x - pad)
        ry0 = max(0, y - pad)
        rx1 = min(w, x2 + pad)
        ry1 = min(h, y2 + pad)

        roi = frame[ry0:ry1, rx0:rx1]
        rh, rw = roi.shape[:2]
        scale = 1.0
        if max(rh, rw) > 320:
            scale = 320.0 / max(rh, rw)
            roi_small = cv2.resize(
                roi, (max(8, int(rw * scale)), max(8, int(rh * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            roi_small = roi

        sh, sw = roi_small.shape[:2]
        sx = int(round((x - rx0) * scale))
        sy = int(round((y - ry0) * scale))
        sbw = max(2, int(round((x2 - x) * scale)))
        sbh = max(2, int(round((y2 - y) * scale)))
        sx = max(0, min(sx, sw - 2))
        sy = max(0, min(sy, sh - 2))
        sbw = max(2, min(sbw, sw - sx))
        sbh = max(2, min(sbh, sh - sy))

        # Ensure GrabCut always sees at least 1px of background outside the rect.
        if sx == 0 and sbw == sw and sw > 4:
            sx, sbw = 1, sw - 2
        if sy == 0 and sbh == sh and sh > 4:
            sy, sbh = 1, sh - 2

        rect = (sx, sy, sbw, sbh)
        gc_mask = np.zeros((sh, sw), np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)

        binary_roi = None
        try:
            cv2.grabCut(
                roi_small, gc_mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT
            )
            binary_small = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
                255, 0,
            ).astype(np.uint8)
            if scale != 1.0:
                binary_roi = cv2.resize(
                    binary_small, (rw, rh), interpolation=cv2.INTER_NEAREST
                )
            else:
                binary_roi = binary_small
        except cv2.error:
            binary_roi = None

        full_mask = np.zeros((h, w), np.uint8)
        if binary_roi is not None:
            full_mask[ry0:ry1, rx0:rx1] = binary_roi
            cleaned = self._clean_mask(full_mask)
            if cv2.countNonZero(cleaned) >= self.min_area:
                return cleaned

        # Fallback: foreground-vs-border color contrast inside the bbox.
        inner = np.zeros((h, w), np.uint8)
        inner[y:y2, x:x2] = 255
        if rx1 - rx0 > (x2 - x) + 4 or ry1 - ry0 > (y2 - y) + 4:
            box_roi = frame[y:y2, x:x2]
            lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab).astype(np.float32)
            bg_mask = np.ones((rh, rw), dtype=bool)
            bg_mask[y - ry0:y2 - ry0, x - rx0:x2 - rx0] = False
            if np.any(bg_mask):
                bg_mean = lab_roi[bg_mask].mean(axis=0)
                dist = np.linalg.norm(
                    cv2.cvtColor(box_roi, cv2.COLOR_BGR2Lab).astype(np.float32) - bg_mean,
                    axis=2,
                )
                fg_box = np.where(dist > 18.0, 255, 0).astype(np.uint8)
                full_mask.fill(0)
                full_mask[y:y2, x:x2] = fg_box
                cleaned = self._clean_mask(full_mask)
                if cv2.countNonZero(cleaned) >= self.min_area:
                    return cleaned

        return self._clean_mask(inner)

    @staticmethod
    def _extract_features(gray, mask):
        eroded = cv2.erode(mask, np.ones((3, 3), np.uint8))
        feat_mask = eroded if cv2.countNonZero(eroded) >= 40 else mask
        return cv2.goodFeaturesToTrack(
            gray, maxCorners=150, qualityLevel=0.01, minDistance=5, mask=feat_mask
        )

    def initialize(self, frame, bbox, timestamp=0.0):
        mask = self._make_mask(frame, bbox)
        if cv2.countNonZero(mask) < self.min_area:
            self.status = "LOST"
            return False

        self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.prev_mask = mask
        self.prev_points = self._extract_features(self.prev_gray, mask)
        self.prev_timestamp = timestamp
        geom = self._geometry(mask, frame.shape[:2])
        self.prev_centroid = geom["centroid_px"]
        self.prev_bbox = geom["bbox"]
        self.prev_axis = None

        self._update_appearance_model(frame, mask)

        # A successful initialization after a previous tracking session
        # is a reacquisition, not a normal first-time initialization.
        self.reacquiring = self.ever_initialized
        self.status = "REACQUIRING" if self.reacquiring else "TRACKING"
        self.ever_initialized = True
        return True

    def _geometry(self, mask, shape):
        h, w = shape
        area = int(cv2.countNonZero(mask))
        if area == 0:
            return {
                "centroid_px": None,
                "centroid_norm": None,
                "bbox": None,
                "obb": None,
                "orientation_deg": None,
                "area_px": 0,
                "area_pct": 0.0,
            }

        moments = cv2.moments(mask, binaryImage=True)
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        x, y, bw, bh = cv2.boundingRect(mask)

        # Principal-axis angle from second-order central moments (PCA equivalent).
        denom = moments["mu20"] - moments["mu02"]
        if abs(denom) < 1e-9 and abs(moments["mu11"]) < 1e-9:
            angle = 0.0
        else:
            angle = float(
                np.degrees(0.5 * np.arctan2(2.0 * moments["mu11"], denom))
            )

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        obb = None
        if contours:
            all_pts = np.vstack(contours)
            rect = cv2.minAreaRect(all_pts)
            box_pts = cv2.boxPoints(rect)
            obb = [[round(float(px), 1), round(float(py), 1)] for px, py in box_pts]

        return {
            "centroid_px": [round(float(cx), 2), round(float(cy), 2)],
            "centroid_norm": [
                round(float(cx / w), 6),
                round(float(cy / h), 6),
            ],
            "bbox": [int(x), int(y), int(bw), int(bh)],
            "obb": obb,
            "orientation_deg": round(angle, 2),
            "area_px": area,
            "area_pct": round(100.0 * area / (w * h), 6),
        }

    def _lost_result(self, frame, timestamp, description):
        h, w = frame.shape[:2]
        self.status = "LOST"
        self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.prev_mask = np.zeros((h, w), np.uint8)
        self.prev_points = None
        self.prev_timestamp = timestamp
        self.prev_centroid = None
        self.prev_bbox = None
        self.prev_axis = None

        result = self._geometry(self.prev_mask, (h, w))
        result.update({
            "status": "LOST",
            "displacement_px": None,
            "velocity_px_s": None,
            "description": description,
        })
        return result, self.prev_mask

    def _motion_prior(self, frame, gray):
        """Predict candidate mask using LK optical flow, or appearance/template fallback."""
        h, w = gray.shape
        if (
            self.prev_gray is not None
            and self.prev_points is not None
            and len(self.prev_points) >= 4
        ):
            next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.prev_points, None
            )
            if next_points is not None and status is not None:
                good_old = self.prev_points[status.flatten() == 1]
                good_new = next_points[status.flatten() == 1]
                if len(good_new) >= 4:
                    transform, inliers = cv2.estimateAffinePartial2D(
                        good_old, good_new, method=cv2.RANSAC, ransacReprojThreshold=3.0
                    )
                    if transform is not None and inliers is not None and int(inliers.sum()) >= 4:
                        warped = cv2.warpAffine(
                            self.prev_mask, transform, (w, h),
                            flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0,
                        )
                        return warped

        # Fallback for smooth/textureless targets: local CamShift + template search.
        if self.prev_bbox is None or self.fg_lut is None:
            return None

        px, py, pbw, pbh = self.prev_bbox
        margin = max(32, int(max(pbw, pbh)))
        rx0 = max(0, px - margin)
        ry0 = max(0, py - margin)
        rx1 = min(w, px + pbw + margin)
        ry1 = min(h, py + pbh + margin)

        if rx1 - rx0 < 8 or ry1 - ry0 < 8:
            return None

        prob = self._fg_prob_roi(frame[ry0:ry1, rx0:rx1])
        if prob is None or float(prob.max()) < 0.45:
            return None

        prob_u8 = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
        win = (max(0, px - rx0), max(0, py - ry0), max(2, pbw), max(2, pbh))
        term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
        _, new_win = cv2.meanShift(prob_u8, win, term_crit)

        dx = (rx0 + new_win[0]) - px
        dy = (ry0 + new_win[1]) - py
        shift = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        return cv2.warpAffine(
            self.prev_mask, shift, (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    def _refine_mask_with_appearance(self, frame, prior_mask):
        """Refine propagated mask inside a padded ROI using Lab foreground likelihood."""
        if self.fg_lut is None or self.fg_bg_sep < 0.38:
            return self._clean_mask(prior_mask)

        x, y, bw, bh = cv2.boundingRect(prior_mask)
        if bw <= 0 or bh <= 0:
            return np.zeros_like(prior_mask)

        h, w = frame.shape[:2]
        pad = max(16, int(0.25 * max(bw, bh)))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)

        roi_bgr = frame[y0:y1, x0:x1]
        roi_prior = prior_mask[y0:y1, x0:x1]
        fg_prob = self._fg_prob_roi(roi_bgr)
        if fg_prob is None:
            return self._clean_mask(prior_mask)

        dilated_prior = cv2.dilate(roi_prior, np.ones((11, 11), np.uint8))
        # Grow into foreground-confident pixels near the motion prior while
        # dropping pixels that strongly match the background model.
        refined_roi = np.where(
            ((fg_prob >= 0.50) & (dilated_prior > 0))
            | ((roi_prior > 0) & (fg_prob >= 0.18)),
            255, 0,
        ).astype(np.uint8)

        full_mask = np.zeros_like(prior_mask)
        full_mask[y0:y1, x0:x1] = refined_roi
        return self._clean_mask(full_mask)

    def _verify_presence(self, frame, gray, mask):
        """Reject empty/occluded regions so the tracker never hallucinates a mask."""
        if self.ref_hist is None:
            return True

        x, y, bw, bh = cv2.boundingRect(mask)
        if bw <= 0 or bh <= 0:
            return False

        roi_bgr = frame[y:y + bh, x:x + bw]
        roi_mask = mask[y:y + bh, x:x + bw]
        curr_hist = self._lab_histogram(roi_bgr, roi_mask)
        if curr_hist is None:
            return False

        hist_dist = float(
            cv2.compareHist(
                curr_hist.reshape(-1),
                self.ref_hist.reshape(-1),
                cv2.HISTCMP_BHATTACHARYYA,
            )
        )

        patch_corr = None
        if self.ref_patch is not None and self.ref_patch_std >= 8.0:
            gray_crop = gray[y:y + bh, x:x + bw]
            patch = cv2.resize(gray_crop, (24, 24), interpolation=cv2.INTER_AREA)
            if float(np.std(patch)) >= 4.0:
                res = cv2.matchTemplate(patch, self.ref_patch, cv2.TM_CCOEFF_NORMED)
                patch_corr = float(res[0, 0])

        if hist_dist > 0.72 and (patch_corr is None or patch_corr < 0.25):
            return False

        return True

    def _try_local_reacquire(self, frame, gray, timestamp):
        """Fast downscaled search for a previously tracked target returning to view."""
        if self.fg_lut is None or self.ref_hist is None or self.ref_area < self.min_area:
            return False

        h, w = frame.shape[:2]
        scale = 1.0
        if max(h, w) > 320:
            scale = 320.0 / max(h, w)
            small = cv2.resize(
                frame, (max(16, int(w * scale)), max(16, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame

        prob = self._fg_prob_roi(small)
        if prob is None:
            return False

        cand = np.where(prob >= 0.60, 255, 0).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, kernel)
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, kernel)

        count, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        if count <= 1:
            return False

        min_scaled_area = max(12.0, 0.25 * self.ref_area * (scale ** 2))
        max_scaled_area = 2.5 * self.ref_area * (scale ** 2)

        best_bbox = None
        best_score = -1.0
        for idx in range(1, count):
            area_s = float(stats[idx, cv2.CC_STAT_AREA])
            if area_s < min_scaled_area or area_s > max_scaled_area:
                continue

            sx = int(stats[idx, cv2.CC_STAT_LEFT])
            sy = int(stats[idx, cv2.CC_STAT_TOP])
            sbw = int(stats[idx, cv2.CC_STAT_WIDTH])
            sbh = int(stats[idx, cv2.CC_STAT_HEIGHT])

            comp_mask = np.where(labels[sy:sy + sbh, sx:sx + sbw] == idx, 255, 0).astype(np.uint8)
            comp_hist = self._lab_histogram(small[sy:sy + sbh, sx:sx + sbw], comp_mask)
            if comp_hist is None:
                continue

            dist = float(
                cv2.compareHist(
                    comp_hist.reshape(-1),
                    self.ref_hist.reshape(-1),
                    cv2.HISTCMP_BHATTACHARYYA,
                )
            )
            if dist > 0.42:
                continue

            full_bbox = [
                int(round(sx / scale)),
                int(round(sy / scale)),
                max(3, int(round(sbw / scale))),
                max(3, int(round(sbh / scale))),
            ]

            # Require strong histogram match; only require axis-aligned template
            # correlation when color/brightness alone is not strongly discriminative.
            patch_score = 1.0 - dist
            strong_color_match = dist <= 0.30 and self.fg_bg_sep >= 0.50
            if (
                not strong_color_match
                and self.ref_patch is not None
                and self.ref_patch_std >= 8.0
            ):
                fx, fy, fbw, fbh = full_bbox
                fx1 = min(w, fx + fbw)
                fy1 = min(h, fy + fbh)
                if fx1 > fx and fy1 > fy:
                    crop = cv2.resize(
                        gray[fy:fy1, fx:fx1], (24, 24), interpolation=cv2.INTER_AREA
                    )
                    if float(np.std(crop)) < 4.0:
                        continue
                    corr = float(
                        cv2.matchTemplate(crop, self.ref_patch, cv2.TM_CCOEFF_NORMED)[0, 0]
                    )
                    if corr < 0.40:
                        continue
                    patch_score += corr

            if patch_score > best_score:
                best_score = patch_score
                best_bbox = full_bbox

        if best_bbox is None:
            return False

        return self.initialize(frame, best_bbox, timestamp)

    def _stabilize_angle(self, angle_deg):
        if angle_deg is None:
            return None
        rad = np.radians(angle_deg)
        axis = np.array([np.cos(rad), np.sin(rad)], dtype=np.float64)
        if self.prev_axis is not None and float(np.dot(axis, self.prev_axis)) < 0.0:
            axis = -axis
            angle_deg = float(np.degrees(np.arctan2(axis[1], axis[0])))
        self.prev_axis = axis
        return round(float(angle_deg), 2)

    def process_frame(self, frame, timestamp, description):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Expose the recovery state for one frame before normal tracking.
        if self.status == "REACQUIRING":
            geometry = self._geometry(self.prev_mask, frame.shape[:2])
            geometry["orientation_deg"] = self._stabilize_angle(
                geometry["orientation_deg"]
            )
            geometry.update({
                "status": "REACQUIRING",
                "displacement_px": None,
                "velocity_px_s": None,
                "description": description,
            })
            self.status = "TRACKING"
            self.reacquiring = False
            return geometry, self.prev_mask

        if self.status == "LOST":
            if self.auto_reacquire and self._try_local_reacquire(frame, gray, timestamp):
                geometry = self._geometry(self.prev_mask, frame.shape[:2])
                geometry["orientation_deg"] = self._stabilize_angle(
                    geometry["orientation_deg"]
                )
                geometry.update({
                    "status": "REACQUIRING",
                    "displacement_px": None,
                    "velocity_px_s": None,
                    "description": description,
                })
                self.status = "TRACKING"
                self.reacquiring = False
                return geometry, self.prev_mask
            return self._lost_result(frame, timestamp, description)

        if self.prev_gray is None or self.prev_mask is None:
            return self._lost_result(frame, timestamp, description)

        prior_mask = self._motion_prior(frame, gray)
        if prior_mask is None:
            return self._lost_result(frame, timestamp, description)

        mask = self._refine_mask_with_appearance(frame, prior_mask)
        area = int(cv2.countNonZero(mask))
        if area < self.min_area:
            return self._lost_result(frame, timestamp, description)

        if self.ref_area > 0 and (area < 0.20 * self.ref_area or area > 3.0 * self.ref_area):
            return self._lost_result(frame, timestamp, description)

        if not self._verify_presence(frame, gray, mask):
            return self._lost_result(frame, timestamp, description)

        h, w = gray.shape
        geometry = self._geometry(mask, (h, w))
        geometry["orientation_deg"] = self._stabilize_angle(
            geometry["orientation_deg"]
        )
        centroid = geometry["centroid_px"]

        if self.prev_centroid is not None:
            displacement = float(
                np.linalg.norm(np.array(centroid) - np.array(self.prev_centroid))
            )
            if displacement > max(120.0, 0.35 * max(w, h)):
                return self._lost_result(frame, timestamp, description)
        else:
            displacement = None

        dt = timestamp - self.prev_timestamp if self.prev_timestamp is not None else 0.0
        velocity = displacement / dt if displacement is not None and dt > 0 else None

        self.prev_gray = gray
        self.prev_mask = mask
        self.prev_points = self._extract_features(gray, mask)
        self.prev_timestamp = timestamp
        self.prev_centroid = centroid
        self.prev_bbox = geometry["bbox"]
        self.status = "TRACKING"

        if self.ref_area > 0:
            self.ref_area = int(round(0.95 * self.ref_area + 0.05 * area))

        geometry.update({
            "status": "TRACKING",
            "displacement_px": round(displacement, 2) if displacement is not None else None,
            "velocity_px_s": round(velocity, 2) if velocity is not None else None,
            "description": description,
        })
        return geometry, mask
