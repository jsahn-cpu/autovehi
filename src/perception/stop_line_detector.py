from dataclasses import dataclass

import cv2
import numpy as np

from config.sensor_params import (
    STOP_LINE_ROI_TOP_RATIO,
    STOP_LINE_ROI_BOTTOM_RATIO,
    STOP_LINE_MIN_WIDTH_RATIO,
    STOP_LINE_MIN_AREA,
    STOP_LINE_MIN_ASPECT_RATIO,
)


@dataclass
class StopLineResult:
    detected: bool
    confidence: float
    center: tuple
    bbox: tuple
    area: float
    mask: object


class StopLineDetector:
    """
    Stop line detector using camera image.

    Purpose:
        Detect a white horizontal stop line near the lower part of the image.

    Output:
        detected=True means the vehicle is close enough to the stop line.
    """

    def __init__(
        self,
        roi_top_ratio=STOP_LINE_ROI_TOP_RATIO,
        roi_bottom_ratio=STOP_LINE_ROI_BOTTOM_RATIO,
        min_width_ratio=STOP_LINE_MIN_WIDTH_RATIO,
        min_area=STOP_LINE_MIN_AREA,
        min_aspect_ratio=STOP_LINE_MIN_ASPECT_RATIO,
    ):
        self.roi_top_ratio = float(roi_top_ratio)
        self.roi_bottom_ratio = float(roi_bottom_ratio)
        self.min_width_ratio = float(min_width_ratio)
        self.min_area = float(min_area)
        self.min_aspect_ratio = float(min_aspect_ratio)

    def detect(self, frame):
        height, width = frame.shape[:2]

        roi_top = int(height * self.roi_top_ratio)
        roi_bottom = int(height * self.roi_bottom_ratio)

        if roi_top < 0:
            roi_top = 0

        if roi_bottom > height:
            roi_bottom = height

        roi = frame[roi_top:roi_bottom, :]

        mask_roi = self._make_white_mask(roi)

        kernel_close = np.ones((9, 9), np.uint8)
        kernel_open = np.ones((5, 5), np.uint8)

        mask_roi = cv2.morphologyEx(mask_roi, cv2.MORPH_CLOSE, kernel_close)
        mask_roi = cv2.morphologyEx(mask_roi, cv2.MORPH_OPEN, kernel_open)

        full_mask = np.zeros((height, width), dtype=np.uint8)
        full_mask[roi_top:roi_bottom, :] = mask_roi

        contours, _ = cv2.findContours(
            mask_roi,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        best_candidate = None

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < self.min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            if h <= 0:
                continue

            aspect_ratio = float(w) / float(h)

            if aspect_ratio < self.min_aspect_ratio:
                continue

            if w < width * self.min_width_ratio:
                continue

            global_x = x
            global_y = y + roi_top

            candidate = self._make_candidate(
                x=global_x,
                y=global_y,
                w=w,
                h=h,
                area=area,
                frame_width=width,
            )

            if best_candidate is None:
                best_candidate = candidate
            elif candidate["score"] > best_candidate["score"]:
                best_candidate = candidate

        if best_candidate is None:
            return StopLineResult(
                detected=False,
                confidence=0.0,
                center=(-1, -1),
                bbox=(-1, -1, 0, 0),
                area=0.0,
                mask=full_mask,
            )

        confidence = max(0.0, min(1.0, best_candidate["score"]))

        return StopLineResult(
            detected=True,
            confidence=float(confidence),
            center=best_candidate["center"],
            bbox=best_candidate["bbox"],
            area=float(best_candidate["area"]),
            mask=full_mask,
        )

    def draw_debug(self, frame, result):
        debug = frame.copy()

        if not result.detected:
            cv2.putText(
                debug,
                "Stop line: none",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (200, 200, 200),
                2,
            )
            return debug

        x, y, w, h = result.bbox
        cx, cy = result.center

        cv2.rectangle(
            debug,
            (int(x), int(y)),
            (int(x + w), int(y + h)),
            (255, 0, 255),
            3,
        )

        cv2.circle(
            debug,
            (int(cx), int(cy)),
            6,
            (255, 0, 255),
            -1,
        )

        cv2.putText(
            debug,
            f"Stop line: detected conf={result.confidence:.2f}",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 0, 255),
            2,
        )

        return debug

    def _make_white_mask(self, roi):
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        white_lower = np.array([0, 0, 145])
        white_upper = np.array([180, 95, 255])

        mask = cv2.inRange(hsv, white_lower, white_upper)

        return mask

    def _make_candidate(self, x, y, w, h, area, frame_width):
        width_score = min(1.0, float(w) / max(1.0, frame_width * 0.65))
        area_score = min(1.0, float(area) / 6000.0)
        aspect_score = min(1.0, (float(w) / max(1.0, float(h))) / 12.0)

        score = 0.45 * width_score + 0.35 * area_score + 0.20 * aspect_score

        center = (
            float(x + w / 2.0),
            float(y + h / 2.0),
        )

        return {
            "bbox": (int(x), int(y), int(w), int(h)),
            "center": center,
            "area": float(area),
            "score": float(score),
        }