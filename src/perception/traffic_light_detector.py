from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class TrafficLightResult:
    detected: bool
    state: str
    confidence: float
    center: tuple
    radius: float
    area: float


class TrafficLightDetector:
    """
    Red/green traffic light detector.

    This detector gives priority to circular blobs, not only the largest area.

    Output state:
        red
        green
        unknown
    """

    def __init__(
        self,
        min_area=120,
        min_circularity=0.45,
        roi_top_ratio=0.0,
        roi_bottom_ratio=0.65,
    ):
        self.min_area = float(min_area)
        self.min_circularity = float(min_circularity)
        self.roi_top_ratio = float(roi_top_ratio)
        self.roi_bottom_ratio = float(roi_bottom_ratio)

    def detect(self, frame):
        height, width = frame.shape[:2]

        roi_top = int(height * self.roi_top_ratio)
        roi_bottom = int(height * self.roi_bottom_ratio)

        roi = frame[roi_top:roi_bottom, :]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        red_mask_1 = cv2.inRange(
            hsv,
            np.array([0, 90, 80]),
            np.array([10, 255, 255]),
        )

        red_mask_2 = cv2.inRange(
            hsv,
            np.array([170, 90, 80]),
            np.array([180, 255, 255]),
        )

        red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

        green_mask = cv2.inRange(
            hsv,
            np.array([40, 70, 70]),
            np.array([90, 255, 255]),
        )

        red_candidate = self._best_circle_candidate(red_mask, y_offset=roi_top)
        green_candidate = self._best_circle_candidate(green_mask, y_offset=roi_top)

        if red_candidate is None and green_candidate is None:
            return TrafficLightResult(
                detected=False,
                state="unknown",
                confidence=0.0,
                center=(-1, -1),
                radius=0.0,
                area=0.0,
            )

        if red_candidate is not None and green_candidate is None:
            return self._to_result(red_candidate, "red")

        if green_candidate is not None and red_candidate is None:
            return self._to_result(green_candidate, "green")

        # If both are detected, choose the more circle-like and stronger blob.
        red_score = red_candidate["score"]
        green_score = green_candidate["score"]

        if red_score >= green_score:
            return self._to_result(red_candidate, "red")

        return self._to_result(green_candidate, "green")

    def draw_debug(self, frame, result):
        debug = frame.copy()

        if not result.detected:
            cv2.putText(
                debug,
                "Traffic: unknown",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (200, 200, 200),
                2,
            )
            return debug

        if result.state == "red":
            color = (0, 0, 255)
        elif result.state == "green":
            color = (0, 255, 0)
        else:
            color = (200, 200, 200)

        cx, cy = result.center
        radius = int(result.radius)

        cv2.circle(debug, (int(cx), int(cy)), radius, color, 3)

        cv2.putText(
            debug,
            f"Traffic: {result.state} conf={result.confidence:.2f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )

        return debug

    def _best_circle_candidate(self, mask, y_offset):
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        best = None

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < self.min_area:
                continue

            perimeter = cv2.arcLength(contour, True)

            if perimeter < 1e-6:
                continue

            circularity = 4.0 * np.pi * area / (perimeter * perimeter)

            if circularity < self.min_circularity:
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(contour)

            if radius < 3:
                continue

            # Score favors circular objects and reasonable area.
            score = circularity * min(1.0, area / 1000.0)

            candidate = {
                "center": (float(cx), float(cy + y_offset)),
                "radius": float(radius),
                "area": float(area),
                "circularity": float(circularity),
                "score": float(score),
            }

            if best is None or candidate["score"] > best["score"]:
                best = candidate

        return best

    @staticmethod
    def _to_result(candidate, state):
        confidence = max(0.0, min(1.0, candidate["score"]))

        return TrafficLightResult(
            detected=True,
            state=state,
            confidence=confidence,
            center=candidate["center"],
            radius=candidate["radius"],
            area=candidate["area"],
        )