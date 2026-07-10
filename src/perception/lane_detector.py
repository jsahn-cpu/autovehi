from dataclasses import dataclass

import cv2
import numpy as np

from config.sensor_params import (
    LANE_ROI_TOP_RATIO,
    LANE_TARGET_Y_RATIO,
    RIGHT_LINE_OFFSET_PX,
    RIGHT_LINE_MIN_X_RATIO,
    RIGHT_LINE_MAX_X_RATIO,
    RIGHT_LINE_MIN_MARGIN_PX,
    LANE_CANNY_LOW,
    LANE_CANNY_HIGH,
    LANE_HOUGH_THRESHOLD,
    LANE_HOUGH_MIN_LINE_LENGTH,
    LANE_HOUGH_MAX_LINE_GAP,
    LANE_CLUSTER_X_GAP_PX,
    LANE_MIN_RIGHT_TARGET_X_RATIO,
    LANE_MIN_CLUSTER_SEGMENTS,
    LANE_MIN_CLUSTER_LENGTH_PX,
    LANE_MAX_JUMP_PX,
    LANE_LOST_RESET_COUNT,
    LANE_DASHED_VISUALIZE,
    LANE_DASHED_MIN_RIGHT_DISTANCE_PX,
    LANE_DASHED_MAX_RIGHT_DISTANCE_PX,
    LANE_DASHED_MIN_CLUSTER_LENGTH_PX,
)


@dataclass
class LaneMeasurement:
    detected: bool
    e_y: float
    e_theta: float
    confidence: float
    target_point: tuple
    right_line_point: tuple
    right_margin_px: float
    debug_image: object
    mask: object


class RightSolidLineDetector:
    """
    Right solid line detector.

    Main control reference:
        - selected right solid line only

    Debug visualization:
        - yellow: raw Hough candidate segments
        - cyan: inner dashed lane candidates
        - red: selected right solid line
        - green: target driving line
        - blue: image center line
        - orange: right safety margin threshold
        - gray: ROI and cluster points

    Algorithm:
        1. HSV white mask
        2. Canny edge
        3. Trapezoid ROI
        4. HoughLinesP
        5. Convert Hough segments to x = f(y)
        6. Cluster segments by x position at target_y
        7. Select right-side continuous cluster
        8. Apply tracking memory to prevent jumping to inner dashed line
        9. Fit quadratic curve x = q*y^2 + a*y + b
       10. Generate target curve offset from right solid line
       11. Visualize inner dashed lane candidates
    """

    def __init__(self):
        self.roi_top_ratio = float(LANE_ROI_TOP_RATIO)
        self.target_y_ratio = float(LANE_TARGET_Y_RATIO)

        self.right_line_offset_px = float(RIGHT_LINE_OFFSET_PX)
        self.right_line_min_x_ratio = float(RIGHT_LINE_MIN_X_RATIO)
        self.right_line_max_x_ratio = float(RIGHT_LINE_MAX_X_RATIO)
        self.right_line_min_margin_px = float(RIGHT_LINE_MIN_MARGIN_PX)

        self.canny_low = int(LANE_CANNY_LOW)
        self.canny_high = int(LANE_CANNY_HIGH)
        self.hough_threshold = int(LANE_HOUGH_THRESHOLD)
        self.hough_min_line_length = int(LANE_HOUGH_MIN_LINE_LENGTH)
        self.hough_max_line_gap = int(LANE_HOUGH_MAX_LINE_GAP)

        self.cluster_x_gap_px = float(LANE_CLUSTER_X_GAP_PX)
        self.min_right_target_x_ratio = float(LANE_MIN_RIGHT_TARGET_X_RATIO)
        self.min_cluster_segments = int(LANE_MIN_CLUSTER_SEGMENTS)
        self.min_cluster_length_px = float(LANE_MIN_CLUSTER_LENGTH_PX)

        self.max_lane_jump_px = float(LANE_MAX_JUMP_PX)
        self.lost_reset_count = int(LANE_LOST_RESET_COUNT)

        self.dashed_visualize = bool(LANE_DASHED_VISUALIZE)
        self.dashed_min_right_distance_px = float(
            LANE_DASHED_MIN_RIGHT_DISTANCE_PX
        )
        self.dashed_max_right_distance_px = float(
            LANE_DASHED_MAX_RIGHT_DISTANCE_PX
        )
        self.dashed_min_cluster_length_px = float(
            LANE_DASHED_MIN_CLUSTER_LENGTH_PX
        )

        self.prev_right_x = None
        self.prev_detected_count = 0
        self.lost_count = 0

    def reset(self):
        self.prev_right_x = None
        self.prev_detected_count = 0
        self.lost_count = 0

    def detect(self, frame):
        height, width = frame.shape[:2]

        target_y = int(height * self.target_y_ratio)
        center_x = width / 2.0

        white_mask = self._make_white_mask(frame)
        edges = self._make_edges(frame)

        lane_edges = cv2.bitwise_and(edges, white_mask)
        lane_edges = self._apply_roi(lane_edges)

        raw_lines = cv2.HoughLinesP(
            lane_edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=self.hough_threshold,
            minLineLength=self.hough_min_line_length,
            maxLineGap=self.hough_max_line_gap,
        )

        debug = frame.copy()
        debug = self._draw_roi(debug)

        if raw_lines is None:
            return self._make_not_detected(debug, lane_edges)

        segments = self._extract_segments(
            raw_lines=raw_lines,
            width=width,
            height=height,
            target_y=target_y,
        )

        if len(segments) == 0:
            return self._make_not_detected(debug, lane_edges)

        clusters = self._cluster_segments(segments)

        if len(clusters) == 0:
            return self._make_not_detected(debug, lane_edges)

        right_cluster = self._select_right_solid_cluster(
            clusters=clusters,
            width=width,
            height=height,
            center_x=center_x,
        )

        if right_cluster is None:
            debug = self._draw_segments_and_clusters(
                debug=debug,
                segments=segments,
                clusters=clusters,
                selected_cluster=None,
                dashed_clusters=[],
                target_y=target_y,
            )

            return self._make_not_detected(debug, lane_edges)

        q, a, b = self._fit_cluster_curve(right_cluster)

        right_x = self._curve_x(q, a, b, target_y)
        target_x = right_x - self.right_line_offset_px

        local_dx_dy = self._curve_dx_dy(q, a, target_y)

        e_y = (target_x - center_x) / (width / 2.0)
        e_theta = np.arctan(local_dx_dy)

        right_margin_px = right_x - center_x
        confidence = self._cluster_confidence(right_cluster, width, height)

        self.prev_right_x = float(right_x)
        self.prev_detected_count += 1
        self.lost_count = 0

        target_point = (float(target_x), float(target_y))
        right_line_point = (float(right_x), float(target_y))

        dashed_clusters = self._select_inner_dashed_clusters(
            clusters=clusters,
            selected_right_cluster=right_cluster,
            width=width,
        )

        debug = self._draw_segments_and_clusters(
            debug=debug,
            segments=segments,
            clusters=clusters,
            selected_cluster=right_cluster,
            dashed_clusters=dashed_clusters,
            target_y=target_y,
        )

        debug = self._draw_final_curves(
            debug=debug,
            q=q,
            a=a,
            b=b,
            target_y=target_y,
            center_x=center_x,
            confidence=confidence,
            e_y=e_y,
            e_theta=e_theta,
        )

        return LaneMeasurement(
            detected=True,
            e_y=float(e_y),
            e_theta=float(e_theta),
            confidence=float(confidence),
            target_point=target_point,
            right_line_point=right_line_point,
            right_margin_px=float(right_margin_px),
            debug_image=debug,
            mask=lane_edges,
        )

    def _make_white_mask(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower_white = np.array([0, 0, 145], dtype=np.uint8)
        upper_white = np.array([180, 100, 255], dtype=np.uint8)

        mask = cv2.inRange(hsv, lower_white, upper_white)

        kernel_close = np.ones((5, 5), np.uint8)
        kernel_open = np.ones((3, 3), np.uint8)

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

        return mask

    def _make_edges(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        edges = cv2.Canny(
            blur,
            threshold1=self.canny_low,
            threshold2=self.canny_high,
        )

        return edges

    def _apply_roi(self, image):
        height, width = image.shape[:2]

        roi_mask = np.zeros_like(image)
        y_top = int(height * self.roi_top_ratio)

        polygon = np.array(
            [
                [
                    (int(width * 0.04), height),
                    (int(width * 0.96), height),
                    (int(width * 0.64), y_top),
                    (int(width * 0.36), y_top),
                ]
            ],
            dtype=np.int32,
        )

        cv2.fillPoly(roi_mask, polygon, 255)

        return cv2.bitwise_and(image, roi_mask)

    def _extract_segments(self, raw_lines, width, height, target_y):
        segments = []

        x_min = width * self.right_line_min_x_ratio
        x_max = width * self.right_line_max_x_ratio
        y_top = height * self.roi_top_ratio

        for raw in raw_lines:
            x1, y1, x2, y2 = raw[0]

            dx = float(x2 - x1)
            dy = float(y2 - y1)

            length = float(np.hypot(dx, dy))

            if length < self.hough_min_line_length:
                continue

            if abs(dy) < 2.0:
                continue

            line_a = dx / dy
            line_b = float(x1) - line_a * float(y1)

            x_at_target = line_a * float(target_y) + line_b

            if x_at_target < x_min or x_at_target > x_max:
                continue

            mid_x = (float(x1) + float(x2)) / 2.0
            mid_y = (float(y1) + float(y2)) / 2.0

            if mid_y < y_top:
                continue

            if abs(line_a) > 2.5:
                continue

            segment = {
                "line": (int(x1), int(y1), int(x2), int(y2)),
                "a": float(line_a),
                "b": float(line_b),
                "x_at_target": float(x_at_target),
                "length": float(length),
                "mid_x": float(mid_x),
                "mid_y": float(mid_y),
                "y_min": float(min(y1, y2)),
                "y_max": float(max(y1, y2)),
            }

            segments.append(segment)

        return segments

    def _cluster_segments(self, segments):
        if len(segments) == 0:
            return []

        sorted_segments = sorted(
            segments,
            key=lambda item: item["x_at_target"],
        )

        clusters = []

        for segment in sorted_segments:
            placed = False

            for cluster in clusters:
                cluster_x = self._cluster_x_at_target(cluster)

                if abs(segment["x_at_target"] - cluster_x) <= self.cluster_x_gap_px:
                    cluster.append(segment)
                    placed = True
                    break

            if not placed:
                clusters.append([segment])

        return clusters

    def _cluster_x_at_target(self, cluster):
        weights = np.array([seg["length"] for seg in cluster], dtype=float)
        values = np.array([seg["x_at_target"] for seg in cluster], dtype=float)

        if weights.sum() <= 1e-6:
            return float(values.mean())

        return float(np.average(values, weights=weights))

    def _select_right_solid_cluster(self, clusters, width, height, center_x):
        scored = []

        min_right_x = width * self.min_right_target_x_ratio

        for cluster in clusters:
            if len(cluster) < self.min_cluster_segments:
                continue

            total_length = sum(seg["length"] for seg in cluster)

            if total_length < self.min_cluster_length_px:
                continue

            x_at_target = self._cluster_x_at_target(cluster)

            if x_at_target < min_right_x:
                continue

            q, a, b = self._fit_cluster_curve(cluster)

            continuity = self._cluster_vertical_coverage(cluster, height)
            rightness = min(1.0, x_at_target / float(width))
            length_score = min(1.0, total_length / 450.0)
            continuity_score = min(1.0, continuity / 0.45)

            if x_at_target > width * 0.86:
                rightness *= 0.45

            score = (
                0.40 * continuity_score
                + 0.35 * length_score
                + 0.25 * rightness
            )

            if self.prev_right_x is not None and self.lost_count < 5:
                jump = abs(x_at_target - self.prev_right_x)

                if jump > self.max_lane_jump_px:
                    score *= 0.20
                else:
                    tracking_score = 1.0 - min(
                        1.0,
                        jump / self.max_lane_jump_px,
                    )
                    score += 0.35 * tracking_score

            scored.append(
                {
                    "cluster": cluster,
                    "score": float(score),
                    "x_at_target": float(x_at_target),
                    "continuity": float(continuity),
                    "total_length": float(total_length),
                    "q": float(q),
                    "a": float(a),
                    "b": float(b),
                }
            )

        if len(scored) == 0:
            return None

        best = max(scored, key=lambda item: item["score"])

        return best["cluster"]

    def _select_inner_dashed_clusters(self, clusters, selected_right_cluster, width):
        if not self.dashed_visualize:
            return []

        if selected_right_cluster is None:
            return []

        right_x = self._cluster_x_at_target(selected_right_cluster)

        dashed_clusters = []

        for cluster in clusters:
            if cluster is selected_right_cluster:
                continue

            cluster_x = self._cluster_x_at_target(cluster)
            distance_from_right = right_x - cluster_x

            if distance_from_right < self.dashed_min_right_distance_px:
                continue

            if distance_from_right > self.dashed_max_right_distance_px:
                continue

            total_length = sum(seg["length"] for seg in cluster)

            if total_length < self.dashed_min_cluster_length_px:
                continue

            if cluster_x < width * 0.05:
                continue

            dashed_clusters.append(cluster)

        return dashed_clusters

    def _fit_cluster_line(self, cluster):
        xs = []
        ys = []
        weights = []

        for seg in cluster:
            x1, y1, x2, y2 = seg["line"]

            xs.extend([x1, x2])
            ys.extend([y1, y2])
            weights.extend([seg["length"], seg["length"]])

        xs = np.array(xs, dtype=float)
        ys = np.array(ys, dtype=float)
        weights = np.array(weights, dtype=float)

        if len(xs) < 2:
            return 0.0, 0.0

        try:
            coeff = np.polyfit(ys, xs, deg=1, w=weights)
            line_a = float(coeff[0])
            line_b = float(coeff[1])
        except Exception:
            line_a = 0.0
            line_b = float(xs.mean())

        return line_a, line_b

    def _fit_cluster_curve(self, cluster):
        xs = []
        ys = []
        weights = []

        for seg in cluster:
            x1, y1, x2, y2 = seg["line"]

            xs.extend([x1, x2])
            ys.extend([y1, y2])
            weights.extend([seg["length"], seg["length"]])

        xs = np.array(xs, dtype=float)
        ys = np.array(ys, dtype=float)
        weights = np.array(weights, dtype=float)

        if len(xs) < 5:
            line_a, line_b = self._fit_cluster_line(cluster)
            return 0.0, line_a, line_b

        try:
            coeff = np.polyfit(ys, xs, deg=2, w=weights)
            q = float(coeff[0])
            a = float(coeff[1])
            b = float(coeff[2])
        except Exception:
            line_a, line_b = self._fit_cluster_line(cluster)
            q = 0.0
            a = line_a
            b = line_b

        return q, a, b

    def _curve_x(self, q, a, b, y):
        return q * y * y + a * y + b

    def _curve_dx_dy(self, q, a, y):
        return 2.0 * q * y + a

    def _cluster_vertical_coverage(self, cluster, height):
        y_top = int(height * self.roi_top_ratio)
        y_bottom = height

        total_span = max(1.0, float(y_bottom - y_top))

        y_min = min(seg["y_min"] for seg in cluster)
        y_max = max(seg["y_max"] for seg in cluster)

        coverage = (y_max - y_min) / total_span

        return max(0.0, min(1.0, float(coverage)))

    def _cluster_confidence(self, cluster, width, height):
        total_length = sum(seg["length"] for seg in cluster)
        continuity = self._cluster_vertical_coverage(cluster, height)
        x_at_target = self._cluster_x_at_target(cluster)

        length_score = min(1.0, total_length / 450.0)
        continuity_score = min(1.0, continuity / 0.45)
        rightness_score = min(1.0, x_at_target / float(width))

        confidence = (
            0.40 * continuity_score
            + 0.35 * length_score
            + 0.25 * rightness_score
        )

        if self.prev_right_x is not None:
            jump = abs(x_at_target - self.prev_right_x)

            if jump <= self.max_lane_jump_px:
                tracking_score = 1.0 - min(
                    1.0,
                    jump / self.max_lane_jump_px,
                )
                confidence = 0.75 * confidence + 0.25 * tracking_score
            else:
                confidence *= 0.75

        return max(0.0, min(1.0, float(confidence)))

    def _draw_roi(self, debug):
        height, width = debug.shape[:2]
        y_top = int(height * self.roi_top_ratio)

        polygon = np.array(
            [
                [
                    (int(width * 0.04), height),
                    (int(width * 0.96), height),
                    (int(width * 0.64), y_top),
                    (int(width * 0.36), y_top),
                ]
            ],
            dtype=np.int32,
        )

        cv2.polylines(debug, polygon, True, (80, 80, 80), 2)

        x_min = int(width * self.right_line_min_x_ratio)
        x_max = int(width * self.right_line_max_x_ratio)

        cv2.line(debug, (x_min, y_top), (x_min, height), (80, 80, 255), 1)
        cv2.line(debug, (x_max, y_top), (x_max, height), (80, 80, 255), 1)

        return debug

    def _draw_segments_and_clusters(
        self,
        debug,
        segments,
        clusters,
        selected_cluster,
        dashed_clusters,
        target_y,
    ):
        dashed_cluster_ids = set(id(cluster) for cluster in dashed_clusters)

        # Raw candidate Hough segments: yellow
        for seg in segments:
            x1, y1, x2, y2 = seg["line"]
            cv2.line(debug, (x1, y1), (x2, y2), (0, 255, 255), 2)

        # Inner dashed lane candidates: cyan
        for cluster in dashed_clusters:
            for seg in cluster:
                x1, y1, x2, y2 = seg["line"]
                cv2.line(debug, (x1, y1), (x2, y2), (255, 255, 0), 4)

        # Cluster representative positions at target_y
        for cluster in clusters:
            x = int(self._cluster_x_at_target(cluster))
            color = (180, 180, 180)

            if id(cluster) in dashed_cluster_ids:
                color = (255, 255, 0)

            if selected_cluster is not None and cluster is selected_cluster:
                color = (0, 0, 255)

            cv2.circle(debug, (x, int(target_y)), 5, color, -1)

        if len(dashed_clusters) > 0:
            cv2.putText(
                debug,
                f"Inner dashed candidates: {len(dashed_clusters)}",
                (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
            )
        else:
            cv2.putText(
                debug,
                "Inner dashed candidates: 0",
                (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (180, 180, 180),
                2,
            )

        return debug

    def _draw_final_curves(
        self,
        debug,
        q,
        a,
        b,
        target_y,
        center_x,
        confidence,
        e_y,
        e_theta,
    ):
        height, width = debug.shape[:2]

        y_bottom = height
        y_top = int(height * self.roi_top_ratio)

        ys = np.linspace(y_top, y_bottom, 30)

        right_points = []
        target_points = []

        for y in ys:
            x_right = self._curve_x(q, a, b, y)
            x_target = x_right - self.right_line_offset_px

            if 0 <= x_right < width:
                right_points.append((int(x_right), int(y)))

            if 0 <= x_target < width:
                target_points.append((int(x_target), int(y)))

        if len(right_points) >= 2:
            cv2.polylines(
                debug,
                [np.array(right_points, dtype=np.int32)],
                False,
                (0, 0, 255),
                4,
            )

        if len(target_points) >= 2:
            cv2.polylines(
                debug,
                [np.array(target_points, dtype=np.int32)],
                False,
                (0, 255, 0),
                4,
            )

        # Image center: blue
        cv2.line(
            debug,
            (int(center_x), y_top),
            (int(center_x), height),
            (255, 0, 0),
            3,
        )

        # Right margin threshold: orange
        margin_x = int(center_x + self.right_line_min_margin_px)

        cv2.line(
            debug,
            (margin_x, y_top),
            (margin_x, height),
            (0, 165, 255),
            2,
        )

        right_x = self._curve_x(q, a, b, target_y)
        target_x = right_x - self.right_line_offset_px

        if 0 <= right_x < width:
            cv2.circle(
                debug,
                (int(right_x), int(target_y)),
                7,
                (0, 0, 255),
                -1,
            )

        if 0 <= target_x < width:
            cv2.circle(
                debug,
                (int(target_x), int(target_y)),
                7,
                (0, 255, 0),
                -1,
            )

        cv2.putText(
            debug,
            "Right solid line: DETECTED",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            debug,
            f"e_y={e_y:+.3f}, e_theta={e_theta:+.3f} rad",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            debug,
            f"right_margin={right_x - center_x:.1f}px, conf={confidence:.2f}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (255, 255, 255),
            2,
        )

        if self.prev_right_x is not None:
            cv2.putText(
                debug,
                f"tracking prev_x={self.prev_right_x:.1f}, lost={self.lost_count}",
                (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

        return debug

    def _make_not_detected(self, debug, mask):
        self.lost_count += 1

        if self.lost_count > self.lost_reset_count:
            self.prev_right_x = None
            self.prev_detected_count = 0

        cv2.putText(
            debug,
            "Right solid line: NOT DETECTED",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 255),
            2,
        )

        cv2.putText(
            debug,
            f"tracking lost={self.lost_count}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (255, 255, 255),
            2,
        )

        return LaneMeasurement(
            detected=False,
            e_y=0.0,
            e_theta=0.0,
            confidence=0.0,
            target_point=(-1.0, -1.0),
            right_line_point=(-1.0, -1.0),
            right_margin_px=9999.0,
            debug_image=debug,
            mask=mask,
        )