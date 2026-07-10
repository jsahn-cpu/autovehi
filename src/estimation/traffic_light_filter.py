from dataclasses import dataclass


@dataclass
class TrafficLightState:
    detected: bool
    state: str
    confidence: float
    raw_state: str
    red_count: int
    green_count: int
    unknown_count: int


class TrafficLightStateEstimator:
    """
    Debounces raw traffic light detections.

    Raw detector output can flicker:
        unknown -> red -> unknown -> red

    This estimator produces a more stable traffic state:
        red
        green
        unknown

    Red is treated conservatively.
    """

    def __init__(
        self,
        red_confirm_count=2,
        green_confirm_count=3,
        unknown_hold_count=5,
        min_confidence=0.20,
    ):
        self.red_confirm_count = int(red_confirm_count)
        self.green_confirm_count = int(green_confirm_count)
        self.unknown_hold_count = int(unknown_hold_count)
        self.min_confidence = float(min_confidence)

        self.red_count = 0
        self.green_count = 0
        self.unknown_count = 0
        self.stable_state = "unknown"
        self.stable_confidence = 0.0

    def reset(self):
        self.red_count = 0
        self.green_count = 0
        self.unknown_count = 0
        self.stable_state = "unknown"
        self.stable_confidence = 0.0

    def update(self, traffic_result):
        if traffic_result is None:
            return self._update_unknown("unknown")

        raw_state = str(traffic_result.state).lower().strip()
        confidence = float(traffic_result.confidence)

        if not traffic_result.detected or confidence < self.min_confidence:
            return self._update_unknown(raw_state)

        if raw_state == "red":
            self.red_count += 1
            self.green_count = 0
            self.unknown_count = 0

            if self.red_count >= self.red_confirm_count:
                self.stable_state = "red"
                self.stable_confidence = confidence

        elif raw_state == "green":
            self.green_count += 1
            self.red_count = 0
            self.unknown_count = 0

            if self.green_count >= self.green_confirm_count:
                self.stable_state = "green"
                self.stable_confidence = confidence

        else:
            return self._update_unknown(raw_state)

        return TrafficLightState(
            detected=self.stable_state != "unknown",
            state=self.stable_state,
            confidence=float(self.stable_confidence),
            raw_state=raw_state,
            red_count=self.red_count,
            green_count=self.green_count,
            unknown_count=self.unknown_count,
        )

    def _update_unknown(self, raw_state):
        self.unknown_count += 1
        self.red_count = 0
        self.green_count = 0

        if self.unknown_count >= self.unknown_hold_count:
            self.stable_state = "unknown"
            self.stable_confidence = 0.0

        return TrafficLightState(
            detected=self.stable_state != "unknown",
            state=self.stable_state,
            confidence=float(self.stable_confidence),
            raw_state=str(raw_state),
            red_count=self.red_count,
            green_count=self.green_count,
            unknown_count=self.unknown_count,
        )