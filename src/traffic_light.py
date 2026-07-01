import cv2
import numpy as np
import math

from config import CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT


# ==============================
# Detection settings
# ==============================

MIN_AREA = 200
MIN_CIRCULARITY = 0.55

# 색 검출 범위
# OpenCV HSV:
# H: 0~180
# S: 0~255
# V: 0~255
RED_LOWER_1 = np.array([0, 100, 100])
RED_UPPER_1 = np.array([10, 255, 255])

RED_LOWER_2 = np.array([170, 100, 100])
RED_UPPER_2 = np.array([180, 255, 255])

GREEN_LOWER = np.array([40, 70, 70])
GREEN_UPPER = np.array([85, 255, 255])


def create_color_masks(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    red_mask_1 = cv2.inRange(hsv, RED_LOWER_1, RED_UPPER_1)
    red_mask_2 = cv2.inRange(hsv, RED_LOWER_2, RED_UPPER_2)
    red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

    green_mask = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)

    return red_mask, green_mask


def clean_mask(mask):
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def get_circularity(contour):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if perimeter <= 0:
        return 0.0

    circularity = 4.0 * math.pi * area / (perimeter * perimeter)

    return circularity


def find_circle_candidates(mask, color_name):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < MIN_AREA:
            continue

        circularity = get_circularity(contour)

        if circularity < MIN_CIRCULARITY:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # 너무 납작하거나 긴 것은 제외
        aspect_ratio = w / h if h > 0 else 0

        if aspect_ratio < 0.5 or aspect_ratio > 2.0:
            continue

        cx = x + w // 2
        cy = y + h // 2

        # 점수:
        # 원형도가 제일 중요하고,
        # 같은 원형도라면 면적이 큰 것을 우선
        score = circularity * 1000.0 + area * 0.01

        candidates.append({
            "color": color_name,
            "contour": contour,
            "area": area,
            "circularity": circularity,
            "box": (x, y, w, h),
            "center": (cx, cy),
            "score": score,
        })

    return candidates


def detect_traffic_light(frame):
    red_mask, green_mask = create_color_masks(frame)

    red_mask = clean_mask(red_mask)
    green_mask = clean_mask(green_mask)

    red_candidates = find_circle_candidates(red_mask, "RED")
    green_candidates = find_circle_candidates(green_mask, "GREEN")

    candidates = red_candidates + green_candidates

    if not candidates:
        return "NONE", None, red_mask, green_mask

    # 면적이 아니라 원형 점수 우선
    best = max(candidates, key=lambda item: item["score"])

    return best["color"], best, red_mask, green_mask


def draw_detection(frame, detected_color, detected_blob):
    result = frame.copy()

    if detected_blob is not None:
        x, y, w, h = detected_blob["box"]
        cx, cy = detected_blob["center"]
        area = detected_blob["area"]
        circularity = detected_blob["circularity"]

        if detected_color == "RED":
            box_color = (0, 0, 255)
        elif detected_color == "GREEN":
            box_color = (0, 255, 0)
        else:
            box_color = (255, 255, 255)

        cv2.rectangle(result, (x, y), (x + w, y + h), box_color, 2)
        cv2.circle(result, (cx, cy), 5, box_color, -1)

        cv2.putText(
            result,
            f"{detected_color} area={area:.0f} circ={circularity:.2f}",
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            box_color,
            2,
        )

    cv2.putText(
        result,
        f"Detected: {detected_color}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        result,
        "RED/GREEN circle priority",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    return result


def main():
    print("Traffic light color detection started.")
    print("Camera index:", CAMERA_INDEX)
    print("Detection target: RED / GREEN only")
    print("Priority: circular object")
    print("Controls:")
    print("q: quit")
    print("m: show/hide masks")

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Camera open failed.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    show_masks = False

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Frame read failed.")
            break

        detected_color, detected_blob, red_mask, green_mask = detect_traffic_light(frame)
        result = draw_detection(frame, detected_color, detected_blob)

        cv2.imshow("Traffic Light Detection", result)

        if show_masks:
            cv2.imshow("Red Mask", red_mask)
            cv2.imshow("Green Mask", green_mask)
        else:
            try:
                cv2.destroyWindow("Red Mask")
                cv2.destroyWindow("Green Mask")
            except cv2.error:
                pass

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("m"):
            show_masks = not show_masks
            print("show_masks:", show_masks)

    cap.release()
    cv2.destroyAllWindows()
    print("Traffic light color detection stopped.")


if __name__ == "__main__":
    main()