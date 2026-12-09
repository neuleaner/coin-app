"""한국 동전 검출 모듈의 초기 진입점입니다."""

import cv2
import numpy as np


COIN_DIAMETERS_MM = {
    "10": 18.0,
    "50": 21.6,
    "100": 24.0,
    "500": 26.5,
}


def _find_circles(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 1.5)
    return cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=60,
        param1=100,
        param2=55,
        minRadius=55,
        maxRadius=130,
    )


def _saturation_at_circle(image, x_coord, y_coord, radius):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (int(x_coord), int(y_coord)), max(int(radius * 0.7), 1), 255, -1)
    pixels = hsv[mask > 0]
    if pixels.size == 0:
        return 0.0
    return float(np.median(pixels[:, 1]))


def _classify_radius(x_coord, y_coord, radius, circles, image):
    radii = sorted((float(candidate[2]) for candidate in circles), reverse=True)
    largest_radius = radii[0]
    second_largest_radius = radii[1] if len(radii) > 1 else 0.0
    has_500_candidate = (
        largest_radius >= 112
        or (largest_radius >= 104 and second_largest_radius < 103)
    )

    circle_data = [
        (
            candidate[0],
            candidate[1],
            candidate[2],
            _saturation_at_circle(image, candidate[0], candidate[1], candidate[2]),
        )
        for candidate in circles
    ]
    high_saturation_radii = [
        candidate_radius for _, _, candidate_radius, saturation in circle_data
        if saturation >= 100
    ]
    has_old10_candidate = any(candidate_radius >= 96 for candidate_radius in high_saturation_radii)

    saturation = _saturation_at_circle(image, x_coord, y_coord, radius)

    if saturation >= 100:
        if radius >= 96:
            return "10"
        if radius < 78:
            return "10"
        if 78 <= radius < 82:
            return "10"
        if 82 <= radius < 96:
            return "50"

    if radius >= 112:
        return "500"
    if radius >= 103:
        if has_500_candidate and radius == largest_radius:
            return "500"
        return "100"
    if radius >= 92:
        if not has_500_candidate and radius < 103:
            return "50"
        if radius < 93:
            return "50"
        if has_500_candidate and has_old10_candidate and radius >= 96:
            return "50"
        return "100"
    if radius >= 82:
        return "50"
    return "10"


def detect_coins(image):
    """현재는 흰 배경에 대해 원 후보와 지름 비율 분류를 시도한다."""
    if image is None or image.ndim != 3:
        raise ValueError("유효한 컬러 이미지가 필요합니다.")

    detected = _find_circles(image)
    if detected is None:
        return {"counts": {"10": 0, "50": 0, "100": 0, "500": 0}, "circles": []}

    circle_candidates = np.round(detected[0], 1).tolist()
    counts = {"10": 0, "50": 0, "100": 0, "500": 0}
    classified_circles = []

    for x_coord, y_coord, radius in circle_candidates:
        denomination = _classify_radius(x_coord, y_coord, radius, circle_candidates, image)
        counts[denomination] += 1
        classified_circles.append({
            "x": int(x_coord),
            "y": int(y_coord),
            "radius": float(radius),
            "denomination": denomination,
        })

    total_won = sum(int(denomination) * count for denomination, count in counts.items())
    return {"counts": counts, "total_won": total_won, "circles": classified_circles}
