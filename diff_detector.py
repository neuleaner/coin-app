"""틀린 그림 차이 검출 모듈입니다."""

import cv2
import numpy as np


def _align_images(image_a, image_b):
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(1500)
    keypoints_a, descriptors_a = orb.detectAndCompute(gray_a, None)
    keypoints_b, descriptors_b = orb.detectAndCompute(gray_b, None)

    if descriptors_a is None or descriptors_b is None:
        return image_b

    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors_a, descriptors_b, k=2)
    good_matches = [
        match
        for match, neighbor in matches
        if match.distance < 0.72 * neighbor.distance
    ]
    if len(good_matches) < 3:
        return image_b

    source = np.float32([keypoints_b[match.trainIdx].pt for match in good_matches])
    destination = np.float32([keypoints_a[match.queryIdx].pt for match in good_matches])
    transform, _ = cv2.estimateAffinePartial2D(
        source,
        destination,
        method=cv2.RANSAC,
        ransacReprojThreshold=2,
    )
    if transform is None:
        return image_b

    return cv2.warpAffine(
        image_b,
        transform,
        (image_a.shape[1], image_a.shape[0]),
        borderMode=cv2.BORDER_REFLECT,
    )


def _merge_boxes(boxes, gap=12):
    merged = []
    for box in sorted(boxes, key=lambda item: item[2] * item[3], reverse=True):
        x_coord, y_coord, width, height = box
        for index, existing in enumerate(merged):
            ex, ey, ew, eh = existing
            if (
                x_coord <= ex + ew + gap
                and x_coord + width + gap >= ex
                and y_coord <= ey + eh + gap
                and y_coord + height + gap >= ey
            ):
                end_x = max(x_coord + width, ex + ew)
                end_y = max(y_coord + height, ey + eh)
                merged[index] = (
                    min(x_coord, ex),
                    min(y_coord, ey),
                    end_x - min(x_coord, ex),
                    end_y - min(y_coord, ey),
                )
                break
        else:
            merged.append(box)
    return merged


def detect_differences(image_a, image_b):
    """두 이미지를 정렬한 뒤 차이 영역을 사각형으로 반환한다."""
    if image_a is None or image_b is None:
        raise ValueError("유효한 두 이미지가 필요합니다.")
    if image_a.shape[:2] != image_b.shape[:2]:
        raise ValueError("두 이미지의 너비와 높이가 같아야 합니다.")

    aligned_b = _align_images(image_a, image_b)
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(aligned_b, cv2.COLOR_BGR2GRAY)

    difference = cv2.absdiff(gray_a, gray_b)
    difference = cv2.GaussianBlur(difference, (3, 3), 0)
    _, binary = cv2.threshold(difference, 5, 255, cv2.THRESH_BINARY)
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), dtype=np.uint8),
        iterations=1,
    )

    _, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    boxes = [
        tuple(int(value) for value in (stat[0], stat[1], stat[2], stat[3]))
        for stat in stats[1:]
        if stat[4] >= 4
    ]

    boxes = _merge_boxes(boxes)
    boxes.sort(key=lambda box: box[2] * box[3], reverse=True)
    return boxes[:5]
