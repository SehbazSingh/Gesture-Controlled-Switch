from typing import List, Tuple

# MediaPipe hand landmark indices
# https://google.github.io/mediapipe/solutions/hands.html
# TIP indices: Thumb(4), Index(8), Middle(12), Ring(16), Pinky(20)
TIP_IDS = [4, 8, 12, 16, 20]
PIP_IDS = [3, 6, 10, 14, 18]  # For thumb use 3 for rough rule

Point = Tuple[float, float]


def _is_thumb_extended(lm: List[Point]) -> bool:
    # Heuristic: thumb tip further from wrist horizontally compared to IP joint
    # Works reasonably for a frontal palm with upright orientation.
    wrist_x = lm[0][0]
    tip_x = lm[4][0]
    joint_x = lm[3][0]
    # If right hand vs left hand flips sign; use absolute distance from wrist
    return abs(tip_x - wrist_x) > abs(joint_x - wrist_x)


def _is_finger_extended(lm: List[Point], tip_id: int, pip_id: int) -> bool:
    # Finger considered extended if tip is above (smaller y) than PIP joint.
    tip_y = lm[tip_id][1]
    pip_y = lm[pip_id][1]
    return tip_y < pip_y


def classify_open_or_closed(landmarks: List[Point]) -> str:
    """Classify gesture as 'OPEN' or 'CLOSED' using 2D normalized landmarks.

    landmarks: list of (x, y) for indices 0..20 in normalized image coords.
    Returns: 'OPEN' or 'CLOSED'
    """
    if len(landmarks) < 21:
        return "CLOSED"

    fingers = []
    # Thumb
    fingers.append(_is_thumb_extended(landmarks))
    # Index..Pinky
    for tip, pip in zip(TIP_IDS[1:], PIP_IDS[1:]):
        fingers.append(_is_finger_extended(landmarks, tip, pip))

    extended_count = sum(1 for f in fingers if f)
    # All (or >=4) extended => OPEN; <=1 extended => CLOSED; otherwise leave as previous
    if extended_count >= 4:
        return "OPEN"
    if extended_count <= 1:
        return "CLOSED"
    # Ambiguous: choose CLOSED by default to avoid unwanted ONs
    return "CLOSED"
