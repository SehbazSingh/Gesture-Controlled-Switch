import cv2
import time
import argparse
from typing import Optional
import math

from gestures import classify_open_or_closed
from switch_controller import SwitchController, ConsoleBackend

try:
    import mediapipe as mp  # type: ignore
except ImportError:
    mp = None  # type: ignore


def create_hands(min_detection_confidence: float, min_tracking_confidence: float):
    if mp is None:
        raise RuntimeError("mediapipe not installed. Run 'pip install -r requirements.txt'.")
    mp_hands = mp.solutions.hands
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ), mp_hands


def draw_overlay(frame, state: str, gesture: str, fps: float):
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
    # Centered big state box
    h, w = frame.shape[:2]
    box_w, box_h = int(w*0.6), int(h*0.25)
    x1 = (w - box_w)//2
    y1 = (h - box_h)//2
    x2 = x1 + box_w
    y2 = y1 + box_h
    color = (0,40,0) if state == 'ON' else (40,0,0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0) if state=='ON' else (0,0,255), 2)
    text = f"{state}"
    font_scale = 2.0
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 4)
    tx = x1 + (box_w - tw)//2
    ty = y1 + (box_h + th)//2 - 10
    cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,255,0) if state=='ON' else (0,0,255), 4)
    # Small gesture indicator
    cv2.putText(frame, f"Gesture: {gesture}", (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)


def parse_args():
    p = argparse.ArgumentParser(description="Gesture controlled contactless switch")
    p.add_argument('--camera', type=int, default=0, help='Camera index')
    p.add_argument('--width', type=int, default=640, help='Capture width')
    p.add_argument('--height', type=int, default=480, help='Capture height')
    p.add_argument('--min-detect', type=float, default=0.5)
    p.add_argument('--min-track', type=float, default=0.5)
    p.add_argument('--stable-frames', type=int, default=5, help='Frames required for stable gesture')
    return p.parse_args()


def main():
    args = parse_args()

    backend = ConsoleBackend()
    controller = SwitchController(backend=backend, stable_required_frames=args.stable_frames)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    hands, mp_hands = create_hands(args.min_detect, args.min_track)
    mp_drawing = mp.solutions.drawing_utils

    prev_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame. Exiting.")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        gesture: Optional[str] = None
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            lm_points = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
            gesture = classify_open_or_closed(lm_points)
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        controller.update_gesture(gesture)

        # FPS calc
        now = time.time()
        dt = now - prev_time
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
        prev_time = now

        draw_overlay(frame, controller.state, gesture if gesture is not None else 'NONE', fps)
        cv2.imshow('Gesture Switch', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):  # ESC or q to quit
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
