"""Finds hands in a webcam frame and works out which fingers are raised."""
from dataclasses import dataclass

import cv2
import mediapipe as mp

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
FINGER_TIPS = (4, 8, 12, 16, 20)   # MediaPipe landmark numbers


@dataclass
class Hand:
    label: str          # "Left" or "Right"
    raised: list        # five booleans, thumb to pinky
    tips: list          # five (x, y) fingertip positions, 0 to 1


def is_finger_up(landmarks, tip, label):
    """A finger is up when its tip is past the joint two landmarks below it."""
    joint = tip - 2
    if tip == FINGER_TIPS[0]:
        # The thumb opens sideways, in opposite directions on each hand.
        if label == "Right":
            return landmarks[tip].x < landmarks[joint].x
        return landmarks[tip].x > landmarks[joint].x
    return landmarks[tip].y < landmarks[joint].y   # y grows downwards


def assign_labels(labels):
    """Make sure two hands never share a label, even if MediaPipe says so."""
    fixed = []
    for label in labels:
        if label in fixed:
            label = "Left" if label == "Right" else "Right"
        fixed.append(label)
    return fixed


class HandTracker:
    def __init__(self, max_hands=2):
        self._hands = mp.solutions.hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )

    def find(self, frame):
        """Return the hands in a mirrored BGR frame and draw them on it."""
        results = self._hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not results.multi_hand_landmarks:
            return []

        labels = assign_labels(
            [h.classification[0].label for h in results.multi_handedness]
        )
        hands = []
        for label, found in zip(labels, results.multi_hand_landmarks):
            mp.solutions.drawing_utils.draw_landmarks(
                frame, found, mp.solutions.hands.HAND_CONNECTIONS
            )
            points = found.landmark
            hands.append(Hand(
                label=label,
                raised=[is_finger_up(points, tip, label) for tip in FINGER_TIPS],
                tips=[(points[tip].x, points[tip].y) for tip in FINGER_TIPS],
            ))
        return hands

    def close(self):
        self._hands.close()
