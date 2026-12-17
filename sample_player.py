"""Second mode: each raised finger plays a recorded sound. Run: python sample_player.py"""
import argparse
from pathlib import Path

import cv2
import pygame

from hand_tracker import HandTracker

SOUNDS = Path(__file__).parent / "sounds"
BANKS = {   # one file per finger, thumb to pinky
    "loops": [f"loop_{i}.wav" for i in range(1, 6)],
    "notes": [f"note_{n}.wav" for n in ("C4", "D4", "E4", "F4", "G4")],
}


def raised_fingers(hands):
    """Fingers raised on either hand, as numbers from 0 (thumb) to 4 (pinky)."""
    return {i for hand in hands for i, up in enumerate(hand.raised) if up}


def main():
    parser = argparse.ArgumentParser(description="Trigger recorded sounds with your fingers.")
    parser.add_argument("--bank", choices=BANKS, default="loops")
    parser.add_argument("--camera", type=int, default=0, help="try 1 if the wrong camera opens")
    args = parser.parse_args()

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit("Could not open the webcam. Close other apps using it, or try --camera 1.")

    pygame.mixer.init()
    sounds = [pygame.mixer.Sound(str(SOUNDS / name)) for name in BANKS[args.bank]]
    tracker = HandTracker()
    playing = set()
    print("Raise your fingers to play. Click the video window and press q to quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("The webcam stopped sending video.")
                break
            frame = cv2.flip(frame, 1)
            raised = raised_fingers(tracker.find(frame))
            for finger in raised - playing:
                sounds[finger].play(loops=-1, fade_ms=20)
            for finger in playing - raised:
                sounds[finger].fadeout(120)
            playing = raised
            cv2.imshow("Air Sample Player", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        tracker.close()
        pygame.mixer.quit()


if __name__ == "__main__":
    main()
