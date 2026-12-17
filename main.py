"""Gesture-controlled air synthesizer. Run: python main.py"""
import argparse

import cv2

from hand_tracker import HandTracker
from synth import MAX_ECHO, SAMPLE_RATE, SCALES, WAVEFORMS, Synth, note_name, position_to_freq

WINDOW = "Gesture-Controlled Air Synthesizer"
FINGERS = 5
FONT = cv2.FONT_HERSHEY_SIMPLEX


def play_hands(synth, hands, scale):
    """Update all ten voices from the hands in view. Missing hands go silent."""
    playing = set()
    heights = []
    for hand in hands:
        first_voice = 0 if hand.label == "Left" else FINGERS
        for finger in range(FINGERS):
            if hand.raised[finger]:
                x, y = hand.tips[finger]
                synth.note_on(first_voice + finger, position_to_freq(x, scale))
                playing.add(first_voice + finger)
                heights.append(y)
    for voice in range(2 * FINGERS):
        if voice not in playing:
            synth.note_off(voice)
    if heights:   # lower hands give more echo; with no hands the tail rings out
        synth.set_echo(MAX_ECHO * sum(heights) / len(heights))


def draw_text(frame, text, position, size=0.6, color=(255, 255, 255)):
    cv2.putText(frame, text, position, FONT, size, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, position, FONT, size, color, 1, cv2.LINE_AA)


def draw_overlay(frame, hands, scale, echo):
    height, width = frame.shape[:2]
    for hand in hands:
        for finger in range(FINGERS):
            if hand.raised[finger]:
                x, y = hand.tips[finger]
                spot = (int(x * width) - 20, max(int(y * height) - 28, 40))
                draw_text(frame, note_name(position_to_freq(x, scale)), spot, 0.7, (120, 255, 180))
                draw_text(frame, WAVEFORMS[finger], (spot[0], spot[1] + 16), 0.4)
    draw_text(frame, f"scale: {scale}   echo: {echo / MAX_ECHO:.0%}   q: quit", (12, height - 14), 0.5)


def parse_args():
    parser = argparse.ArgumentParser(description="Play a synthesizer with your hands.")
    parser.add_argument("--scale", choices=[*SCALES, "free"], default="pentatonic",
                        help="notes to snap to, or 'free' for smooth gliding pitch")
    parser.add_argument("--camera", type=int, default=0, help="try 1 if the wrong camera opens")
    parser.add_argument("--record", metavar="FILE.mp4", help="save a video with sound")
    return parser.parse_args()


def main():
    args = parse_args()
    import sounddevice as sd   # here so tests can import this file without a sound card

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit("Could not open the webcam. Close other apps using it, or try --camera 1.")

    synth = Synth()
    tracker = HandTracker()
    recorder = None
    if args.record:
        from recorder import Recorder
        recorder = Recorder(args.record, SAMPLE_RATE)

    def audio_callback(outdata, frames, time, status):
        samples = synth.render(frames)
        outdata[:, 0] = samples
        if recorder:
            recorder.add_audio(samples)

    print("Raise your fingers to play. Click the video window and press q to quit.")
    try:
        with sd.OutputStream(callback=audio_callback, samplerate=SAMPLE_RATE, channels=1):
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("The webcam stopped sending video.")
                    break
                frame = cv2.flip(frame, 1)   # mirror, so moving right looks like right
                hands = tracker.find(frame)
                play_hands(synth, hands, args.scale)
                draw_overlay(frame, hands, args.scale, synth.echo)
                if recorder:
                    recorder.add_frame(frame)
                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        tracker.close()
        if recorder:
            print("Saving video...")
            print(f"Saved {args.record}" if recorder.save() else "Nothing was recorded.")


if __name__ == "__main__":
    main()
