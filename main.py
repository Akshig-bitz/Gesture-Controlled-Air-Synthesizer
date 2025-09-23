import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd

fs = 44100  # Sampling rate

# ----------------- Mediapipe setup -----------------
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

# ----------------- Finger parameters -----------------
fingers = {
    0: {"type": "sine", "active": False, "freq": 440, "decay": 0.4},  # Left thumb
    1: {"type": "square", "active": False, "freq": 440, "decay": 0.4},
    2: {"type": "triangle", "active": False, "freq": 440, "decay": 0.4},
    3: {"type": "saw", "active": False, "freq": 440, "decay": 0.4},
    4: {"type": "sine_harmonics", "active": False, "freq": 440, "decay": 0.4},  # Left pinky
    5: {"type": "sine", "active": False, "freq": 440, "decay": 0.4},  # Right thumb
    6: {"type": "square", "active": False, "freq": 440, "decay": 0.4},
    7: {"type": "triangle", "active": False, "freq": 440, "decay": 0.4},
    8: {"type": "saw", "active": False, "freq": 440, "decay": 0.4},
    9: {"type": "sine_harmonics", "active": False, "freq": 440, "decay": 0.4},  # Right pinky
}

# ----------------- Delay buffer for reverb -----------------
delay_buffer = np.zeros(fs//2)
delay_idx = 0

# ----------------- Audio callback -----------------
def audio_callback(outdata, frames, time, status):
    global delay_buffer, delay_idx
    t = (np.arange(frames) + audio_callback.phase) / fs
    out = np.zeros(frames)

    for f in fingers.values():
        if f["active"]:
            freq = f["freq"]
            decay = f.get("decay", 0.4)
            if f["type"] == "sine":
                wave = np.sin(2*np.pi*freq*t)
            elif f["type"] == "square":
                wave = np.sign(np.sin(2*np.pi*freq*t))
            elif f["type"] == "triangle":
                wave = 2*np.abs(2*((t*freq)%1)-1)-1
            elif f["type"] == "saw":
                wave = 2*((t*freq)%1)-1
            elif f["type"] == "sine_harmonics":
                wave = (np.sin(2*np.pi*freq*t) +
                        0.5*np.sin(2*np.pi*freq*2*t) +
                        0.25*np.sin(2*np.pi*freq*3*t) +
                        0.125*np.sin(2*np.pi*freq*4*t))
            out += wave

    # Normalize to prevent clipping
    out /= max(1, np.max(np.abs(out)))

    # Add simple reverb/delay using average decay of active fingers
    for i in range(frames):
        delayed_sample = delay_buffer[delay_idx]
        out[i] += delayed_sample * np.mean([f["decay"] for f in fingers.values()])
        delay_buffer[delay_idx] = out[i]
        delay_idx = (delay_idx + 1) % len(delay_buffer)

    outdata[:] = out.reshape(-1,1).astype(np.float32)
    audio_callback.phase += frames

audio_callback.phase = 0
stream = sd.OutputStream(callback=audio_callback, samplerate=fs, channels=1)
stream.start()

# ----------------- Finger detection -----------------
def is_finger_up(landmarks, tip_id):
    if tip_id == 4:  # Thumb: compare x
        return landmarks[tip_id].x < landmarks[tip_id-2].x
    return landmarks[tip_id].y < landmarks[tip_id-2].y

def update_fingers(hand_landmarks, hand_idx):
    landmarks = hand_landmarks.landmark  # <--- fixed!
    finger_tips = [4,8,12,16,20]
    for i, tip in enumerate(finger_tips):
        finger_id = i + hand_idx*5
        fingers[finger_id]["active"] = is_finger_up(landmarks, tip)
        if fingers[finger_id]["active"]:
            # X-axis → frequency
            fingers[finger_id]["freq"] = 130 + landmarks[tip].x * 1000
            # Y-axis → decay / reverb amount
            y = landmarks[tip].y
            fingers[finger_id]["decay"] = np.clip(y * 0.8, 0.1, 0.8)

print("Press 'q' to quit.")

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands_detector.process(rgb)

        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                update_fingers(hand_landmarks, idx)

        cv2.imshow("Two-Hand Polyphonic Air Synth", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    stream.stop()
    stream.close()
    print("Exited gracefully.")

