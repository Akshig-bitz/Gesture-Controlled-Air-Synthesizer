import cv2
import mediapipe as mp
import pygame

# Initialize mixer
pygame.mixer.init()

# Load piano samples (make sure you have these files)
note_sounds = {
    60: pygame.mixer.Sound("sounds/Q(1).wav"),
    62: pygame.mixer.Sound("sounds/Q(2).wav"),
    64: pygame.mixer.Sound("sounds/Q(3).wav"),
    65: pygame.mixer.Sound("sounds/Q(4).wav"),
    67: pygame.mixer.Sound("sounds/Q(5).wav"),
}

# Map fingers to notes
finger_notes = {4: 60, 8: 62, 12: 64, 16: 65, 20: 67}

# Active notes tracking
active_notes = set()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

def is_finger_up(landmarks, tip_id, hand_label):
    if tip_id == 4:  # Thumb
        return landmarks[tip_id].x < landmarks[tip_id - 2].x if hand_label == "Right" else landmarks[tip_id].x > landmarks[tip_id - 2].x
    return landmarks[tip_id].y < landmarks[tip_id - 2].y

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    current_notes = set()

    if results.multi_hand_landmarks:
        for hand_landmarks, hand_handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            hand_label = hand_handedness.classification[0].label
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            landmarks = hand_landmarks.landmark

            for tip_id, note in finger_notes.items():
                if is_finger_up(landmarks, tip_id, hand_label):
                    current_notes.add(note)

    # Play newly pressed notes
    for note in current_notes - active_notes:
        note_sounds[note].play(-1)  # loop to sustain

    # Stop released notes
    for note in active_notes - current_notes:
        note_sounds[note].stop()

    active_notes = current_notes

    cv2.imshow("Meowsic Piano", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
pass
