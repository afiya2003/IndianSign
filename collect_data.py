import cv2
import mediapipe as mp
import numpy as np
import os

# -----------------------------
# CONFIG
# -----------------------------
SIGN_NAME = input("Enter sign name: ").strip().lower()
NUM_SAMPLES = 200
SEQUENCE_LENGTH = 30

SAVE_DIR = f"data/raw/{SIGN_NAME}"
os.makedirs(SAVE_DIR, exist_ok=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cam_index = int(input("Enter camera index (0 = laptop, 1 = external): "))
cap = cv2.VideoCapture(cam_index)
with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    print("📸 Press S to start recording a sample | Q to quit")

    sample_count = 0

    while sample_count < NUM_SAMPLES:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        landmarks = []

        if result.multi_hand_landmarks:
            for handLms in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, handLms, mp_hands.HAND_CONNECTIONS
                )
                for lm in handLms.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

        cv2.putText(
            frame,
            f"Samples: {sample_count}/{NUM_SAMPLES}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Collect Data", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            sequence = []

            for _ in range(SEQUENCE_LENGTH):
                ret, frame = cap.read()
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)

                frame_landmarks = []

                if result.multi_hand_landmarks:
                    for handLms in result.multi_hand_landmarks:
                        for lm in handLms.landmark:
                            frame_landmarks.extend([lm.x, lm.y, lm.z])

                if len(frame_landmarks) == 63:
                    frame_landmarks.extend([0]*63)
                elif len(frame_landmarks) != 126:
                    frame_landmarks = [0]*126

                sequence.append(frame_landmarks)

            np.save(
                f"{SAVE_DIR}/{sample_count}.npy",
                np.array(sequence)
            )

            sample_count += 1
            print(f"✅ Saved sample {sample_count}")

        elif key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
