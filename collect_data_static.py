import cv2
import mediapipe as mp
import numpy as np
import os

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Ask user for sign name
SIGN_NAME = input("Enter sign name: ").strip().lower()

# Create folder if not exists
SAVE_DIR = "signs"
os.makedirs(SAVE_DIR, exist_ok=True)

data = []

# Open camera
cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    print("Press S to save sample | Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        features = []

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                for lm in hand_landmarks.landmark:
                    features.extend([lm.x, lm.y, lm.z])

        # Ensure fixed feature size (126)
        if len(features) == 63:
            features.extend([0.0] * 63)

        cv2.imshow("Collecting Data", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('s') and len(features) == 126:
            data.append(features)
            print(f"Saved sample: {len(data)}")

        if key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

# Save data
data = np.array(data)
np.save(f"{SAVE_DIR}/{SIGN_NAME}.npy", data)

print("Data saved successfully")
print("Data shape:", data.shape)
