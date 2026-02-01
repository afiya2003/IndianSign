import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import json
from collections import deque

# ================= CONFIG =================
SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.75      # slightly relaxed for live use
PREDICT_EVERY_N_FRAMES = 2       # speed boost
SMOOTHING_WINDOW = 7             # majority voting window

MODEL_PATH = "models/sign_model.h5"
LABEL_MAP_PATH = "data/processed/label_map.json"
# ==========================================

# ---------- Load model ----------
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded")

# ---------- Load label map (JSON) ----------
with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)

label_map = {int(k): v for k, v in label_map.items()}
inv_label_map = {v: k for k, v in label_map.items()}

print("✅ Label map:", label_map)

# ---------- MediaPipe Hands ----------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ---------- Camera ----------
cap = cv2.VideoCapture(1)

sequence = deque(maxlen=SEQUENCE_LENGTH)
prediction_history = deque(maxlen=SMOOTHING_WINDOW)

frame_count = 0
current_text = "Waiting..."

print("🚀 Live recognition started (Press Q to quit)")

# ================= MAIN LOOP =================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    keypoints = []

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            for lm in hand.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])

    # ---- Ensure fixed size (2 hands = 126) ----
    if len(keypoints) == 63:      # only one hand detected
        keypoints.extend([0.0] * 63)

    if len(keypoints) == 126:
        sequence.append(keypoints)

    # ---------- Prediction ----------
    frame_count += 1

    if len(sequence) == SEQUENCE_LENGTH and frame_count % PREDICT_EVERY_N_FRAMES == 0:
        input_data = np.expand_dims(sequence, axis=0)

        probs = model.predict(input_data, verbose=0)[0]
        pred_class = int(np.argmax(probs))
        confidence = float(np.max(probs))

        if confidence >= CONFIDENCE_THRESHOLD:
            prediction_history.append(pred_class)

            # Majority vote (anti-stuck logic)
            final_pred = max(
                set(prediction_history),
                key=prediction_history.count
            )

            current_text = f"{label_map[final_pred]} ({confidence:.2f})"
        else:
            current_text = "No sign detected"

    # ---------- UI ----------
    cv2.rectangle(frame, (0, 0), (640, 50), (0, 0, 0), -1)
    cv2.putText(
        frame,
        current_text,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("SignSpeak - Live Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------- Cleanup ----------
cap.release()
cv2.destroyAllWindows()
