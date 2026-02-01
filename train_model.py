import numpy as np
import json
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import to_categorical

# Load data
X = np.load("data/processed/X.npy")
y = np.load("data/processed/y.npy")

with open("data/processed/label_map.json") as f:
    label_map = json.load(f)

num_classes = len(label_map)
y = to_categorical(y, num_classes)

print("Training on:", X.shape)

# Model
model = Sequential([
    LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 126)),
    LSTM(64, activation='relu'),
    Dense(64, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(X, y, epochs=20)

model.save("models/sign_model.h5")
print("✅ Model trained and saved")
