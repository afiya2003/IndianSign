import numpy as np
import cv2
import os

# Load the npy file
data = np.load("data/raw/a/0.npy")

print("Shape of data:", data.shape)

# Create output directory if it doesn't exist
output_dir = "output_images"
os.makedirs(output_dir, exist_ok=True)

# Image dimensions for normal image size
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# Function to convert landmarks to image
def landmarks_to_image(landmarks, image_width=640, image_height=480):
    """Convert hand landmarks to an image"""
    # Create a white canvas
    image = np.ones((image_height, image_width, 3), dtype=np.uint8) * 255
    
    # Extract x, y coordinates (ignore z for 2D drawing)
    # Each hand has 21 landmarks, 3 coordinates each (x, y, z)
    if len(landmarks) == 126:  # Two hands
        # First hand (landmarks 0-62)
        hand1_landmarks = landmarks[:63].reshape(21, 3)
        # Second hand (landmarks 63-125)
        hand2_landmarks = landmarks[63:].reshape(21, 3)
        
        # Draw first hand in blue
        draw_hand_landmarks(image, hand1_landmarks, (255, 0, 0), image_width, image_height)
        # Draw second hand in green
        draw_hand_landmarks(image, hand2_landmarks, (0, 255, 0), image_width, image_height)
    elif len(landmarks) == 63:  # One hand
        hand_landmarks = landmarks.reshape(21, 3)
        draw_hand_landmarks(image, hand_landmarks, (255, 0, 0), image_width, image_height)
    
    return image

def draw_hand_landmarks(image, landmarks, color, image_width, image_height):
    """Draw hand landmarks and connections on image"""
    # Convert normalized coordinates to pixel coordinates
    points = []
    for landmark in landmarks:
        x = int(landmark[0] * image_width)
        y = int(landmark[1] * image_height)
        points.append((x, y))
        
        # Draw landmark point
        cv2.circle(image, (x, y), 5, color, -1)
    
    # Define hand connections (MediaPipe hand landmark connections)
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
        (0, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
        (0, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
        (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
        (5, 9), (9, 13), (13, 17)  # Palm connections
    ]
    
    # Draw connections
    for connection in connections:
        start_idx, end_idx = connection
        if start_idx < len(points) and end_idx < len(points):
            cv2.line(image, points[start_idx], points[end_idx], color, 2)

# Process each sample
for i in range(len(data)):
    landmarks = data[i]
    
    # Convert landmarks to image
    img = landmarks_to_image(landmarks, IMAGE_WIDTH, IMAGE_HEIGHT)
    
    # Save the image
    filename = os.path.join(output_dir, f"a{i}.png")
    cv2.imwrite(filename, img)

    print(f"Saved: {filename} (normal image dimensions: {IMAGE_WIDTH}x{IMAGE_HEIGHT})")

print(f"All images saved to {output_dir} with normal image dimensions ({IMAGE_WIDTH}x{IMAGE_HEIGHT})")