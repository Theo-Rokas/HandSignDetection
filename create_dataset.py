import os
import pickle
import mediapipe as mp
import cv2

# Initialize MediaPipe Hands module
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Hands detector (static images mode for dataset preparation)
hands = mp_hands.Hands(
    static_image_mode=True,        # treat inputs as independent images
    min_detection_confidence=0.3   # minimum confidence threshold
)

# Path to dataset directory (subfolders = class labels)
DATA_DIR = './data'

# Lists to store extracted features and labels
data = []
labels = []

# Loop through each class folder inside DATA_DIR
for dir_ in os.listdir(DATA_DIR):
    class_path = os.path.join(DATA_DIR, dir_)

    # Loop through all images in this class folder
    for img_path in os.listdir(class_path):
        data_aux = []  # will hold landmark coords for this image

        # Load image and convert from BGR (OpenCV default) to RGB (MediaPipe requirement)
        img = cv2.imread(os.path.join(class_path, img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Run hand landmark detection
        results = hands.process(img_rgb)

        # If at least one hand is detected
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Extract normalized (x, y) coordinates of all landmarks
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    data_aux.append(x)
                    data_aux.append(y)

            # Store landmarks and corresponding label
            data.append(data_aux)
            labels.append(dir_)

# Save extracted features and labels to a pickle file
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)
