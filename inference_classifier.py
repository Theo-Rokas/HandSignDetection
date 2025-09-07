import pickle
import cv2
import mediapipe as mp
import numpy as np

# Load trained model from pickle file
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# Start video capture from default webcam
cap = cv2.VideoCapture(0)

# Initialize MediaPipe Hands module
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=True,        # detect independently per frame (better for testing)
    min_detection_confidence=0.3   # detection confidence threshold
)

# Dictionary to map numeric labels → gesture/class names
labels_dict = {0: 'A', 1: 'B', 2: 'C'}

# Main loop for real-time detection
while True:
    data_aux = []  # feature vector for current frame
    x_ = []        # list of x-coordinates for bounding box
    y_ = []        # list of y-coordinates for bounding box

    # Capture a frame from webcam
    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape  # frame dimensions

    # Convert frame to RGB (MediaPipe requires RGB)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run hand landmark detection
    results = hands.process(frame_rgb)

    # If any hands are detected
    if results.multi_hand_landmarks:
        # Draw detected hand landmarks on frame
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

        # Extract normalized landmark coordinates
        for hand_landmarks in results.multi_hand_landmarks:
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y

                data_aux.append(x)
                data_aux.append(y)
                x_.append(x)
                y_.append(y)

        # Compute bounding box around detected hand
        x1 = int(min(x_) * W) - 10
        y1 = int(min(y_) * H) - 10
        x2 = int(max(x_) * W) - 10
        y2 = int(max(y_) * H) - 10

        # Predict class using trained model
        prediction = model.predict([np.asarray(data_aux)])
        predicted_character = labels_dict[int(prediction[0])]

        # Draw bounding box and predicted label on frame
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.putText(
            frame,
            predicted_character,
            (x1, y1 - 10),               # position above bounding box
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (0, 0, 0),                   # text color (black)
            3,
            cv2.LINE_AA
        )

    # Show live video with predictions
    cv2.imshow('frame', frame)

    # Press "q" to quit loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam and close windows
cap.release()
cv2.destroyAllWindows()
