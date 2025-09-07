import os
import cv2

# Directory to store collected dataset
DATA_DIR = './data'

# Create dataset directory if it does not exist
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# Number of categories (classes) to collect data for
number_of_classes = 3

# Number of images to capture per class
dataset_size = 100

# Open webcam (0 = default camera)
cap = cv2.VideoCapture(0)

# Loop through each class
for j in range(number_of_classes):

    # Create subfolder for this class if it doesn’t already exist
    class_dir = os.path.join(DATA_DIR, str(j))
    if not os.path.exists(class_dir):
        os.makedirs(class_dir)

    print(f'Collecting data for class {j}')

    # Phase 1: Wait for user to press "Q" before starting capture
    while True:
        ret, frame = cap.read()

        # Overlay instruction text on video feed
        cv2.putText(
            frame,
            'Ready? Press "Q" ! :)',
            (100, 50),                      # text position
            cv2.FONT_HERSHEY_SIMPLEX,       # font style
            1.3,                            # font size
            (0, 255, 0),                    # text color (green)
            3,                              # text thickness
            cv2.LINE_AA                     # line type
        )

        # Show webcam feed
        cv2.imshow('frame', frame)

        # Exit loop when "q" key is pressed
        if cv2.waitKey(25) == ord('q'):
            break

    # Phase 2: Capture dataset images for this class
    counter = 0
    while counter < dataset_size:
        ret, frame = cap.read()

        # Show live feed while capturing
        cv2.imshow('frame', frame)
        cv2.waitKey(25)

        # Save current frame as image in class folder
        cv2.imwrite(os.path.join(class_dir, f'{counter}.jpg'), frame)

        counter += 1

# Release webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
