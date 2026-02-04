import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Setup
cap = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()

# MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)
mp_drawing = mp.solutions.drawing_utils

# Smoothing
prev_x, prev_y = 0, 0
smooth_factor = 5

def is_blinking(eye_landmarks, threshold=0.04):
    # Blink detection: compare vertical to horizontal distance
    vertical = abs(eye_landmarks[1].y - eye_landmarks[5].y)
    horizontal = abs(eye_landmarks[0].x - eye_landmarks[3].x)
    return vertical / horizontal < threshold

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    frame_h, frame_w, _ = frame.shape

    if results.multi_face_landmarks:
        for landmarks in results.multi_face_landmarks:
            # Get iris centers
            left_iris = landmarks.landmark[474]
            right_iris = landmarks.landmark[469]

            # Average iris positions (center of eyes)
            eye_x = (left_iris.x + right_iris.x) / 2
            eye_y = (left_iris.y + right_iris.y) / 2

            # Convert to screen coords
            screen_x = screen_w * eye_x
            screen_y = screen_h * eye_y

            # Smooth movement
            curr_x = prev_x + (screen_x - prev_x) / smooth_factor
            curr_y = prev_y + (screen_y - prev_y) / smooth_factor
            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            # Blink detection (left eye)q
            left_eye_ids = [362, 385, 387, 263, 373, 380]
            left_eye = [landmarks.landmark[i] for i in left_eye_ids]
            if is_blinking(left_eye):
                pyautogui.click()
                pyautogui.sleep(0.5)  # Prevent multiple clicks

            # Visuals (optional)
            iris_x = int(eye_x * frame_w)
            iris_y = int(eye_y * frame_h)
            cv2.circle(frame, (iris_x, iris_y), 5, (0, 255, 0), -1)

    cv2.imshow("Eye-Controlled Mouse", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
