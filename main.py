import cv2
import mediapipe as mp
import time


THEME = {
    "bg": (24, 30, 40),
    "card": (36, 44, 58),
    "card_border": (74, 88, 112),
    "good": (86, 210, 140),
    "warn": (120, 160, 255),
    "text_primary": (245, 248, 255),
    "text_muted": (172, 182, 203),
    "accent": (115, 190, 255),
}


def blend_rect(frame, top_left, bottom_right, color, alpha=0.75):
    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_status_chip(frame, status_mix, detected_hands):
    chip_color = (
        int(THEME["warn"][0] + (THEME["good"][0] - THEME["warn"][0]) * status_mix),
        int(THEME["warn"][1] + (THEME["good"][1] - THEME["warn"][1]) * status_mix),
        int(THEME["warn"][2] + (THEME["good"][2] - THEME["warn"][2]) * status_mix),
    )
    text = "Tracking" if detected_hands > 0 else "Searching"

    blend_rect(frame, (16, 16), (250, 66), THEME["card"], alpha=0.84)
    cv2.rectangle(frame, (16, 16), (250, 66), THEME["card_border"], 1)
    cv2.circle(frame, (38, 41), 8, chip_color, -1)
    cv2.putText(
        frame,
        f"{text} | Hands: {detected_hands}",
        (54, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        THEME["text_primary"],
        1,
        cv2.LINE_AA,
    )


def draw_metrics_panel(frame, fps):
    frame_h, frame_w = frame.shape[:2]
    left = frame_w - 210
    top = 16
    right = frame_w - 16
    bottom = 106

    blend_rect(frame, (left, top), (right, bottom), THEME["card"], alpha=0.84)
    cv2.rectangle(frame, (left, top), (right, bottom), THEME["card_border"], 1)

    cv2.putText(
        frame,
        "Performance",
        (left + 14, top + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        THEME["text_muted"],
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS  {fps:>5.1f}",
        (left + 14, top + 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.67,
        THEME["text_primary"],
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Mode  Live camera",
        (left + 14, top + 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        THEME["text_muted"],
        1,
        cv2.LINE_AA,
    )

# Initialize MediaPipe Hand Detection
# mp_hands: MediaPipe solutions module for hand detection
mp_hands = mp.solutions.hands

# mp_drawing: MediaPipe drawing utilities to visualize landmarks
mp_drawing = mp.solutions.drawing_utils

landmark_style = mp_drawing.DrawingSpec(
    color=THEME["accent"],
    thickness=2,
    circle_radius=2,
)
connection_style = mp_drawing.DrawingSpec(
    color=(92, 130, 188),
    thickness=2,
    circle_radius=1,
)

# Create a Hands object with specific parameters
# static_image_mode: False for video stream (True for static images)
# max_num_hands: Maximum number of hands to detect (2 for stereo detection)
# min_detection_confidence: Minimum confidence threshold for hand detection
# min_tracking_confidence: Minimum confidence for hand tracking frame-to-frame
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Initialize OpenCV video capture from the default webcam
# 0 represents the default camera device
cap = cv2.VideoCapture(0)

# Check if the camera was opened successfully
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

# Set camera resolution to improve performance (optional)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

last_frame_time = time.perf_counter()
fps = 0.0
status_mix = 0.0

# Main loop for real-time hand tracking
try:
    while True:
        # Read a frame from the webcam
        # ret: Boolean indicating if the frame was successfully captured
        # frame: The actual video frame
        ret, frame = cap.read()
        
        # Check if frame was captured successfully
        if not ret:
            print("Error: Could not read frame from webcam")
            break
        
        # Flip the frame horizontally for a selfie-view display
        # This mirrors the image so it feels more natural
        frame = cv2.flip(frame, 1)
        
        # Get frame dimensions for later calculations
        height, width, channels = frame.shape
        
        # Convert BGR (OpenCV format) to RGB (MediaPipe format)
        # MediaPipe requires RGB color space for accurate hand detection
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame with MediaPipe Hand detector
        # The hand detection runs on the RGB frame
        results = hands.process(frame_rgb)

        now = time.perf_counter()
        frame_dt = now - last_frame_time
        last_frame_time = now
        if frame_dt > 0:
            instant_fps = 1.0 / frame_dt
            fps = instant_fps if fps == 0.0 else (fps * 0.88) + (instant_fps * 0.12)
        
        # Check if hands were detected
        detected_hands = 0
        if results.multi_hand_landmarks:
            detected_hands = len(results.multi_hand_landmarks)
            # Iterate through each detected hand
            for hand_landmarks in results.multi_hand_landmarks:
                
                # Draw the hand landmarks on the frame
                # This draws circles at each landmark point and lines connecting them
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=landmark_style,
                    connection_drawing_spec=connection_style,
                )
                
                # Optional: Draw custom connections and labels
                # Extract wrist position (landmark 0) for additional visualization
                wrist = hand_landmarks.landmark[0]
                wrist_x = int(wrist.x * width)
                wrist_y = int(wrist.y * height)
                
                # Draw a larger circle at the wrist for emphasis
                cv2.circle(frame, (wrist_x, wrist_y), 10, THEME["good"], -1)
                cv2.circle(frame, (wrist_x, wrist_y), 14, THEME["card"], 2)

            target_status = 1.0 if detected_hands > 0 else 0.0
            status_mix = status_mix + (target_status - status_mix) * 0.18

            draw_status_chip(frame, status_mix, detected_hands)
            draw_metrics_panel(frame, fps)
        
        # Display the frame in a window
        cv2.imshow('GhostWriter Live Tracker', frame)
        
        # Wait for 1ms for a key press
        # ESC key (27) or 'q' key to exit the loop
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            print("Exiting hand tracking application...")
            break

except Exception as e:
    print(f"An error occurred: {e}")

finally:
    # Clean up resources
    # Release the video capture device
    cap.release()
    
    # Close all OpenCV windows
    cv2.destroyAllWindows()
    
    # Close MediaPipe resources
    hands.close()
    
    print("Application closed successfully")
