import cv2
import mediapipe as mp
import math

# Initialize MediaPipe Hand Detection
# mp_hands: MediaPipe solutions module for hand detection
mp_hands = mp.solutions.hands

# mp_drawing: MediaPipe drawing utilities to visualize landmarks
mp_drawing = mp.solutions.drawing_utils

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
        
        # Check if hands were detected
        if results.multi_hand_landmarks:
            # Iterate through each detected hand
            for hand_landmarks in results.multi_hand_landmarks:
                
                # Draw the hand landmarks on the frame
                # This draws circles at each landmark point and lines connecting them
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )
                
                # Optional: Draw custom connections and labels
                # Extract wrist position (landmark 0) for additional visualization
                wrist = hand_landmarks.landmark[0]
                wrist_x = int(wrist.x * width)
                wrist_y = int(wrist.y * height)
                
                # Draw a larger circle at the wrist for emphasis
                cv2.circle(frame, (wrist_x, wrist_y), 10, (0, 255, 0), -1)
        
        # Display frame counter and detection status
        # This provides real-time feedback about the system status
        status_text = "Hands detected" if results.multi_hand_landmarks else "No hands detected"
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    1, (0, 255, 0), 2)
        
        # Display FPS (optional but useful for performance monitoring)
        # Calculate frames per second
        if cap.get(cv2.CAP_PROP_POS_FRAMES) > 0:
            fps = cap.get(cv2.CAP_PROP_FPS)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display the frame in a window
        cv2.imshow('Hand Tracking', frame)
        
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
