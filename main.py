import cv2
import mediapipe as mp
import time
import math
import numpy as np


THEME = {
    "bg": (20, 25, 34),
    "card": (32, 40, 52),
    "card_border": (68, 84, 106),
    "card_header": (45, 58, 77),
    "good": (95, 214, 156),
    "warn": (126, 170, 245),
    "text_primary": (238, 242, 250),
    "text_muted": (168, 178, 197),
    "accent": (105, 200, 235),
    "accent_soft": (78, 150, 205),
    "frame_border": (82, 98, 124),
    "preview": (150, 224, 255),
}


def blend_rect(frame, top_left, bottom_right, color, alpha=0.75):
    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_ambient_overlay(frame):
    frame_h, frame_w = frame.shape[:2]
    overlay = frame.copy()

    # Subtle top gradient for depth without visual clutter.
    for y in range(0, min(220, frame_h), 5):
        glow_mix = max(0.0, 1.0 - (y / 220.0))
        glow_blue = int(THEME["accent_soft"][0] * glow_mix)
        glow_green = int(THEME["accent_soft"][1] * glow_mix)
        glow_red = int(THEME["accent_soft"][2] * glow_mix)
        cv2.line(overlay, (0, y), (frame_w, y), (glow_blue, glow_green, glow_red), 1)

    cv2.addWeighted(overlay, 0.06, frame, 0.94, 0, frame)
    cv2.rectangle(frame, (4, 4), (frame_w - 5, frame_h - 5), THEME["frame_border"], 1)


def draw_title_bar(frame, phase):
    frame_w = frame.shape[1]
    left = 16
    top = 74
    right = min(330, frame_w - 16)
    bottom = 114

    blend_rect(frame, (left, top), (right, bottom), THEME["card"], alpha=0.8)
    cv2.rectangle(frame, (left, top), (right, bottom), THEME["card_border"], 1)

    shimmer = int(95 + (math.sin(phase * 2.2) + 1.0) * 16)
    cv2.line(frame, (left + 1, top + 1), (right - 1, top + 1), (shimmer, 185, 225), 1)

    cv2.putText(
        frame,
        "GhostWriter",
        (left + 14, top + 23),
        cv2.FONT_HERSHEY_DUPLEX,
        0.6,
        THEME["text_primary"],
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Pinch to toggle draw mode",
        (left + 14, top + 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        THEME["text_muted"],
        1,
        cv2.LINE_AA,
    )


def draw_footer_hint(frame):
    frame_h, frame_w = frame.shape[:2]
    left = 16
    right = frame_w - 16
    top = frame_h - 32
    bottom = frame_h - 12

    blend_rect(frame, (left, top), (right, bottom), THEME["card"], alpha=0.7)
    cv2.rectangle(frame, (left, top), (right, bottom), THEME["card_border"], 1)
    cv2.putText(
        frame,
        "Pinch: mode | Point: draw | C: clear | U: undo | H: UI | Q/ESC: exit",
        (left + 12, bottom - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        THEME["text_muted"],
        1,
        cv2.LINE_AA,
    )


def draw_status_chip(frame, status_mix, detected_hands):
    chip_color = (
        int(THEME["warn"][0] + (THEME["good"][0] - THEME["warn"][0]) * status_mix),
        int(THEME["warn"][1] + (THEME["good"][1] - THEME["warn"][1]) * status_mix),
        int(THEME["warn"][2] + (THEME["good"][2] - THEME["warn"][2]) * status_mix),
    )
    text = "Tracking" if detected_hands > 0 else "No Hand"

    blend_rect(frame, (16, 16), (250, 64), THEME["card"], alpha=0.82)
    cv2.rectangle(frame, (16, 16), (250, 64), THEME["card_border"], 1)
    cv2.circle(frame, (38, 41), 8, chip_color, -1)
    cv2.putText(
        frame,
        "Status",
        (54, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        THEME["text_muted"],
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"{text}  ({detected_hands})",
        (54, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        THEME["text_primary"],
        1,
        cv2.LINE_AA,
    )


def draw_minimal_mode_badge(frame, draw_mode):
    frame_w = frame.shape[1]
    text = "DRAW" if draw_mode else "VIEW"
    text_color = THEME["good"] if draw_mode else THEME["text_muted"]
    left = frame_w - 116
    top = 16
    right = frame_w - 16
    bottom = 48
    blend_rect(frame, (left, top), (right, bottom), THEME["card"], alpha=0.7)
    cv2.rectangle(frame, (left, top), (right, bottom), THEME["card_border"], 1)
    cv2.putText(
        frame,
        text,
        (left + 20, top + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        text_color,
        1,
        cv2.LINE_AA,
    )


def draw_metrics_panel(frame, fps):
    _, frame_w = frame.shape[:2]
    left = frame_w - 210
    top = 16
    right = frame_w - 16
    bottom = 92

    blend_rect(frame, (left, top), (right, bottom), THEME["card"], alpha=0.84)
    cv2.rectangle(frame, (left, top), (right, bottom), THEME["card_border"], 1)

    cv2.putText(
        frame,
        "Performance",
        (left + 14, top + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        THEME["text_muted"],
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS  {fps:>5.1f}",
        (left + 14, top + 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        THEME["text_primary"],
        1,
        cv2.LINE_AA,
    )


def draw_hand_label(frame, hand_landmarks, handedness, width, height, is_pinching, phase):
    wrist = hand_landmarks.landmark[0]
    wrist_x = int(wrist.x * width)
    wrist_y = int(wrist.y * height)

    pulse = int(11 + (math.sin(phase * 6.0) + 1.0) * 1.5)
    wrist_color = THEME["good"] if is_pinching else THEME["accent"]
    cv2.circle(frame, (wrist_x, wrist_y), 10, wrist_color, -1)
    cv2.circle(frame, (wrist_x, wrist_y), 14, THEME["card"], 1)
    cv2.circle(frame, (wrist_x, wrist_y), pulse, THEME["card_border"], 1)

    label = handedness.classification[0].label if handedness else "Hand"
    label_x = max(8, wrist_x - 34)
    label_y = max(28, wrist_y - 26)
    text_w, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.47, 1)[0]
    panel_right = min(width - 8, label_x + text_w + 18)
    panel_top = label_y - 16
    panel_bottom = label_y + 4
    blend_rect(frame, (label_x - 8, panel_top), (panel_right, panel_bottom), THEME["card"], alpha=0.75)
    cv2.rectangle(frame, (label_x - 8, panel_top), (panel_right, panel_bottom), THEME["card_border"], 1)
    cv2.putText(
        frame,
        label,
        (label_x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        THEME["text_primary"],
        2,
        cv2.LINE_AA,
    )


def compute_pinch_ratio(hand_landmarks, width, height):
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    index_mcp = hand_landmarks.landmark[5]
    pinky_mcp = hand_landmarks.landmark[17]

    thumb_x = int(thumb_tip.x * width)
    thumb_y = int(thumb_tip.y * height)
    index_x = int(index_tip.x * width)
    index_y = int(index_tip.y * height)

    pinch_dist = math.hypot(index_x - thumb_x, index_y - thumb_y)

    palm_width = math.hypot(
        (index_mcp.x - pinky_mcp.x) * width,
        (index_mcp.y - pinky_mcp.y) * height,
    )
    if palm_width <= 1.0:
        return 1.0, (thumb_x, thumb_y), (index_x, index_y)

    return pinch_dist / palm_width, (thumb_x, thumb_y), (index_x, index_y)


def is_finger_extended(hand_landmarks, tip_idx, pip_idx):
    tip = hand_landmarks.landmark[tip_idx]
    pip = hand_landmarks.landmark[pip_idx]
    return tip.y < pip.y


def is_pointing_pose(hand_landmarks):
    index_extended = is_finger_extended(hand_landmarks, 8, 6)
    middle_folded = not is_finger_extended(hand_landmarks, 12, 10)
    ring_folded = not is_finger_extended(hand_landmarks, 16, 14)
    pinky_folded = not is_finger_extended(hand_landmarks, 20, 18)
    return index_extended and middle_folded and ring_folded and pinky_folded


def get_index_tip_point(hand_landmarks, width, height):
    tip = hand_landmarks.landmark[8]
    return int(tip.x * width), int(tip.y * height)


def smooth_point(prev_point, target_point, alpha):
    if prev_point is None:
        return float(target_point[0]), float(target_point[1])
    smooth_x = (1.0 - alpha) * prev_point[0] + alpha * target_point[0]
    smooth_y = (1.0 - alpha) * prev_point[1] + alpha * target_point[1]
    return smooth_x, smooth_y


def point_distance(pt1, pt2):
    return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])


def compute_stroke_thickness(speed_px):
    min_thickness = 2
    max_thickness = 7
    speed_cap = 24.0
    normalized = min(speed_px / speed_cap, 1.0)
    thickness = max_thickness - (max_thickness - min_thickness) * normalized
    return int(round(max(min_thickness, min(max_thickness, thickness))))


def redraw_canvas(canvas, strokes):
    canvas[:] = 0
    for stroke in strokes:
        if len(stroke) == 1:
            point, point_thickness = stroke[0]
            cv2.circle(canvas, point, max(2, point_thickness - 1), THEME["accent"], -1)
            continue
        for i in range(1, len(stroke)):
            prev_point, prev_thickness = stroke[i - 1]
            curr_point, curr_thickness = stroke[i]
            segment_thickness = int(round((prev_thickness + curr_thickness) * 0.5))
            cv2.line(canvas, prev_point, curr_point, THEME["accent"], segment_thickness, cv2.LINE_AA)


def blend_canvas(frame, canvas):
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    colored = cv2.addWeighted(frame, 1.0, canvas, 0.95, 0)
    cv2.copyTo(colored, mask, frame)


def draw_gesture_panel(frame, pinch_count, active_pinches, gesture_state, draw_mode):
    frame_w = frame.shape[1]
    left = frame_w - 210
    top = 118
    right = frame_w - 16
    bottom = 198

    blend_rect(frame, (left, top), (right, bottom), THEME["card"], alpha=0.84)
    cv2.rectangle(frame, (left, top), (right, bottom), THEME["card_border"], 1)

    cv2.putText(
        frame,
        "Gesture",
        (left + 14, top + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        THEME["text_muted"],
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Pinch count  {pinch_count}",
        (left + 14, top + 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        THEME["text_primary"],
        1,
        cv2.LINE_AA,
    )

    state_text = "ACTIVE" if active_pinches > 0 else "IDLE"
    state_color = THEME["good"] if active_pinches > 0 else THEME["text_muted"]
    cv2.putText(
        frame,
        f"State  {state_text}",
        (left + 14, top + 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        state_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Mode  {'DRAW' if draw_mode else 'view'}",
        (left + 14, top + 94),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        THEME["good"] if draw_mode else THEME["text_muted"],
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"SM    {gesture_state}",
        (left + 14, top + 114),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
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
pinch_count = 0
pinch_threshold = 0.42
pinch_cooldown = 0.35

# Gesture state machine and persistent drawing state
gesture_state = "idle"
pinch_on_frames = 0
pinch_off_frames = 0
pinch_activation_frames = 3
pinch_release_frames = 3
last_mode_toggle_time = 0.0
draw_mode = False
show_ui = True

canvas = None
strokes = []
current_stroke = []
active_draw_point = None
smoothed_draw_point = None
draw_smoothing_alpha = 0.32
min_draw_movement_px = 6.0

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
        animation_phase = time.perf_counter()

        if canvas is None or canvas.shape != frame.shape:
            canvas = np.zeros_like(frame)

        draw_ambient_overlay(frame)
        
        # Get frame dimensions for later calculations
        height, width = frame.shape[:2]
        
        # Convert BGR (OpenCV format) to RGB (MediaPipe format)
        # MediaPipe requires RGB color space for accurate hand detection
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        
        # Process the frame with MediaPipe Hand detector
        # The hand detection runs on the RGB frame
        results = hands.process(frame_rgb)
        frame_rgb.flags.writeable = True

        now = time.perf_counter()
        frame_dt = now - last_frame_time
        last_frame_time = now
        if frame_dt > 0:
            instant_fps = 1.0 / frame_dt
            fps = instant_fps if fps < 1e-6 else (fps * 0.88) + (instant_fps * 0.12)
        
        # Check if hands were detected
        detected_hands = 0
        active_pinches = 0
        active_draw_point = None
        if results.multi_hand_landmarks:
            detected_hands = len(results.multi_hand_landmarks)
            handedness_info = results.multi_handedness or []
            # Iterate through each detected hand
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                hand_label = handedness_info[idx] if idx < len(handedness_info) else None
                
                # Draw the hand landmarks on the frame
                # This draws circles at each landmark point and lines connecting them
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=landmark_style,
                    connection_drawing_spec=connection_style,
                )

                pinch_ratio, thumb_pt, index_pt = compute_pinch_ratio(
                    hand_landmarks,
                    width,
                    height,
                )
                is_pinching = pinch_ratio < pinch_threshold
                if is_pinching:
                    active_pinches += 1

                if draw_mode and is_pointing_pose(hand_landmarks):
                    active_draw_point = get_index_tip_point(hand_landmarks, width, height)
                    cv2.circle(frame, active_draw_point, 6, THEME["good"], -1)
                    cv2.circle(frame, active_draw_point, 10, THEME["card"], 1)

                if show_ui:
                    draw_hand_label(
                        frame,
                        hand_landmarks,
                        hand_label,
                        width,
                        height,
                        is_pinching,
                        animation_phase,
                    )

                    pinch_line_color = THEME["good"] if is_pinching else THEME["card_border"]
                    cv2.line(frame, thumb_pt, index_pt, pinch_line_color, 2, cv2.LINE_AA)

                    ratio_text = f"{pinch_ratio:.2f}"
                    text_x = min(max(index_pt[0] + 10, 8), width - 60)
                    text_y = min(max(index_pt[1] - 8, 20), height - 8)
                    cv2.putText(
                        frame,
                        ratio_text,
                        (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        THEME["text_muted"],
                        1,
                        cv2.LINE_AA,
                    )

        # Debounced gesture state machine for pinch transitions.
        if active_pinches > 0:
            pinch_on_frames += 1
            pinch_off_frames = 0
            if gesture_state == "idle" and pinch_on_frames >= pinch_activation_frames:
                gesture_state = "pinch_active"
                if (now - last_mode_toggle_time) > pinch_cooldown:
                    draw_mode = not draw_mode
                    pinch_count += 1
                    last_mode_toggle_time = now
        else:
            pinch_off_frames += 1
            if pinch_off_frames >= pinch_release_frames:
                gesture_state = "idle"
                pinch_on_frames = 0

        if draw_mode and active_draw_point is not None:
            smoothed_draw_point = smooth_point(smoothed_draw_point, active_draw_point, draw_smoothing_alpha)
            draw_pt = (int(smoothed_draw_point[0]), int(smoothed_draw_point[1]))
            cv2.circle(frame, draw_pt, 3, THEME["preview"], -1)
            cv2.circle(frame, draw_pt, 6, THEME["card"], 1)
            if not current_stroke:
                current_stroke = [(draw_pt, 6)]
                cv2.circle(canvas, draw_pt, 3, THEME["accent"], -1)
            else:
                prev_pt, prev_thickness = current_stroke[-1]
                move_px = point_distance(prev_pt, draw_pt)
                if move_px >= min_draw_movement_px:
                    curr_thickness = compute_stroke_thickness(move_px)
                    current_stroke.append((draw_pt, curr_thickness))
                    segment_thickness = int(round((prev_thickness + curr_thickness) * 0.5))
                    cv2.line(canvas, prev_pt, draw_pt, THEME["accent"], segment_thickness, cv2.LINE_AA)
        elif current_stroke:
            strokes.append(current_stroke)
            current_stroke = []
            smoothed_draw_point = None
        else:
            smoothed_draw_point = None

        blend_canvas(frame, canvas)

        target_status = 1.0 if detected_hands > 0 else 0.0
        status_mix = status_mix + (target_status - status_mix) * 0.18

        if show_ui:
            draw_status_chip(frame, status_mix, detected_hands)
            draw_title_bar(frame, animation_phase)
            draw_metrics_panel(frame, fps)
            draw_gesture_panel(frame, pinch_count, active_pinches, gesture_state, draw_mode)
            draw_footer_hint(frame)
        else:
            draw_minimal_mode_badge(frame, draw_mode)
        
        # Display the frame in a window
        cv2.imshow('GhostWriter Live Tracker', frame)
        
        # Wait for 1ms for a key press
        # ESC key (27) or 'q' key to exit the loop
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            print("Exiting hand tracking application...")
            break
        if key == ord('c'):
            strokes.clear()
            current_stroke = []
            smoothed_draw_point = None
            if canvas is not None:
                canvas[:] = 0
        if key == ord('u'):
            if current_stroke:
                current_stroke = []
                smoothed_draw_point = None
            elif strokes:
                strokes.pop()
            if canvas is not None:
                redraw_canvas(canvas, strokes)
        if key == ord('h'):
            show_ui = not show_ui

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
