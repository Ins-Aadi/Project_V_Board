import cv2
import mediapipe as mp
import numpy as np
import time

USE_PYAUTOGUI = True
try:
    if USE_PYAUTOGUI:
        import pyautogui
except Exception as e:
    print("pyautogui not available. Set USE_PYAUTOGUI = False if you don't want real key events.")
    USE_PYAUTOGUI = False

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

KEYS = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM"),
    ["SPACE"]
]

KEY_W = 70
KEY_H = 70
OFFSET_X = 60
OFFSET_Y = 100
GAP = 10

PINCH_THRESHOLD = 0.04 
PRESS_COOLDOWN = 0.45   

last_press_time = {}
selected_key = None

def build_key_positions():
    """Return list of keys with their bounding boxes and labels."""
    key_positions = []
    y = OFFSET_Y
    for row_idx, row in enumerate(KEYS):
        x = OFFSET_X + (10 - len(row)) * (KEY_W // 2) if row_idx < 3 else OFFSET_X
        for k in row:
            key_positions.append({
                "label": k,
                "x": int(x),
                "y": int(y),
                "w": KEY_W if k != "SPACE" else (KEY_W * 7 + GAP * 6),
                "h": KEY_H
            })
            x += KEY_W + GAP if k != "SPACE" else (KEY_W * 7 + GAP * 6) + GAP
        y += KEY_H + GAP
    return key_positions

KEY_POSITIONS = build_key_positions()

def draw_keyboard(img):
    for kp in KEY_POSITIONS:
        x, y, w, h = kp["x"], kp["y"], kp["w"], kp["h"]
        cv2.rectangle(img, (x, y), (x + w, y + h), (200, 200, 200), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (100, 100, 100), 2)
        label = kp["label"]
        font_scale = 0.8 if len(label) == 1 else 0.6
        cv2.putText(img, label, (x + 10, y + int(h*0.66)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (10,10,10), 2)

def point_over_key(px, py, key):
    return key["x"] <= px <= key["x"] + key["w"] and key["y"] <= py <= key["y"] + key["h"]

def normalized_distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def send_key(label):
    global last_press_time
    now = time.time()
    last = last_press_time.get(label, 0)
    if now - last < PRESS_COOLDOWN:
        return False
    last_press_time[label] = now

    if USE_PYAUTOGUI:
        if label == "SPACE":
            pyautogui.press("space")
        else:
            pyautogui.press(label.lower())
    print(f"Pressed: {label}")
    return True

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Unable to open webcam")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    hands = mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6, max_num_hands=1)

    global selected_key
    last_hover = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1) 
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        draw_keyboard(frame)

        index_tip_px = None
        thumb_tip_px = None
        middle_tip_px = None

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            lm = hand.landmark
            index_tip = (lm[8].x, lm[8].y)   
            thumb_tip = (lm[4].x, lm[4].y)   
            middle_tip = (lm[12].x, lm[12].y)
            index_tip_px = (int(index_tip[0] * w), int(index_tip[1] * h))
            thumb_tip_px = (int(thumb_tip[0] * w), int(thumb_tip[1] * h))
            middle_tip_px = (int(middle_tip[0] * w), int(middle_tip[1] * h))
            cv2.circle(frame, index_tip_px, 8, (0, 255, 0), -1)
            cv2.circle(frame, thumb_tip_px, 6, (0, 200, 200), -1)
            hover = None
            for kp in KEY_POSITIONS:
                if point_over_key(index_tip_px[0], index_tip_px[1], kp):
                    hover = kp
                    break
            if hover:
                x, y, w_k, h_k = hover['x'], hover['y'], hover['w'], hover['h']
                cv2.rectangle(frame, (x, y), (x + w_k, y + h_k), (0, 180, 255), -1)
                cv2.putText(frame, hover['label'], (x + 10, y + int(h_k*0.66)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (5,5,5), 2)
                cv2.circle(frame, index_tip_px, 8, (0, 0, 0), -1)
            d_pinch = normalized_distance(index_tip, thumb_tip)
            d_idx_mid = normalized_distance(index_tip, middle_tip)
            is_press = False
            if d_pinch < PINCH_THRESHOLD:
                is_press = True
            elif d_idx_mid < PINCH_THRESHOLD * 1.3:
                is_press = True

            if hover and is_press:
                x, y, w_k, h_k = hover['x'], hover['y'], hover['w'], hover['h']
                cv2.rectangle(frame, (x, y), (x + w_k, y + h_k), (0, 120, 0), -1)
                cv2.putText(frame, hover['label'], (x + 10, y + int(h_k*0.66)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                label = hover['label']
                if send_key(label):
                    cv2.circle(frame, index_tip_px, 18, (0, 255, 0), 2)
                    time.sleep(0.06)

        cv2.rectangle(frame, (10, 10), (440, 60), (30,30,30), -1)
        cv2.putText(frame, "Virtual Keyboard: Hover with index, pinch (index+thumb) to press", (20, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 1, cv2.LINE_AA)

        cv2.imshow("Virtual Keyboard - Finger Tracking", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27: 
            break

    hands.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
