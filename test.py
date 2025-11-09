import cv2
import mediapipe as mp
import numpy as np
from math import hypot, atan2, degrees
from google.protobuf.json_format import MessageToDict
import screen_brightness_control as sbc
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

cap = cv2.VideoCapture(0)
mpHands = mp.solutions.hands
hands = mpHands.Hands(min_detection_confidence=0.75)
mpDraw = mp.solutions.drawing_utils

# ---------- Windows replacements for brightness and volume ----------
def set_brightness(level):
    try:
        if level is None:
            return
        v = float(level)
        v = max(0.0, min(1.0, v))
        sbc.set_brightness(int(v * 100))
    except Exception as e:
        print("set_brightness failed:", e)

def set_volume(percent):
    try:
        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = cast(interface, POINTER(IAudioEndpointVolume))
        p = float(percent) / 100.0
        p = max(0.0, min(1.0, p))
        volume.SetMasterVolumeLevelScalar(p, None)
    except Exception as e:
        print("set_volume failed:", e)
# -------------------------------------------------------------------

# Lock states
brightness_locked = False
volume_locked = False
current_brightness = 0
current_volume = 0

# Filter and wave tracking
previous_wrist_x = None
wave_threshold = 50  # minimum x movement to detect wave
grayscale_enabled = False

# Helper: determine which fingers are up
def fingers_up(lmList):
    if not lmList:
        return [0, 0, 0, 0, 0]
    tips = [4, 8, 12, 16, 20]
    fingers = []

    # Thumb (horizontal check)
    fingers.append(1 if lmList[tips[0]][0] > lmList[tips[0] - 1][0] else 0)
    # Other fingers (vertical check)
    for id in range(1, 5):
        fingers.append(1 if lmList[tips[id]][1] < lmList[tips[id] - 2][1] else 0)
    return fingers

# Helper: calculate angle between thumb and index finger
def angle_between_points(p1, p2):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return abs(degrees(atan2(dy, dx)))

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    left_lmList, right_lmList = [], []
    if results.multi_hand_landmarks and results.multi_handedness:
        for i, hand_handedness in enumerate(results.multi_handedness):
            label = MessageToDict(hand_handedness)['classification'][0]['label']
            hand_landmarks = results.multi_hand_landmarks[i]
            h, w, _ = img.shape
            lmList = [[int(lm.x * w), int(lm.y * h)] for lm in hand_landmarks.landmark]
            mpDraw.draw_landmarks(img, hand_landmarks, mpHands.HAND_CONNECTIONS)

            if label == 'Left':
                left_lmList = lmList
            else:
                right_lmList = lmList

    # ---------------- LEFT HAND → BRIGHTNESS ----------------
    if left_lmList:
        fingers = fingers_up(left_lmList)

        # ✌️ Victory sign = Lock brightness
        if fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
            if not brightness_locked:
                brightness_locked = True
                cv2.putText(img, "Brightness Locked", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.waitKey(500)

        # 👍 Thumbs up = Unlock brightness
        elif fingers[0] and not any(fingers[1:]):
            if brightness_locked:
                brightness_locked = False
                cv2.putText(img, "Brightness Unlocked", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.waitKey(500)

        if not brightness_locked:
            x1, y1 = left_lmList[4]
            x2, y2 = left_lmList[8]
            length = hypot(x2 - x1, y2 - y1)
            brightness = np.interp(length, [15, 200], [0, 1])
            set_brightness(brightness)
            current_brightness = brightness

    cv2.putText(img, f"Brightness: {int(current_brightness*100)}% {'[LOCKED]' if brightness_locked else ''}",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # ---------------- RIGHT HAND → VOLUME & Filters ----------------
    filter_enabled = None  # None=no filter, "box"=box blur, "gauss"=gaussian
    if right_lmList:
        fingers = fingers_up(right_lmList)

        # ✌️ Victory sign = Lock volume
        if fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
            if not volume_locked:
                volume_locked = True
                cv2.putText(img, "Volume Locked", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.waitKey(500)

        # 👍 Thumbs up = Unlock volume
        elif fingers[0] and not any(fingers[1:]):
            if volume_locked:
                volume_locked = False
                cv2.putText(img, "Volume Unlocked", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.waitKey(500)

        # Update volume if not locked
        if not volume_locked:
            x1, y1 = right_lmList[4]
            x2, y2 = right_lmList[8]
            length = hypot(x2 - x1, y2 - y1)
            volume = np.interp(length, [15, 200], [0, 100])
            set_volume(volume)
            current_volume = volume

        # ---------------- Gesture-based Filters ----------------
        # Only index finger up → Box filter
        if fingers[1] and not fingers[0] and not fingers[2] and not fingers[3] and not fingers[4]:
            filter_enabled = "box"

        # Thumb + index finger at ~90° → Gaussian filter
        elif fingers[0] and fingers[1] and not any(fingers[2:]):
            angle = angle_between_points(right_lmList[4], right_lmList[8])
            if 70 <= angle <= 110:  # roughly 90°
                filter_enabled = "gauss"

        # ---------------- Horizontal Wave for Grayscale ----------------
        wrist_x = right_lmList[0][0]
        if previous_wrist_x is not None:
            diff = wrist_x - previous_wrist_x
            if diff < -wave_threshold:  # right → left
                grayscale_enabled = True
            elif diff > wave_threshold:  # left → right
                grayscale_enabled = False
        previous_wrist_x = wrist_x

    cv2.putText(img, f"Volume: {int(current_volume)}% {'[LOCKED]' if volume_locked else ''}",
                (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Apply filters
    display_img = img.copy()
    if filter_enabled == "box":
        display_img = cv2.blur(display_img, (15, 15))
        cv2.putText(display_img, "Box Filter Applied", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    elif filter_enabled == "gauss":
        display_img = cv2.GaussianBlur(display_img, (15, 15), 0)
        cv2.putText(display_img, "Gaussian Filter Applied", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Apply grayscale if enabled
    if grayscale_enabled:
        display_img = cv2.cvtColor(display_img, cv2.COLOR_BGR2GRAY)
        display_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
        cv2.putText(display_img, "Grayscale Applied", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Hand Control", display_img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
