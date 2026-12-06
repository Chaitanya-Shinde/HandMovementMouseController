import cv2
import time
import pyautogui
import HandTrackingModule as htm

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0          # remove pyautogui's built-in 0.1s delay after every call

# ---------------- Settings ----------------
# Camera flip: 0 = vertical, 1 = horizontal mirror, -1 = both, None = no flip.
# -1 fixes the upside-down feed AND mirrors it so the cursor moves the natural way.
# If left/right feels reversed, try 0.
FLIP_CODE = 1

wCam, hCam = 640, 480
margin = 0.1                 # green box margin (fraction of frame)
alpha = 0.3                  # cursor smoothing: follow speed for fast movements (max)

# Cursor damping
damp_min = 0.08              # follow speed for tiny movements (lower = heavier damping)
fast_dist = 300              # screen-pixel distance at which the full `alpha` speed is used
deadzone = 4                 # ignore movements smaller than this many screen pixels
click_threshold = 0.3        # seconds: shorter pinch = click, longer = drag
pinch_distance = 60          # px: fingertip distance that counts as a pinch
landmark_timeout = 0.5       # seconds without a hand before everything resets

# Scroll
scroll_smooth_factor = 0.25
scroll_cooldown = 0.05
base_speed = 40
max_speed = 200

# ---------------- Camera ----------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, wCam)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hCam)

frame_width = frame_height = None
for _ in range(30):                      # camera can need a few frames to warm up
    ok, first = cap.read()
    if ok and first is not None:
        frame_height, frame_width = first.shape[:2]
        break
if frame_width is None:
    print("Could not read frame from camera")
    cap.release()
    raise SystemExit(1)

screen_width, screen_height = pyautogui.size()

box_x1, box_y1 = int(margin * frame_width), int(margin * frame_height)
box_x2, box_y2 = int((1 - margin) * frame_width), int((1 - margin) * frame_height)
box_width, box_height = box_x2 - box_x1, box_y2 - box_y1
box_center_x = (box_x1 + box_x2) // 2
box_center_y = (box_y1 + box_y2) // 2
max_distance = box_height // 2

detector = htm.handDetector(maxHands=1, detectionCon=0.5, trackCon=0.5)


def map_to_screen(x, y):
    """Maps thumb position in the green box to the screen, with extra offset toward the edges."""
    is_left = x < box_center_x
    is_top = y < box_center_y

    x_ratio = abs(x - box_center_x) / (box_width / 2)    # 0 to 1
    y_ratio = abs(y - box_center_y) / (box_height / 2)   # 0 to 1

    max_offset_x = 300
    max_offset_y = 300
    offset_x = int(max_offset_x * x_ratio)
    offset_y = int(max_offset_y * y_ratio)

    if is_left:
        offset_x = -offset_x
    if is_top:
        offset_y = -offset_y

    screen_x = int(((x - box_x1) / box_width) * screen_width)
    screen_y = int(((y - box_y1) / box_height) * screen_height)

    screen_x += offset_x
    screen_y += offset_y

    screen_x = max(0, min(screen_width - 1, screen_x))
    screen_y = max(0, min(screen_height - 1, screen_y))
    return screen_x, screen_y


def calculate_distance(p1, p2):
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return (dx * dx + dy * dy) ** 0.5


# ---------------- State ----------------
is_dragging = False
pinch_start_time = None
prev_x, prev_y = None, None

target_scroll_speed = 0
current_scroll_speed = 0
is_scrolling = False
last_scroll_time = 0

last_landmark_time = 0
prev_time = 0
last_fps_update = 0
fps_display = 0
fps_update_interval = 0.5

try:
    while True:
        ret, img = cap.read()
        if not ret or img is None:
            print("Could not read frame from camera")
            break

        curr_time = time.time()

        if FLIP_CODE is not None:
            img = cv2.flip(img, FLIP_CODE)

        img = detector.findHands(img)
        lmList = detector.findPosition(img, draw=False)
        cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (0, 255, 0), 2)

        if len(lmList) != 0:
            last_landmark_time = curr_time

            thumb_tip = (lmList[4][1], lmList[4][2])
            index_tip = (lmList[8][1], lmList[8][2])
            middle_tip = (lmList[12][1], lmList[12][2])
            ring_tip = (lmList[16][1], lmList[16][2])

            thumb_in_box = (box_x1 <= thumb_tip[0] <= box_x2 and
                            box_y1 <= thumb_tip[1] <= box_y2)

            if thumb_in_box:
                # ---------- Cursor: thumb inside the green box ----------
                screen_x, screen_y = map_to_screen(thumb_tip[0], thumb_tip[1])

                # Smoothing + damping: heavy damping for small/slow movements,
                # up to `alpha` follow speed for large/fast ones, plus a dead zone.
                if prev_x is None or prev_y is None:
                    prev_x, prev_y = float(screen_x), float(screen_y)
                else:
                    dist = calculate_distance((screen_x, screen_y), (prev_x, prev_y))
                    if dist > deadzone:
                        t = min(dist / fast_dist, 1.0)
                        a = damp_min + (alpha - damp_min) * t
                        prev_x += (screen_x - prev_x) * a
                        prev_y += (screen_y - prev_y) * a

                pyautogui.moveTo(int(prev_x), int(prev_y))

                # ---------- Thumb + index: click / drag ----------
                pinch_detected = calculate_distance(thumb_tip, index_tip) < pinch_distance

                if pinch_detected:
                    if pinch_start_time is None:
                        pinch_start_time = curr_time

                    if (curr_time - pinch_start_time) > click_threshold and not is_dragging:
                        pyautogui.mouseDown()
                        is_dragging = True
                else:
                    if is_dragging:
                        pyautogui.mouseUp()
                        is_dragging = False
                    elif pinch_start_time is not None and \
                            curr_time - pinch_start_time <= click_threshold:
                        pyautogui.click()
                    pinch_start_time = None

                if not is_dragging:
                    # ---------- Thumb + middle: right click ----------
                    if calculate_distance(thumb_tip, middle_tip) < pinch_distance:
                        pyautogui.rightClick()
                        time.sleep(0.2)   # prevent repeated right clicks

                    # ---------- Thumb + ring: scroll ----------
                    scroll_gesture_active = calculate_distance(thumb_tip, ring_tip) < pinch_distance

                    if scroll_gesture_active and box_x1 <= ring_tip[0] <= box_x2 \
                            and box_y1 <= ring_tip[1] <= box_y2:
                        is_scrolling = True
                        distance = abs(thumb_tip[1] - box_center_y)
                        scroll_factor = min(1.0, distance / max_distance)
                        raw_speed = base_speed + (scroll_factor ** 1.5) * (max_speed - base_speed)
                        # thumb above center -> scroll up, below center -> scroll down
                        target_scroll_speed = -raw_speed if thumb_tip[1] > box_center_y else raw_speed
                    else:
                        is_scrolling = False
                        target_scroll_speed = 0
                        current_scroll_speed = 0
                else:
                    is_scrolling = False
                    target_scroll_speed = 0
                    current_scroll_speed = 0
            else:
                # Thumb left the green box: no actions, make sure nothing stays held
                if is_dragging:
                    pyautogui.mouseUp()
                    is_dragging = False
                pinch_start_time = None
                is_scrolling = False
                target_scroll_speed = 0
                current_scroll_speed = 0
        else:
            # No hand in this frame
            is_scrolling = False
            target_scroll_speed = 0
            current_scroll_speed = 0

        # Hand missing for too long: reset everything
        if curr_time - last_landmark_time >= landmark_timeout:
            prev_x, prev_y = None, None
            pinch_start_time = None
            if is_dragging:
                pyautogui.mouseUp()
                is_dragging = False
            is_scrolling = False
            target_scroll_speed = 0
            current_scroll_speed = 0

        # Smooth scroll speed and apply it
        if is_scrolling and target_scroll_speed != current_scroll_speed:
            current_scroll_speed += (target_scroll_speed - current_scroll_speed) * scroll_smooth_factor

        if abs(current_scroll_speed) > 0.5 and curr_time - last_scroll_time > scroll_cooldown:
            sign = 1 if current_scroll_speed > 0 else -1
            scroll_amount = int(sign * max(1, abs(current_scroll_speed) / 5))
            pyautogui.scroll(scroll_amount)
            last_scroll_time = curr_time

        # FPS
        if curr_time - last_fps_update > fps_update_interval:
            fps_display = 1 / (curr_time - prev_time) if prev_time > 0 and curr_time > prev_time else 0
            last_fps_update = curr_time
        prev_time = curr_time

        cv2.putText(img, f"FPS: {int(fps_display)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        if is_scrolling or abs(current_scroll_speed) > 1:
            cv2.putText(img, f"Scroll: {int(current_scroll_speed)}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow('Hand LiveFeed', img)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):     # ESC or q to exit
            break
finally:
    if is_dragging:
        pyautogui.mouseUp()
    detector.close()
    cap.release()
    cv2.destroyAllWindows()
