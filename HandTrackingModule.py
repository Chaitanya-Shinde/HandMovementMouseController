import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# The new MediaPipe Tasks API needs a model file. It is downloaded
# automatically next to this script the first time it runs.
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "hand_landmarker.task")

# Standard 21-point hand skeleton (same as the old mp.solutions HAND_CONNECTIONS)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def _ensure_model(modelPath):
    if not os.path.isfile(modelPath):
        print("Downloading hand_landmarker.task model ...")
        urllib.request.urlretrieve(MODEL_URL, modelPath)
        print("Model saved to", modelPath)
    return modelPath


class handDetector():
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5,
                 modelPath=None):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        modelPath = _ensure_model(modelPath or DEFAULT_MODEL_PATH)
        with open(modelPath, "rb") as f:
            modelBuffer = f.read()

        # mode=False -> video/tracking mode, mode=True -> independent images
        runningMode = (vision.RunningMode.IMAGE if self.mode
                       else vision.RunningMode.VIDEO)

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=modelBuffer),
            running_mode=runningMode,
            num_hands=self.maxHands,
            min_hand_detection_confidence=self.detectionCon,
            min_hand_presence_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

        self.results = None
        self.handLandmarks = []
        self._lastTimestamp = -1

    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mpImage = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=np.ascontiguousarray(imgRGB))

        if self.mode:
            self.results = self.landmarker.detect(mpImage)
        else:
            # VIDEO mode requires strictly increasing timestamps (ms)
            timestamp = int(time.monotonic() * 1000)
            if timestamp <= self._lastTimestamp:
                timestamp = self._lastTimestamp + 1
            self._lastTimestamp = timestamp
            self.results = self.landmarker.detect_for_video(mpImage, timestamp)

        self.handLandmarks = self.results.hand_landmarks if self.results else []

        if draw and self.handLandmarks:
            h, w, c = img.shape
            for handLms in self.handLandmarks:
                points = [(int(lm.x * w), int(lm.y * h)) for lm in handLms]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(img, points[a], points[b], (255, 255, 255), 2)
                for p in points:
                    cv2.circle(img, p, 4, (0, 0, 255), cv2.FILLED)
        return img

    def findPosition(self, img, handNo=0, draw=True, color=(255, 0, 255), z_axis=False):
        lmList = []
        if self.handLandmarks and handNo < len(self.handLandmarks):
            myHand = self.handLandmarks[handNo]
            h, w, c = img.shape
            for id, lm in enumerate(myHand):
                if not z_axis:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append([id, cx, cy])
                else:
                    cx, cy, cz = int(lm.x * w), int(lm.y * h), round(lm.z, 3)
                    lmList.append([id, cx, cy, cz])

                if draw:
                    cv2.circle(img, (cx, cy), 5, color, cv2.FILLED)

        return lmList

    def close(self):
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None


def main():
    pTime = 0
    cTime = 0
    cap = cv2.VideoCapture(0)
    detector = handDetector(maxHands=1)
    while True:
        success, img = cap.read()
        if not success:
            print("Could not read frame from camera")
            break
        img = detector.findHands(img)
        lmList = detector.findPosition(img, z_axis=True, draw=False)
        if len(lmList) != 0:
            print(lmList[4])

        cTime = time.time()
        fps = 1 / (cTime - pTime) if cTime > pTime else 0
        pTime = cTime

        cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3,
                    (255, 0, 255), 3)

        cv2.imshow("Image", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
