MEDIAPIPE TASKS HAND CONTROL

1) Use Python 3.9-3.14 (64-bit recommended).
2) Open a terminal in this folder and install dependencies:

   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt

3) Run:

   python Main.py

The first launch downloads Google's official hand_landmarker.task model into
this folder. Later launches use the local model and do not need to download it
again. An internet connection is required only for the first model download.

Press Q in the webcam window to quit.

MediaPipe version targeted: 1.3.0
API: MediaPipe Tasks / Hand Landmarker, VIDEO running mode.
Official docs: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python
