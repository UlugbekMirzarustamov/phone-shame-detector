import cv2
from ultralytics import YOLO
import time
import subprocess

# Load YOLOv8 nano model — small and fast, downloads automatically first run
model = YOLO('yolov8n.pt')

# COCO class 67 = "cell phone"
PHONE_CLASS_ID = 67
CONFIDENCE_THRESHOLD = 0.5
SECONDS_BEFORE_ALARM = 2  # how long phone must be visible before it screams

cap = cv2.VideoCapture(0)
phone_first_seen = None
alarm_playing = False

def play_alarm():
    # Replace 'chicken.mp3' with your actual sound file's path
    subprocess.Popen(['afplay', 'chicken.mp3'])

print("Watching... press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    phone_detected = False

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id == PHONE_CLASS_ID and conf > CONFIDENCE_THRESHOLD:
                phone_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f'PHONE {conf:.2f}', (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    if phone_detected:
        if phone_first_seen is None:
            phone_first_seen = time.time()
        elif time.time() - phone_first_seen > SECONDS_BEFORE_ALARM and not alarm_playing:
            play_alarm()
            alarm_playing = True
    else:
        phone_first_seen = None
        alarm_playing = False

    cv2.imshow('Phone Shame Detector', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
