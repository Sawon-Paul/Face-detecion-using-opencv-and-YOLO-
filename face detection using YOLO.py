import cv2
import time
from ultralytics import YOLO
import torch

# --- DROIDCAM CONFIGURATION ---
# IMPORTANT: DroidCam typically uses an HTTP address for its stream.
# Check your DroidCam app for the exact URL. It usually looks like this:
DROIDCAM_IP = "192.168.68.101"
DROIDCAM_PORT = "4747"
# This URL format is common for DroidCam's mobile stream
DROIDCAM_URL = f"http://{DROIDCAM_IP}:{DROIDCAM_PORT}/video"
# ------------------------------

# Check GPU
if not torch.cuda.is_available():
    print("Warning: GPU not detected. YOLO will run on CPU (slower).")
else:
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")

# Load YOLOv11n-face model (pretrained)
model = YOLO("yolov12l-face.pt")

# --- MODIFIED: Open DroidCam stream ---
print(f"Attempting to open DroidCam stream at: {DROIDCAM_URL}")
cap = cv2.VideoCapture(DROIDCAM_URL)

# You may need to remove or adjust these settings for a network stream,
# as the resolution is often determined by the DroidCam settings.
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Check if the stream opened successfully
if not cap.isOpened():
    print("\n--- ERROR ---")
    print(f"Could not open DroidCam stream at {DROIDCAM_URL}")
    print("Please ensure DroidCam is running on your phone, connected to the same Wi-Fi,")
    print("and the IP/Port (192.168.68.101:4747) are correct.")
    print("-----------------\n")
    exit()
else:
    print("DroidCam stream opened successfully.")

prev_time = time.time()
fps = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Stream likely disconnected.")
        break

    # Run YOLOv11 face detection
    # NOTE: Network streams can have higher latency, which might affect FPS.
    results = model(frame)[0]
    boxes = results.boxes.xyxy
    confs = results.boxes.conf

    # Draw boxes and confidence
    for box, conf in zip(boxes, confs):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{conf:.2f}", (x1, max(y1 - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Calculate smooth FPS
    curr_time = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / (curr_time - prev_time))
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Display
    cv2.imshow("YOLOv12l Face Detection", frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()