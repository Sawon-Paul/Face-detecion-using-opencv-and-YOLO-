import cv2
import time

# --- DROIDCAM CONFIGURATION ---
# IMPORTANT: DroidCam typically uses an HTTP address for its stream.
# Check your DroidCam app for the exact URL. It usually looks like this:
DROIDCAM_IP = "192.168.68.101"
DROIDCAM_PORT = "4747"
# This URL format is common for DroidCam's mobile stream
DROIDCAM_URL = f"http://{DROIDCAM_IP}:{DROIDCAM_PORT}/video"
# ------------------------------


# Load DNN face detector
face_net = cv2.dnn.readNetFromCaffe(
    "deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel"
)

# Start camera
camera = cv2.VideoCapture(DROIDCAM_URL)
if not camera.isOpened():
    print("Error: Cannot open camera.")
    exit()

# Optional: Set camera resolution (improve FPS)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

prev_time = time.time()
fps = 0

while True:
    ret, frame = camera.read()
    if not ret:
        print("Failed to grab frame.")
        break

    (h, w) = frame.shape[:2]

    # Prepare blob for DNN
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )

    face_net.setInput(blob)
    detections = face_net.forward()

    # Draw bounding boxes for all faces
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence < 0.6:
            continue

        box = detections[0, 0, i, 3:7] * [w, h, w, h]
        (x1, y1, x2, y2) = box.astype("int")

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Show confidence
        cv2.putText(
            frame,
            f"{int(confidence*100)}%",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    # Smooth FPS calculation
    current_time = time.time()
    fps = 0.9 * fps + 0.1 * (1 / (current_time - prev_time))
    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2,
    )

    cv2.imshow("Face Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
