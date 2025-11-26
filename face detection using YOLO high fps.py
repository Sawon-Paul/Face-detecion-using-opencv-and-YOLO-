import cv2
import time
import torch
from ultralytics import YOLO
from threading import Thread

# --- DROIDCAM CONFIGURATION ---
DROIDCAM_IP = "192.168.68.101"
DROIDCAM_PORT = "4747"
DROIDCAM_URL = f"http://{DROIDCAM_IP}:{DROIDCAM_PORT}/video"
# For faster inference, use a small input size for the YOLO model
INFERENCE_SIZE = 320 
# Run inference every N frames to boost display FPS (e.g., 3 means 1 inference for every 3 frames)
INFERENCE_SKIP_FRAME = 3
# ------------------------------

class WebcamStream:
    """
    A class that continuously reads frames from the video stream in a separate thread.
    This prevents the main loop from blocking on slow I/O operations (like network streams).
    """
    def __init__(self, src):
        self.vcap = cv2.VideoCapture(src)
        # Set buffer size to 1 to always get the latest frame
        self.vcap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 
        
        if not self.vcap.isOpened():
            # Raise an error instead of letting the main loop continue
            raise IOError(f"Could not open stream: {src}")
            
        # Read first frame to initialize frame attributes
        self.grabbed, self.frame = self.vcap.read()
        self.stopped = False
        self.t = Thread(target=self.update, args=())
        self.t.daemon = True # Thread dies when main thread dies

    def start(self):
        """Starts the frame reading thread."""
        self.t.start()
        return self

    def update(self):
        """Continuously read frames and update the latest frame attribute."""
        while not self.stopped:
            self.grabbed, self.frame = self.vcap.read()
            if not self.grabbed:
                self.stopped = True
                break

    def read(self):
        """Returns the latest frame read by the thread."""
        return self.grabbed, self.frame

    def stop(self):
        """Stops the thread and releases the VideoCapture object."""
        self.stopped = True
        self.t.join()
        self.vcap.release()


# --- Main Application Logic ---

if not torch.cuda.is_available():
    print("Warning: GPU not detected. YOLO will run on CPU (slower).")
else:
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")

# Load the fastest model: YOLOv11 Nano (yolov11n-face.pt)
model = YOLO("yolov12l-face.pt")

# Open DroidCam stream using the multi-threaded class
try:
    print(f"Attempting to open DroidCam stream at: {DROIDCAM_URL}")
    cap = WebcamStream(DROIDCAM_URL).start()
    print("DroidCam stream opened successfully. Starting detection loop...")
except IOError as e:
    print(f"\n--- FATAL ERROR --- \n{e}")
    print("Please check DroidCam app, Wi-Fi connection, IP, and Port.")
    exit()

prev_time = time.time()
fps = 0
frame_count = 0 
# Initialize lists to hold the results between skipped inference frames
boxes, confs = [], [] 

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Stream likely disconnected.")
        break
    
    H, W, _ = frame.shape
    
    # 1. OPTIMIZATION: Only run YOLO inference on a subset of frames
    if frame_count % INFERENCE_SKIP_FRAME == 0:
        
        # 2. OPTIMIZATION: Downscale frame for faster inference
        # Calculate the necessary scaling factor
        scale = INFERENCE_SIZE / max(W, H)
        new_w = int(W * scale)
        new_h = int(H * scale)
        small_frame = cv2.resize(frame, (new_w, new_h))
        
        # 3. OPTIMIZATION: Run YOLO on the downscaled frame with Half-Precision (FP16)
        results = model(small_frame, half=True, verbose=False)[0] 
        
        # Store latest results
        boxes = results.boxes.xyxy
        confs = results.boxes.conf

    # Draw boxes and confidence using the latest stored results
    for box, conf in zip(boxes, confs):
        x1, y1, x2, y2 = map(int, box)
        
        # Rescale coordinates back to the original frame size
        x1 = int(x1 / scale)
        y1 = int(y1 / scale)
        x2 = int(x2 / scale)
        y2 = int(y2 / scale)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{conf:.2f}", (x1, max(y1 - 10, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Calculate smooth FPS
    curr_time = time.time()
    time_diff = curr_time - prev_time
    
    # --- FIX: Check for division by zero ---
    if time_diff > 0:
        # Calculate FPS only if time has elapsed
        fps = 0.9 * fps + 0.1 * (1.0 / time_diff)
    
    prev_time = curr_time
    # ----------------------------------------

    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Display
    cv2.imshow("YOLOv12l Face Detection (High FPS)", frame)
    frame_count += 1

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.stop()
cv2.destroyAllWindows()