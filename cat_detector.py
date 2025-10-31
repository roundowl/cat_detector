import sentry_sdk
import dotenv

sentry_dsn: str = dotenv.get_key(".env", "SENTRY_DSN") or ""
sentry_sdk.init(
    dsn=sentry_dsn,
    # Add data like request headers and IP for users,
    # see https://docs.sentry.io/platforms/python/data-management/data-collected/ for more info
    send_default_pii=True,
    release="cat_detector@1.0.0",
)

from typing import Any
from ultralytics import YOLOE
import cv2
import dirigera
import httpx
import io
import json
import signal
import threading
import time

# Global flag for thread control
running = True

def signal_handler(signum, frame):
    global running
    print("\nReceived signal to terminate. Shutting down gracefully...")
    running = False

# Register signal handlers
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

# Load credentials from .env
ikea_token: str = dotenv.get_key(".env", "IKEA_TOKEN") or ""
assert ikea_token, "IKEA_TOKEN not found in .env"
hub_open_close_sensor_id: str = dotenv.get_key(".env", "HUB_OPEN_CLOSE_SENSOR_ID") or ""
assert hub_open_close_sensor_id, "HUB_OPEN_CLOSE_SENSOR_ID not found in .env"
hub_open_close_sensor_ip: str = dotenv.get_key(".env", "HUB_OPEN_CLOSE_SENSOR_IP") or ""
assert hub_open_close_sensor_ip, "HUB_OPEN_CLOSE_SENSOR_IP not found in .env"
rtsp_user: str = dotenv.get_key(".env", "RTSP_USERNAME") or ""
assert rtsp_user, "RTSP_USERNAME not found in .env"
rtsp_pass: str = dotenv.get_key(".env", "RTSP_PASSWORD") or ""
assert rtsp_pass, "RTSP_PASSWORD not found in .env"
rtsp_ip: str = dotenv.get_key(".env", "RTSP_IP") or ""
assert rtsp_ip, "RTSP_IP not found in .env"
rtsp_port: str = dotenv.get_key(".env", "RTSP_PORT") or ""
assert rtsp_port, "RTSP_PORT not found in .env"
rtsp_path: str = dotenv.get_key(".env", "RTSP_PATH") or ""
assert rtsp_path, "RTSP_PATH not found in .env"
telegram_token: str = dotenv.get_key(".env", "TELEGRAM_BOT_TOKEN") or ""
assert telegram_token, "TELEGRAM_BOT_TOKEN not found in .env"
telegram_chat_id: str = dotenv.get_key(".env", "TELEGRAM_CHAT_ID") or ""
assert telegram_chat_id, "TELEGRAM_CHAT_ID not found in .env"

rtsp_url = f"rtsp://{rtsp_user}:{rtsp_pass}@{rtsp_ip}:{rtsp_port}/{rtsp_path}"

latest_frame = None
cat_spotted = False
frame_lock = threading.Lock()

def dirigera_on_open(ws: Any, message: str):
    global cat_spotted

    hub = dirigera.Hub(token=ikea_token, ip_address=hub_open_close_sensor_ip)
    open_close_sensor = hub.get_open_close_by_id(hub_open_close_sensor_id)

    message_dict = json.loads(message)
    data = message_dict["data"]
    if data["id"] == open_close_sensor.id:
        status = open_close_sensor.reload()
        if status.attributes.is_open:
            cat_spotted = False
        print(f"{message_dict['type']} event on {open_close_sensor.attributes.custom_name}, attributes: {data['attributes']}")

def notify_everything(result):
    boxes = result.boxes
    if len(boxes) == 0:
        return
    else:
        label = "unknown"
        conf = 0.0
    # Convert resized PIL image back to OpenCV format
    annotated_frame = cv2.cvtColor(result.orig_img, cv2.COLOR_RGB2BGR)
    for box in boxes:
        cls_id = int(box.cls[0])
        label = result.names[cls_id]
        if label in ["cat", "dog"]:
            conf = float(box.conf[0] * 100)
        else:
            continue
        w, h = int(box.xywh[0][2]), int(box.xywh[0][3])
        x0, y0 = int(box.xywh[0][0] - w/2), int(box.xywh[0][1] - h/2)
        x1, y1 = int(box.xywh[0][0] + w/2), int(box.xywh[0][1] + h/2)
        try:
            cv2.rectangle(
                annotated_frame,
                (x0, y0),
                (x1, y1),
                (0, 255, 0),
                2
                )
            cv2.putText(
                annotated_frame,
                f"{label} {conf:.2f}",
                (x0, y0 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )
        except Exception as e:
            print(e)

    # Encode image to memory buffer
    _, buffer = cv2.imencode(".jpg", annotated_frame)
    image_bytes = io.BytesIO(buffer)

    response = httpx.post(
        f"https://api.telegram.org/bot{telegram_token}/sendPhoto",
        data={"chat_id": telegram_chat_id, "caption": f"There's a {label} on the balcony! I'm {conf:.2f}% sure!"},
        files={"photo": ("cat.jpg", image_bytes.getvalue(), "image/jpeg")},
        timeout=10
    )

    if response.status_code == 200:
        print("📤 Sent detection to Telegram")
    else:
        sentry_sdk.capture_message("Failed to send detection to Telegram")
        print("❌ Failed to send to Telegram:", response.text)

def has_changed(new_frame, old_frame, threshold=50):
    diff = 255 - cv2.absdiff(new_frame, old_frame)
    ret, thresh = cv2.threshold(diff,127,255,cv2.THRESH_BINARY_INV)
    non_zero_count = cv2.countNonZero(cv2.cvtColor(thresh, cv2.COLOR_BGR2GRAY))
    return non_zero_count > threshold

def capture_thread():
    global latest_frame, running
    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        sentry_sdk.capture_message("Failed to open RTSP stream")
        print("❌ Failed to open RTSP stream")
        return
    print("Capturing cats")
    while running:
        ret, frame = cap.read()
        if ret:
            # Optionally resize here to reduce load on processing
            frame_resized = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            with frame_lock:
                latest_frame = frame_resized
        else:
            sentry_sdk.capture_message("Failed to read frame from RTSP stream")
            print("⚠️ Failed to read frame")
            cap.release()
            del cap
            cap = cv2.VideoCapture(rtsp_url)
            time.sleep(1)

def processing_thread():
    global latest_frame, cat_spotted, running
    print("Loading model", flush=True)
    model = YOLOE("yoloe-11s-seg.pt")
    names = ["cat", "dog"]
    print("Setting up model classes", flush=True)
    model.set_classes(names, model.get_text_pe(names))
    print("Model classes set up complete", flush=True)
    cat_spotted = False

    last_processed_frame = None
    print("Processing cats", flush=True)

    while running:
        with frame_lock:
            frame = latest_frame.copy() if latest_frame is not None else None

        if frame is not None:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if last_processed_frame is None or has_changed(frame, last_processed_frame):
                # if not open_close_sensor.attributes.is_open:
                result = model(frame, verbose=True)[0]
                for det in result.boxes:
                    if det.conf[0] > 0.5:  # Confidence threshold
                        cls_id = int(det.cls[0])
                        label = result.names[cls_id]
                        if label in ["cat", "dog"]:
                            if not cat_spotted:
                                notify_everything(result)
                            cat_spotted = True
                # else:
                  #  cat_spotted = False
                last_processed_frame = frame
            else:
                time.sleep(1)

        else:
            print("Waiting for frame...")
            time.sleep(1)

        time.sleep(1)

# Start threads
t1 = threading.Thread(target=capture_thread, daemon=True)
t2 = threading.Thread(target=processing_thread, daemon=True)

try:
    t1.start()
    t2.start()
    
    while running:
        time.sleep(1)
        if not t1.is_alive() or not t2.is_alive():
            print("One of the threads has died unexpectedly.")
            break

except KeyboardInterrupt:
    print("\nReceived keyboard interrupt. Shutting down...")
except Exception as e:
    print(f"An error occurred: {e}")
    sentry_sdk.capture_exception(e)
finally:
    running = False
    print("Waiting for threads to finish...")
    # Give threads a chance to terminate gracefully
    t1.join(timeout=5)
    t2.join(timeout=5)
    print("Shutdown complete.")
