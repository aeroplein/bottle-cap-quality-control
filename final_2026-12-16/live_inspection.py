"""Run the cap inspection model from Arduino triggers and route each cap."""

import argparse
import base64
import csv
import json
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Condition, Event, Thread
from time import monotonic, sleep

from PIL import Image

from inspection import (
    LIVE_CAMERA_PAUSE, LIVE_CAMERA_STATE, LIVE_EVENTS, LIVE_LAST_DECISION, LIVE_MODEL_STATE, LIVE_PREVIEW_PORT,
    LIVE_STATUS, InspectionService, encode_jpeg, PERFORMANCE_CSV,
)

TIMING_FIELDS = (
    "frame_wait", "cap_check", "retry_wait", "camera_paused", "model_load",
    "model_decision", "other", "total", "serial_write",
)
EVENT_FIELDS = (
    "event_at", "triggered_at", "state", "port", "frame_count", "score", "threshold", "command",
    *(f"{stage}_ms" for stage in TIMING_FIELDS),
)


def publish_status(state, **details):
    snapshot = {"state": state,
                "updated_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                **details}
    publish_file(LIVE_STATUS, json.dumps(snapshot).encode("utf-8"))
    if state in {"ok", "defect"}:
        decision = {key: value for key, value in snapshot.items() if key != "frame"}
        publish_file(LIVE_LAST_DECISION, json.dumps(decision).encode("utf-8"))
    try:
        with LIVE_EVENTS.open("a", newline="", encoding="utf-8-sig") as output:
            writer = csv.DictWriter(output, fieldnames=EVENT_FIELDS)
            if output.tell() == 0:
                writer.writeheader()
            timings = details.get("timings_ms", {})
            event = {key: snapshot.get(key, "") for key in EVENT_FIELDS}
            event["event_at"] = snapshot["updated_at"]
            event.update({f"{stage}_ms": timings.get(stage, "") for stage in TIMING_FIELDS})
            writer.writerow(event)
    except OSError as exc:
        print(f"Denetim olayı CSV'ye yazılamadı: {exc}", flush=True)


def publish_file(path, data):
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            output.write(data)
        for delay in (0.02, 0.04, 0.08, 0.16, 0):
            try:
                temporary.replace(path)
                return True
            except PermissionError:
                if not delay:
                    raise
                sleep(delay)
    except OSError as exc:
        print(f"Durum dosyası güncellenemedi ({path.name}): {exc}", flush=True)
        return False
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def capture_image(camera):
    import cv2

    ok, frame = camera.read()
    if not ok or frame is None:
        raise RuntimeError("Could not read a camera frame.")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def preview_jpeg(image):
    preview = image.copy()
    preview.thumbnail((480, 360))
    return encode_jpeg(preview, quality=68)


def inspection_frame(image):
    display_image = image.copy()
    display_image.thumbnail((640, 480))
    return base64.b64encode(encode_jpeg(display_image)).decode("ascii")


def preview_server(feed):
    class PreviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/snapshot.jpg":
                self.send_snapshot()
                return
            if path != "/camera.mjpg":
                self.send_error(404)
                return
            self.connection.settimeout(2)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            previous = None
            try:
                while not feed.stop.is_set() and not feed.error:
                    with feed.changed:
                        feed.changed.wait_for(
                            lambda: feed.stop.is_set() or feed.error
                            or (feed.preview is not None and feed.preview is not previous
                                and not LIVE_CAMERA_PAUSE.is_file()),
                            timeout=0.25,
                        )
                        current = feed.preview
                    if current is None or current is previous or LIVE_CAMERA_PAUSE.is_file():
                        continue
                    _, jpeg = current
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                     + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                                     + jpeg + b"\r\n")
                    previous = current
            except OSError:
                pass

        def send_snapshot(self):
            try:
                image = feed.frame_after(monotonic(), timeout=2)
            except RuntimeError:
                image = None
            if image is None or LIVE_CAMERA_PAUSE.is_file():
                self.send_error(503, "Camera unavailable")
                return
            jpeg = encode_jpeg(image, quality=95)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(jpeg)
            except OSError:
                pass

    return ThreadingHTTPServer(("127.0.0.1", LIVE_PREVIEW_PORT), PreviewHandler)


class CameraFeed:
    """Own the camera on one thread and share only the latest frame."""

    def __init__(self, camera, index):
        self.camera = camera
        self.index = index
        self.stop = Event()
        self.changed = Condition()
        self.latest = None
        self.preview = None
        self.error = None

    def frame_after(self, started, timeout=None):
        deadline = None if timeout is None else monotonic() + timeout
        with self.changed:
            while not self.stop.is_set() and not LIVE_CAMERA_PAUSE.is_file():
                if self.error:
                    raise RuntimeError(str(self.error)) from self.error
                if self.latest and self.latest[0] >= started:
                    return self.latest[1]
                if deadline is not None and monotonic() >= deadline:
                    break
                self.changed.wait(timeout=0.05)
        return None

    def run(self):
        state = None
        next_preview = 0
        sample_start = monotonic()
        frames = previews = 0
        try:
            while not self.stop.is_set():
                if LIVE_CAMERA_PAUSE.is_file():
                    sample_start = monotonic()
                    frames = previews = 0
                    if self.camera.isOpened():
                        self.camera.release()
                    if state != "paused":
                        with self.changed:
                            self.latest = None
                            self.preview = None
                            self.changed.notify_all()
                        publish_file(LIVE_CAMERA_STATE, b"paused")
                        state = "paused"
                    self.stop.wait(0.02)
                    continue
                if not self.camera.isOpened():
                    publish_file(LIVE_CAMERA_STATE, b"opening")
                    if not self.camera.open(self.index):
                        raise RuntimeError(f"Could not open camera ({self.index}).")
                    state = "opening"
                started = monotonic()
                if LIVE_CAMERA_PAUSE.is_file():
                    continue
                image = capture_image(self.camera)
                if LIVE_CAMERA_PAUSE.is_file() or self.stop.is_set():
                    continue
                frames += 1
                with self.changed:
                    self.latest = (started, image)
                    self.changed.notify_all()
                if state != "ready" or started >= next_preview:
                    jpeg = preview_jpeg(image)
                    with self.changed:
                        if not LIVE_CAMERA_PAUSE.is_file():
                            self.preview = (started, jpeg)
                            previews += 1
                            self.changed.notify_all()
                    next_preview = started + 0.05
                if state != "ready" and publish_file(LIVE_CAMERA_STATE, b"ready"):
                    state = "ready"
                now = monotonic()
                interval = now - sample_start
                if interval >= 1:
                    try:
                        with PERFORMANCE_CSV.open("a", newline="", encoding="utf-8-sig") as output:
                            writer = csv.writer(output)
                            if output.tell() == 0:
                                writer.writerow(("timestamp", "camera_index", "sample_s", "camera_fps", "preview_fps"))
                            writer.writerow((datetime.now().astimezone().isoformat(timespec="milliseconds"),
                                             self.index, round(interval, 3),
                                             round(frames / interval, 2), round(previews / interval, 2)))
                    except OSError as exc:
                        print(f"FPS CSV'ye yazılamadı: {exc}", flush=True)
                    sample_start = now
                    frames = previews = 0
        except Exception as exc:
            with self.changed:
                self.error = exc
                self.changed.notify_all()
            publish_file(LIVE_CAMERA_STATE, b"error")
        finally:
            self.camera.release()
            if self.error is None:
                publish_file(LIVE_CAMERA_STATE, b"stopped")


def has_centered_cap(image):
    """Accept the overhead view or a supported oval in the angled ramp view."""
    if _has_round_cap(image):
        return True
    if min(image.size) < 64:
        return False
    import numpy as np
    from experiments.rampa_kapak_kirp import crop_box

    # On this ramp the translucent green insert is visible inside the rim.
    # Rails alone can score highly in the model's ellipse search.
    red, green, blue = np.asarray(image.convert('RGB').resize((160, 120)),
                                  dtype=np.int16).transpose(2, 0, 1)
    insert = (green > red) & (2 * green - red - blue > 8)
    if not .05 <= insert.mean() <= .45:
        return False
    box, support, clipped = crop_box(image)
    if clipped or support < 23:
        return False
    left, top, right, bottom = box
    x0, x1 = left * 160 // image.width, right * 160 // image.width
    y0, y1 = top * 120 // image.height, bottom * 120 // image.height
    region = insert[y0:y1, x0:x1]
    return bool(region.size and region.mean() >= .20
                and region.sum() >= .75 * insert.sum())


def _has_round_cap(image):
    """Look for the circular rim of a top-down cap in the inspection area."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    short_side = min(height, width)
    if short_side < 64:
        return False
    if short_side > 480:
        scale = 480 / short_side
        gray = cv2.resize(gray, (round(width * scale), round(height * scale)),
                          interpolation=cv2.INTER_AREA)
        height, width = gray.shape
        short_side = min(height, width)

    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (5, 5), 0), cv2.HOUGH_GRADIENT,
        dp=1.2, minDist=short_side // 4, param1=100, param2=35,
        minRadius=round(short_side * 0.12), maxRadius=round(short_side * 0.46),
    )
    if circles is None:
        return False
    return any(
        abs(x - width / 2) <= width * 0.15
        and abs(y - height / 2) <= height * 0.15
        and radius <= min(x, y, width - x, height - y)
        for x, y, radius in circles[0]
    )


def preload_model(service):
    try:
        if not service.available:
            raise RuntimeError(f"Model dosyası bulunamadı: {service.checkpoint}")
        if not service.checkpoint.with_name("training.json").is_file():
            raise RuntimeError("Model eşiği için checkpoint yanında training.json gerekli.")
        service.load_model()
    except Exception as exc:
        publish_file(LIVE_MODEL_STATE, b"error")
        print(f"Model yüklenemedi: {exc}", flush=True)
        raise
    publish_file(LIVE_MODEL_STATE, b"ready")
    print("Model hazır.", flush=True)


def run_inspections(connection, service, feed, ok_command, model_ready=None):
    commands = {"ok": ok_command, "defect": b"0" if ok_command == b"1" else b"1"}
    partial = b""
    while True:
        if feed.error:
            raise RuntimeError(str(feed.error)) from feed.error
        partial += connection.readline()
        message = b""
        if partial.endswith(b"\n"):
            message, partial = partial.strip(), b""
        if message != b"TETIK":
            continue

        triggered = started = monotonic()
        timings = dict(frame_wait=0.0, cap_check=0.0, retry_wait=0.0, camera_paused=0.0)
        frame_count = 0
        triggered_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
        publish_status("triggered", triggered_at=triggered_at)
        retrying = False
        while True:
            phase_start = monotonic()
            image = feed.frame_after(started)
            timings["frame_wait"] += monotonic() - phase_start
            if image is None:
                phase_start = monotonic()
                publish_status("camera_paused", triggered_at=triggered_at)
                while LIVE_CAMERA_PAUSE.is_file():
                    if feed.error:
                        raise RuntimeError(str(feed.error)) from feed.error
                    # Check the port without consuming a pending serial message.
                    _ = connection.in_waiting
                    sleep(0.025)
                started = monotonic()
                timings["camera_paused"] += started - phase_start
                publish_status("triggered", triggered_at=triggered_at)
                retrying = False
                continue
            phase_start = monotonic()
            cap_found = has_centered_cap(image)
            timings["cap_check"] += monotonic() - phase_start
            frame_count += 1
            if LIVE_CAMERA_PAUSE.is_file():
                continue
            if cap_found:
                break
            if not retrying:
                publish_status("no_cap", frame=inspection_frame(image), triggered_at=triggered_at)
                print("Kadrajın ortasında kapak bulunamadı. Karar gönderilmedi. "
                      "Kamera kontrol edilip yeniden denenecek.", flush=True)
                retrying = True
            phase_start = monotonic()
            sleep(0.5)
            _ = connection.in_waiting
            started = monotonic()
            timings["retry_wait"] += started - phase_start

        frame = inspection_frame(image)
        publish_status("processing", frame=frame, triggered_at=triggered_at)
        phase_start = monotonic()
        if model_ready is None:
            service.load_model()
        else:
            model_ready.result()
        timings["model_load"] = monotonic() - phase_start
        phase_start = monotonic()
        status, score, threshold, *_ = service.classify(image)
        decided = monotonic()
        timings["model_decision"] = decided - phase_start
        total = decided - triggered
        timings["other"] = max(0.0, total - sum(timings.values()))
        timings["total"] = total
        if status not in commands:
            raise RuntimeError("Model eşiği bulunamadı. Kapak beklemede.")
        phase_start = monotonic()
        if connection.write(commands[status]) != 1:
            raise RuntimeError("Arduino'ya karar baytı yazılamadı.")
        timings["serial_write"] = monotonic() - phase_start
        publish_status(status, frame=frame, score=score, threshold=threshold,
                       command=commands[status].decode("ascii"), triggered_at=triggered_at,
                       timings_ms={stage: round(seconds * 1000, 1) for stage, seconds in timings.items()},
                       frame_count=frame_count)
        print(f"{status} | skor {score:.4f} | eşik {threshold:.4f} | "
              f"gönderilen {commands[status].decode()}", flush=True)


def run_serial(port, ok_command, service, feed, serial, model_ready):
    disconnected = False
    while not feed.stop.is_set():
        if feed.error:
            raise RuntimeError(str(feed.error)) from feed.error
        try:
            with serial.Serial(port, 115200, timeout=0.1, write_timeout=1) as connection:
                disconnected = False
                publish_status("waiting", port=port)
                print(f"{port} açık. Arduino'dan TETIK bekleniyor.", flush=True)
                run_inspections(connection, service, feed, ok_command, model_ready)
        except serial.SerialException as exc:
            if not disconnected:
                publish_status("serial_disconnected", port=port)
                print(f"Arduino bağlantısı bekleniyor ({port}). Kamera önizlemesi açık kalır. "
                      f"Seri port: {exc}", flush=True)
                disconnected = True
            feed.stop.wait(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Arduino seri portu (ör. COM4)")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV kamera indeksi")
    parser.add_argument("--ok-command", choices=("0", "1"), default="1",
                        help="Sağlam kapağın komutu (varsayılan: 1)")
    args = parser.parse_args()

    try:
        import cv2
        import serial
    except ImportError:
        parser.exit(1, "Bu komut için pyserial ve opencv-python kurulmalı.\n")

    service = InspectionService()
    feed = CameraFeed(cv2.VideoCapture(), args.camera)
    camera_thread = Thread(target=feed.run, name="camera")
    server = None
    server_thread = None
    model_ready = None
    try:
        publish_file(LIVE_MODEL_STATE, b"loading")
        server = preview_server(feed)
        server_thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1},
                               name="camera-preview")
        server_thread.start()
        camera_thread.start()
        model_ready = service.decisions.submit(preload_model, service)
        run_serial(args.port, args.ok_command.encode("ascii"), service, feed, serial, model_ready)
    except KeyboardInterrupt:
        print("\nCanlı denetim durduruldu.")
    except Exception as exc:
        publish_status("runtime_error", error=str(exc))
        parser.exit(1, f"Canlı denetim durdu: {exc}\n")
    finally:
        feed.stop.set()
        if server is not None:
            if server_thread is not None and server_thread.ident is not None:
                server.shutdown()
                server_thread.join()
            server.server_close()
        if camera_thread.ident is not None:
            camera_thread.join()
        else:
            feed.camera.release()
            publish_file(LIVE_CAMERA_STATE, b"stopped")
        service.decisions.shutdown(wait=True, cancel_futures=True)
        publish_file(LIVE_MODEL_STATE, b"stopped")


if __name__ == "__main__":
    main()
