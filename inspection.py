"""Background model pipeline for the file-based inspection prototype."""

import json
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter

from PIL import Image

PROJECT = Path(__file__).resolve().parent
# Names shown to people. Models and stored records keep the Real-IAD codes.
# QS (missing part) is left out: it had too few samples to train the classifier.
DEFECT_LABELS = {'AK': 'Surface Pit (AK)', 'HS': 'Scratch (HS)', 'ZW': 'Surface Contamination (ZW)'}
NO_DEFECT = 'No Defect'
CONFIG = PROJECT / "config.json"
LIVE_STATUS = PROJECT / "outputs" / "live_status.json"
LIVE_LAST_DECISION = LIVE_STATUS.with_name("live_last_decision.json")
LIVE_EVENTS = LIVE_STATUS.with_name("live_events.csv")
PERFORMANCE_CSV = LIVE_STATUS.with_name("performance.csv")
LIVE_PREVIEW = LIVE_STATUS.with_name("live_preview.jpg")
LIVE_CAMERA_PAUSE = LIVE_STATUS.with_name("live_camera.paused")
LIVE_CAMERA_STATE = LIVE_STATUS.with_name("live_camera_state.txt")
LIVE_MODEL_STATE = LIVE_STATUS.with_name("live_model_state.txt")
LIVE_RESTART_REQUEST = LIVE_STATUS.with_name("live_restart.request")
LIVE_PREVIEW_PORT = 8765
os.environ.setdefault("TORCH_HOME", str(PROJECT / "model-cache"))
logger = logging.getLogger(__name__)


class InspectionService:
    """One decision worker and one details worker, shared by local UI sessions."""

    def __init__(self):
        self.decisions = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decision")
        self.details = ThreadPoolExecutor(max_workers=1, thread_name_prefix="details")
        self.model = None
        self.classifier = None
        self.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.checkpoint = PROJECT / self.config.get("app_checkpoint", self.config["checkpoint"])
        self.latest_model_status = "Model: Idle"

    @property
    def available(self):
        return self.checkpoint.is_file()

    def load_model(self):
        if self.model is None:
            from prototype import new_model

            self.model = new_model({**self.config, "checkpoint": str(self.checkpoint)},
                                   checkpoint=True).eval()
            self.latest_model_status = "Model: Ready"

    def classify(self, image):
        self.load_model()
        from prototype import infer

        manifest = self.checkpoint.with_name("training.json")
        threshold = (float(json.loads(manifest.read_text(encoding="utf-8"))["threshold"])
                     if manifest.is_file() else None)
        if threshold is not None and not math.isfinite(threshold):
            raise ValueError("Invalid anomaly threshold")

        started = perf_counter()
        score, heatmap, model_ms, _ = infer(self.model, image, self.config)
        if not math.isfinite(score):
            raise ValueError("Invalid anomaly score")
        status = "no_threshold"
        if threshold is not None:
            status = "defect" if score >= threshold else "ok"
        return status, score, threshold, heatmap, model_ms, (perf_counter() - started) * 1000

    def decide(self, batch, source, inspection_id):
        try:
            with Image.open(BytesIO(source)) as original:
                image = original.convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            batch.update(inspection_id, status="image_error")
            return

        try:
            status, score, threshold, heatmap, model_ms, elapsed_ms = self.classify(image)
            batch.update(inspection_id, status=status, score=score, threshold=threshold,
                         elapsed_ms=elapsed_ms, model_ms=model_ms,
                         detail_pending=True)
            self.details.submit(self.enrich, batch, inspection_id, image, heatmap, status)
        except Exception:
            logger.exception("Inspection failed")
            batch.update(inspection_id, status="model_error", detail_pending=False)

    def enrich(self, batch, inspection_id, image, heatmap, status):
        try:
            from prototype import render_visuals

            preview = image.copy()
            preview.thumbnail((720, 540), Image.Resampling.LANCZOS)
            batch.update(inspection_id, frame=encode_jpeg(preview))
            heat, overlay = render_visuals(preview, heatmap)
            batch.update(inspection_id, overlay=encode_jpeg(overlay), heat=encode_jpeg(heat))
        except Exception:
            logger.exception("Heatmap display failed")
            batch.update(inspection_id, heat_error=True)

        try:
            if status == "defect":
                from defect_types import classifier_path, load_type_classifier, predict_defect_type

                if self.classifier is None:
                    self.classifier = load_type_classifier(classifier_path(self.config), self.config)
                result = predict_defect_type(image, "anomalous", self.config, self.classifier)
                if result["status"] == "predicted":
                    batch.update(inspection_id, defect_type=result["predicted_type"],
                                 class_scores=result["class_scores"],
                                 type_threshold=result.get("min_score"),
                                 detail_ms=result.get("total_ms"))
        except Exception:
            logger.exception("Defect type prediction failed")
        finally:
            batch.update(inspection_id, detail_pending=False)


def encode_jpeg(image, quality=87):
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


class InspectionBatch:
    """Session-local history, with images retained only for the current inspection."""

    def __init__(self):
        self.lock = Lock()
        self.id = datetime.now().strftime("PRT-%Y%m%d-%H%M%S")
        self.records = []
        self.images = {}

    def submit(self, service, source):
        with self.lock:
            # One outstanding upload per session keeps both worker queues small.
            if self.records:
                latest = self.records[-1]
                if latest["status"] == "processing" or latest.get("detail_pending"):
                    return
            inspection_id = len(self.records) + 1
            self.images = {}
            self.records.append({"id": inspection_id, "time": datetime.now().astimezone(),
                                 "status": "processing"})
        service.decisions.submit(service.decide, self, source, inspection_id)

    def update(self, inspection_id, **changes):
        with self.lock:
            record = self.records[inspection_id - 1]
            for key, value in changes.items():
                if key in {"frame", "overlay", "heat"}:
                    if inspection_id == len(self.records):
                        self.images[key] = value
                else:
                    record[key] = value

    def snapshot(self):
        with self.lock:
            return [row.copy() for row in self.records], self.images.copy()
