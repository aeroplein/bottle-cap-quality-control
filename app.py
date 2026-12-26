"""Streamlit monitor for the local cap inspection prototype."""

import base64
import csv
import json
from datetime import datetime
from html import escape
from io import StringIO
from time import time
from urllib.request import urlopen
from uuid import uuid4

import streamlit as st

from inspection import (
    DEFECT_LABELS, NO_DEFECT,
    LIVE_CAMERA_PAUSE, LIVE_CAMERA_STATE, LIVE_LAST_DECISION, LIVE_MODEL_STATE, LIVE_PREVIEW, LIVE_PREVIEW_PORT,
    LIVE_RESTART_REQUEST, LIVE_STATUS, PROJECT,
    InspectionBatch, InspectionService,
)
from model_evaluation import show_evaluation

STATUS = {
    "waiting": ("WAITING FOR CAP", "wait", "◷"),
    "serial_disconnected": ("WAITING FOR ARDUINO", "wait", "◷"),
    "runtime_error": ("INSPECTION STOPPED", "warn", "!"),
    "triggered": ("WAITING FOR FRAME", "wait", "◷"),
    "camera_paused": ("CAMERA OFF", "wait", "◷"),
    "no_cap": ("NO CAP DETECTED", "warn", "!"),
    "processing": ("ANALYZING", "wait", "◷"),
    "ok": ("PASS", "ok", "✓"),
    "defect": ("FAIL", "defect", "!"),
    "image_error": ("IMAGE UNAVAILABLE", "warn", "!"),
    "model_error": ("ANALYSIS ERROR", "warn", "!"),
    "no_threshold": ("MISSING THRESHOLD", "warn", "!"),
}
CSV_FIELDS = (
    "batch_id", "inspection_id", "timestamp", "decision", "defect_type", "anomaly_score",
    "servo_command", "servo_confirmation", "decision_ms",
)


@st.cache_resource
def inspection_service():
    return InspectionService()


def defect_type(row):
    if row["status"] == "ok":
        return NO_DEFECT
    if row["status"] != "defect":
        return "—"
    code = row.get("defect_type")
    if code:
        return "Unknown type" if code == "unknown" else DEFECT_LABELS.get(code, code)
    return "Classifying…" if row.get("detail_pending") else "Type unavailable"


def elapsed(row):
    return f"{row['elapsed_ms']:.1f} ms" if "elapsed_ms" in row else "—"


def identifier(row):
    return f"DN-{row['id']:04d}" if "id" in row else "—"


def time_label(row):
    return row["time"].strftime("%H:%M:%S") if "time" in row else "—"


def image_markup(data, alt):
    encoded = base64.b64encode(data).decode("ascii")
    return f'<img src="data:image/jpeg;base64,{encoded}" alt="{alt}">'


def image_card(title, data, empty_title, description, footer, detail, is_error=False, mode="File mode",
               stream_url=None):
    content = f'<img src="{stream_url}" alt="{title}">' if stream_url else image_markup(data, title) if data else (
        f'<div class="qc-empty {"qc-image-error" if is_error else ""}">'
        f'<span aria-hidden="true">{"!" if is_error else "◎"}</span>'
        f'<strong>{empty_title}</strong><small>{description}</small></div>'
    )
    return f"""
    <article class="qc-card qc-evidence">
      <header><h2>{title}</h2><small>{mode}</small></header>
      <div class="qc-frame">{content}</div>
      <footer><small>{footer}</small><code>{detail}</code></footer>
    </article>
    """


def decision_card(row, live=False):
    title, tone, icon = STATUS[row["status"]]
    type_markup = f'<div class="qc-type"><strong>{NO_DEFECT}</strong></div>' if row["status"] == "ok" else ""
    if row["status"] == "defect" and not live:
        type_markup = f'<div class="qc-type">Predicted defect type <strong>{escape(defect_type(row))}</strong></div>'
    score = f"{row['score']:.5f}" if "score" in row else "—"
    metric_label = "Decision threshold" if live else "Decision time"
    metric_value = f"{row['threshold']:.5f}" if live and "threshold" in row else elapsed(row)
    return f"""
    <article class="qc-decision qc-{tone}" aria-label="Latest decision">
      <header><span>INSPECTION RESULT</span><code>{time_label(row)}</code></header>
      <div class="qc-verdict"><h2><span aria-hidden="true">{icon}</span> {title}</h2><code>{identifier(row)}</code></div>
      {type_markup}
      <div class="qc-decision-metrics">
        <div><small>Anomaly score</small><code>{score}</code></div>
        <div><small>{metric_label}</small><code>{metric_value}</code></div>
      </div>
    </article>
    """


def recent_table(records):
    rows = []
    for row in reversed(records[-8:]):
        title, tone, _ = STATUS[row["status"]]
        rows.append(f"""
        <tr><td>{time_label(row)}</td><td>{identifier(row)}</td>
        <td><span class="qc-status qc-text-{tone}">{title}</span></td>
        <td>{escape(defect_type(row))}</td><td>Disconnected</td><td>{elapsed(row)}</td></tr>
        """)
    table = """
    <table><thead><tr><th>Time</th><th>Inspection ID</th><th>Decision</th><th>Defect type</th>
    <th>Servo status</th><th>Decision time</th></tr></thead><tbody>
    """ + "".join(rows) + "</tbody></table>" if rows else '<p class="qc-muted">No inspections yet.</p>'
    return f'<article class="qc-card qc-history"><header><h2>Recent inspections</h2></header>{table}</article>'


def summary(records):
    total = len(records)
    ok = sum(row["status"] == "ok" for row in records)
    defect = sum(row["status"] == "defect" for row in records)
    metrics = (
        ("Total inspections", total, "neutral"), ("PASS", ok, "ok"),
        ("FAIL", defect, "defect"), ("Errors", total - ok - defect, "warn"),
    )
    tiles = "".join(f'<div><small>{label}</small><code class="qc-text-{tone}">{value}</code></div>'
                    for label, value, tone in metrics)
    return f'<article class="qc-card"><header><h2>Batch summary</h2></header><div class="qc-kpis">{tiles}</div></article>'


def export_csv(batch_id, records):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(CSV_FIELDS)
    for row in records:
        writer.writerow((
            batch_id, identifier(row), row["time"].isoformat(timespec="seconds"),
            STATUS[row["status"]][0], NO_DEFECT if row["status"] == "ok" else DEFECT_LABELS.get(row.get("defect_type"), row.get("defect_type", "")), row.get("score", ""),
            "", "Disconnected", round(row["elapsed_ms"], 1) if "elapsed_ms" in row else "",
        ))
    return buffer.getvalue().encode("utf-8-sig")


def dashboard(batch, records, images):
    row = records[-1] if records else {"status": "waiting"}
    status = row["status"]
    complete = [item for item in records if item["status"] != "processing"]
    unreadable = status == "image_error"
    camera = image_card(
        "Overhead camera", images.get("frame"),
        "Image unavailable" if unreadable else STATUS[status][0] if status != "waiting" else "Waiting for a cap",
        "Select a valid JPG or PNG." if unreadable or status == "waiting" else "Preparing preview."
        if status in {"processing", "ok", "defect", "no_threshold"} else "Analysis failed.",
        "Top view", identifier(row), unreadable,
    )
    heatmap = image_card(
        "Defect heatmap", images.get("overlay"),
        "Heatmap unavailable" if row.get("heat_error") else "Waiting for results",
        "The heatmap appears after the decision." if status not in {"image_error", "model_error"}
        else "No heatmap for this inspection.",
        "Anomaly regions", f"Score: {row['score']:.5f}" if "score" in row else "Score: —",
        unreadable,
    )
    st.html(f"""
    <div class="qc-main">
      {camera}{heatmap}
      <aside class="qc-stack">
        {decision_card(row)}
        <article class="qc-card qc-servo">
          <header><h2>Diverter status</h2><small>File mode</small></header>
          <div><span>Command</span><strong>None</strong></div>
          <div><span>Feedback</span><strong>Disconnected</strong></div>
        </article>
      </aside>
    </div>
    <div class="qc-bottom">{summary(complete)}{recent_table(complete)}</div>
    """)
    if "score" in row:
        with st.expander("Analysis details"):
            threshold = f"{row['threshold']:.5f}" if row["threshold"] is not None else "Uncalibrated"
            st.caption(f"Decision threshold {threshold} · Inference {row['model_ms']:.1f} ms. The anomaly score is not a probability.")
            if images.get("heat"):
                st.image(images["heat"], caption="Raw heatmap", width=320)
            if row.get("class_scores"):
                if row.get("type_threshold") is not None:
                    st.caption(f"Defect type threshold {row['type_threshold']:.4f} · Scores below this threshold are labeled unknown.")
                if row.get("detail_ms") is not None:
                    st.caption(f"Defect classification {row['detail_ms']:.1f} ms. Class scores are uncalibrated.")
                st.table([{"Defect type": DEFECT_LABELS.get(key, key), "Classifier score": round(value, 4)}
                          for key, value in sorted(row["class_scores"].items(), key=lambda pair: -pair[1])])


def operator_panel(service):
    if "batch" not in st.session_state:
        st.session_state.batch = InspectionBatch()
    batch = st.session_state.batch

    records, _ = batch.snapshot()
    latest = records[-1] if records else {}
    refreshing = latest.get("status") == "processing" or latest.get("detail_pending")

    complete = [row for row in records if row["status"] != "processing"]
    model_status = service.latest_model_status if service.available else "Model: File missing"
    with st.container(key="qc_header"):
        header, download = st.columns([5, 1], vertical_alignment="center")
        with header:
            st.html(f"""
            <div class="qc-top">
              <div><h1>Cap quality control</h1><code>{batch.id}</code></div>
              <div class="qc-modules">
                <span>Sensor: Disconnected</span><span>Camera: File input</span>
                <span>{model_status}</span><span>Servo: Disconnected</span>
              </div>
            </div>
            """)
        with download:
            st.download_button("Download CSV", export_csv(batch.id, complete),
                               file_name=f"inspections_{batch.id}.csv", mime="text/csv",
                               disabled=not complete, on_click="ignore", width="stretch")

    with st.container(key="qc_controls"):
        source, action = st.columns([5, 1], vertical_alignment="center")
        with source:
            uploaded = st.file_uploader("Cap image", type=["jpg", "jpeg", "png"],
                                        label_visibility="collapsed")
        with action:
            disabled = uploaded is None or refreshing or not service.available
            if st.button("Analyze image", type="primary", disabled=disabled, width="stretch"):
                batch.submit(service, uploaded.getvalue())
                st.rerun()

    if not service.available:
        st.warning("Model file missing. Check the checkpoint path in config.json.")

    @st.fragment(run_every=0.25 if refreshing else None)
    def results():
        records, images = batch.snapshot()
        latest = records[-1] if records else {}
        pending = latest.get("status") == "processing" or latest.get("detail_pending")
        # Stop the timer when the final details arrive.
        if refreshing and not pending:
            st.rerun()
        dashboard(batch, records, images)

    results()


def toggle_live_camera():
    try:
        if LIVE_CAMERA_PAUSE.is_file():
            LIVE_CAMERA_PAUSE.unlink(missing_ok=True)
        else:
            LIVE_CAMERA_PAUSE.parent.mkdir(parents=True, exist_ok=True)
            LIVE_CAMERA_PAUSE.touch()
    except OSError:
        st.error("Could not save camera settings.")


def live_camera_panel():
    paused = LIVE_CAMERA_PAUSE.is_file()
    with st.container(key="qc_header"):
        heading, controls = st.columns([5, 1], vertical_alignment="center")
        with heading:
            st.html('<div class="qc-top"><h1>Cap quality control</h1></div>')
        with controls:
            label = "Start camera" if paused else "Stop camera"
            st.button(label, key="live_camera_toggle", width="stretch", on_click=toggle_live_camera)

    preview_column, inspection_column = st.columns([1, 2])
    with preview_column:
        live_preview()
    with inspection_column:
        live_inspection_result()


def request_live_restart():
    try:
        LIVE_RESTART_REQUEST.parent.mkdir(parents=True, exist_ok=True)
        LIVE_RESTART_REQUEST.touch()
    except OSError:
        st.error("Could not request a restart.")


@st.fragment(run_every=0.25)
def live_preview():
    paused = LIVE_CAMERA_PAUSE.is_file()
    try:
        camera_status = LIVE_CAMERA_STATE.read_text(encoding="utf-8")
    except OSError:
        camera_status = None
    preview = None
    stream_url = None
    camera_state = {
        "opening": "Starting camera",
        "paused": "Starting camera",
        "error": "Camera error",
        "stopped": "Waiting for camera",
        "ready": "Waiting for image",
    }.get(camera_status, "No incoming frames")
    if paused:
        if camera_status in {"paused", "stopped"}:
            camera_state = "Capture paused"
        else:
            camera_state = "Stopping camera"
    elif camera_status == "ready":
        try:
            stream_version = LIVE_CAMERA_STATE.stat().st_mtime_ns
        except OSError:
            stream_version = 0
        stream_url = f"http://127.0.0.1:{LIVE_PREVIEW_PORT}/camera.mjpg?v={stream_version}"
        camera_state = "Camera ready"
    elif camera_status is None:
        try:
            preview_age = time() - LIVE_PREVIEW.stat().st_mtime
            if preview_age <= 3:
                preview = LIVE_PREVIEW.read_bytes()
        except OSError:
            pass
        if preview:
            camera_state = "Latest frame" if preview_age > 3 else "Camera ready"
    message = ""
    if paused:
        message = "Start the camera to capture images."
    elif camera_status in {None, "stopped", "error"} and not preview:
        message = "Restart live inspection to reconnect."

    camera = image_card("Overhead camera", preview,
                        "Camera off" if paused else camera_state,
                        message,
                        camera_state if preview or stream_url else "", "", mode="Live camera",
                        stream_url=stream_url)
    st.html(f'<div class="qc-main qc-live">{camera}</div>')
    if not paused and camera_status in {None, "stopped", "error"} and not preview:
        st.button("Restart live inspection", key="live_restart", on_click=request_live_restart)


@st.fragment(run_every=0.25)
def live_inspection_result():
    row = {"status": "waiting"}
    frame = None
    try:
        snapshot = json.loads(LIVE_STATUS.read_text(encoding="utf-8"))
        row = {**snapshot, "status": snapshot["state"],
               "time": datetime.fromisoformat(snapshot["updated_at"])}
        if encoded := snapshot.get("frame"):
            frame = base64.b64decode(encoded)
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        st.warning("Could not read the live status. Retrying.")

    try:
        model_state = LIVE_MODEL_STATE.read_text(encoding="utf-8")
    except OSError:
        model_state = "stopped"
    model_label = {
        "loading": "Loading model",
        "ready": "Model ready",
        "error": "Model failed to load",
    }.get(model_state, "Waiting for model")

    decision = row if row["status"] in {"ok", "defect"} else {"status": "waiting"}
    if row["status"] not in {"ok", "defect"}:
        try:
            completed = json.loads(LIVE_LAST_DECISION.read_text(encoding="utf-8"))
            decision = {**completed, "status": completed["state"],
                        "time": datetime.fromisoformat(completed["updated_at"])}
        except (OSError, ValueError):
            pass

    cap_state = {
        "waiting": "Waiting for sensor trigger",
        "serial_disconnected": "Camera preview available",
        "runtime_error": "Live inspection stopped",
        "triggered": "Triggered · Waiting for frame",
        "camera_paused": "Triggered · Start the camera to capture",
        "no_cap": "No cap detected · Retrying",
    }.get(row["status"], "Cap bulundu")
    empty_title = {
        "triggered": "Triggered",
        "camera_paused": "Triggered",
        "serial_disconnected": "Waiting for Arduino",
        "runtime_error": "Live inspection stopped",
    }.get(row["status"], "Waiting for a cap")
    description = {
        "triggered": "Waiting for camera frame.",
        "camera_paused": "Camera off. Start the camera to capture.",
        "serial_disconnected": "See the overhead camera for the live view.",
    }.get(row["status"], "The captured frame appears here after the trigger.")
    captured = image_card("Last inspection frame", frame, empty_title,
                          description,
                          cap_state, time_label(row), mode="Live camera")
    command = escape(row.get("command", ""))
    sensor = "Arduino disconnected" if row["status"] == "serial_disconnected" else "Waiting for trigger"
    trigger_time = "—"
    if triggered_at := row.get("triggered_at"):
        trigger_time = datetime.fromisoformat(triggered_at).strftime("%H:%M:%S.%f")[:-3]
        sensor = "Triggered"
    capture_column, result_column = st.columns(2)
    with capture_column:
        st.html(f'<div class="qc-main qc-live">{captured}</div>')
    with result_column:
        if row["status"] == "runtime_error":
            st.warning(row.get("error", "Live inspection stopped."))
        st.html(f"""
    <div class="qc-main qc-live">
      <aside class="qc-stack">
        <article class="qc-card qc-servo">
          <header><h2>Sensor trigger</h2><code>{trigger_time}</code></header>
          <div><span>Son tetik</span><strong>{sensor}</strong></div>
          <div><span>Current status</span><strong>{escape(cap_state)}</strong></div>
          <div><span>Model</span><strong>{model_label}</strong></div>
        </article>
        {decision_card(decision, live=True)}
        <article class="qc-card qc-servo">
          <header><h2>Diverter status</h2></header>
          <div><span>Command</span><strong>{f'Sent · {command}' if command else 'Waiting'}</strong></div>
        </article>
      </aside>
    </div>
    """)
        if timings := decision.get("timings_ms"):
            stages = (
                ("frame_wait", "Frame wait"),
                ("cap_check", "Cap inspection"),
                ("retry_wait", "Retry delay"),
                ("camera_paused", "Camera paused"),
                ("model_load", "Model loading"),
                ("model_decision", "Inference and decision"),
                ("other", "Frame preparation and status update"),
                ("serial_write", "Serial write after decision"),
            )
            rows = "".join(
                f'<div><span>{label}</span><code>{timings[key] / 1000:.3f} s</code></div>'
                for key, label in stages
            )
            st.html(f"""
            <div class="qc-main qc-live">
              <article class="qc-card qc-servo">
                <header><h2>Trigger to decision</h2><code>{timings['total'] / 1000:.3f} s</code></header>
                <small>Frames checked: {decision['frame_count']}</small>
                {rows}
              </article>
            </div>
            """)


def collection_panel():
    st.subheader("Collect cap images")
    preview_column, photo_column = st.columns(2)
    with preview_column:
        label = "Start camera" if LIVE_CAMERA_PAUSE.is_file() else "Stop camera"
        st.button(label, key="collection_camera_toggle", on_click=toggle_live_camera)
        live_preview()

    with photo_column:
        if st.button("Capture frame", disabled=LIVE_CAMERA_PAUSE.is_file(), type="primary"):
            st.session_state.pop("collection_frame", None)
            st.session_state.pop("collection_label", None)
            try:
                with urlopen(f"http://127.0.0.1:{LIVE_PREVIEW_PORT}/snapshot.jpg", timeout=3) as response:
                    st.session_state.collection_frame = response.read()
            except (OSError, TimeoutError):
                st.error("Capture failed. Try again when the camera is ready.")

        frame = st.session_state.get("collection_frame")
        if frame is None:
            st.caption("Position the cap and select Capture frame.")
            return
        st.image(frame, caption="Captured frame", width="stretch")
        label = st.radio("Cap label", ("Intact", "Defective"), index=None,
                         key="collection_label", horizontal=True)
        if st.button("Save", disabled=label is None):
            folder = PROJECT / "outputs" / "kapak_veri" / {"Intact": "saglam", "Defective": "kusurlu"}[label]
            name = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:12]}.jpg"
            destination = folder / name
            temporary = destination.with_suffix(".tmp")
            try:
                folder.mkdir(parents=True, exist_ok=True)
                temporary.write_bytes(frame)
                temporary.replace(destination)
            except OSError:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
                st.error("Could not save the image locally.")
            else:
                st.session_state.pop("collection_frame", None)
                st.success(f"Saved · {destination.relative_to(PROJECT).as_posix()}")


def performance_panel():
    st.subheader("Performance measurement")
    st.caption("Camera and preview frame rates are saved in performance.csv. See the experiment report for inspection times.")
    st.markdown("**Ramp speed**")
    st.caption("Mark two points on the ramp. Enter the travel time measured with a video or stopwatch.")
    with st.form("ramp_speed"):
        distance = st.number_input("Distance between marks (cm)", min_value=0.0, step=0.1)
        duration = st.number_input("Travel time (s)", min_value=0.0, step=0.01, format="%.3f")
        submit = st.form_submit_button("Calculate and save speed")
    if submit:
        if distance <= 0 or duration <= 0:
            st.error("Distance and time must be positive.")
            return
        speed = distance / duration
        path = PROJECT / "outputs" / "ramp_speed.csv"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", newline="", encoding="utf-8-sig") as output:
                writer = csv.writer(output)
                if output.tell() == 0:
                    writer.writerow(("timestamp", "distance_cm", "elapsed_s", "speed_cm_s"))
                writer.writerow((datetime.now().astimezone().isoformat(timespec="milliseconds"),
                                 distance, duration, round(speed, 3)))
        except OSError as exc:
            st.error(f"Could not save the measurement. {exc}")
        else:
            st.success(f"{speed:.2f} cm/s · ramp_speed.csv saved.")


def main():
    st.set_page_config(page_title="Cap quality control", layout="wide")
    st.html(PROJECT / "dashboard.css")
    service = inspection_service()
    operator, evaluation = st.tabs(["Operator panel", "Model evaluation"],
                                   key="panel_tab", on_change="rerun")
    if operator.open:
        with operator:
            mode = st.radio("Operating mode", ["Live camera", "Upload file", "Data collection", "Performance measurement"],
                            horizontal=True)
            if mode == "Live camera":
                live_camera_panel()
            elif mode == "Upload file":
                operator_panel(service)
            elif mode == "Data collection":
                collection_panel()
            else:
                performance_panel()
    if evaluation.open:
        with evaluation, st.container(key="qc_evaluation"):
            show_evaluation(service)


if __name__ == "__main__":
    main()
