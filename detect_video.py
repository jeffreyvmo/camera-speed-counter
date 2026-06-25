"""
Step 2: Frame-by-frame vehicle detection on a video.

Supports two detection backends:
  - roboflow : Roboflow serverless inference (vehicles-q0x2v/1). Accurate but
               ~1s/frame because every frame is a network round-trip.
  - yolo     : Local Ultralytics YOLO model. Runs many frames/sec offline,
               which makes the live preview smooth and is what the ByteTrack
               step (step 3) needs.

Detections are annotated with supervision and written to an output video; with
--show a live preview window opens (press q to quit).

Examples:
    # local YOLO, smooth live preview
    python detect_video.py --source vehicles.mp4 --backend yolo --show

    # Roboflow API, first 30 frames
    python detect_video.py --source vehicles.mp4 --backend roboflow --max-frames 30
"""
import argparse
import json
import os
import time
from collections import defaultdict, deque

import cv2
import numpy as np
import supervision as sv
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

load_dotenv()

# Roboflow config. To use the hosted-inference backend, set ROBOFLOW_API_KEY in
# your environment (or a .env file) — never hard-code a key.
MODEL_ID = "vehicles-q0x2v/1"
API_URL = "https://serverless.roboflow.com"

# COCO class ids that count as vehicles (for the YOLO backend):
# 1 bicycle, 2 car, 3 motorcycle, 5 bus, 7 truck
VEHICLE_CLASS_IDS = [1, 2, 3, 5, 7]

# Lane zones for the left carriageway, as (name, polygon) where polygon points
# are fractions of (width, height) so they scale to any resolution. Trapezoids
# follow the road's perspective (narrow far away, wide near the camera).
LANE_ZONES = [
    # Left carriageway (toward camera)
    ("Lane 1", [(.28, .40), (.35, .40), (.24, .78), (.13, .78)]),
    ("Lane 2", [(.35, .40), (.43, .40), (.44, .78), (.24, .78)]),
    # Right carriageway (away from camera)
    ("Lane 3", [(.50, .40), (.57, .40), (.67, .78), (.54, .78)]),
    ("Lane 4", [(.57, .40), (.62, .40), (.84, .78), (.68, .78)]),
]
# BGR color per lane.
# Lane palette — flat UI colours (blue, green, amber, purple, pink, teal).
PANEL_COLORS = [(59, 130, 246), (34, 197, 94), (245, 158, 11),
                (139, 92, 246), (236, 72, 153), (20, 184, 166)]   # RGB (panel)
LANE_COLORS = [(b, g, r) for (r, g, b) in PANEL_COLORS]            # BGR (on-road numbers)

# Class names to suppress (a stray mislabel from training; not a real vehicle type).
EXCLUDE_CLASSES = {"Truckrotation"}

# Speed calibration for vehicles.mp4 (3840x2160). SOURCE is a quadrilateral on
# the left carriageway; it maps to a real-world rectangle TARGET_WH meters in
# size, so pixel motion can be converted to metres -> km/h. These values are the
# known calibration for this specific clip/camera.
# Example placeholder — always set your own calibration with --speed-cal.
# Generate one with calibrate_speed.py (camera geometry) or calibrate_maps.py.
SPEED_SOURCE = np.array([[42, 658], [919, 777], [1080, 432], [606, 382]])
SPEED_TARGET_WH = (18.75, 26.8)  # 5 lanes × 3.75m wide, 26.8m along road

class ViewTransformer:
    """Maps image points onto a flat real-world plane via a homography."""

    def __init__(self, source: np.ndarray, target_wh):
        w, h = target_wh
        target = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        self.m = cv2.getPerspectiveTransform(source.astype(np.float32),
                                              target.astype(np.float32))
        self.m_inv = np.linalg.inv(self.m)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        return self._apply(points, self.m)

    def inverse_transform_points(self, points: np.ndarray) -> np.ndarray:
        return self._apply(points, self.m_inv)

    @staticmethod
    def _apply(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        if points.size == 0:
            return points
        reshaped = points.reshape(-1, 1, 2).astype(np.float32)
        return cv2.perspectiveTransform(reshaped, matrix).reshape(-1, 2)


def build_detector(args):
    """Return a function frame -> sv.Detections for the chosen backend."""
    if args.backend == "roboflow":
        from inference_sdk import InferenceHTTPClient
        api_key = os.getenv("ROBOFLOW_API_KEY")
        if not api_key:
            raise SystemExit("Set ROBOFLOW_API_KEY in your environment to use --backend roboflow")
        # A custom model id looks like "project/version"; otherwise use the default.
        model_id = args.model if "/" in args.model else MODEL_ID
        client = InferenceHTTPClient(api_url=API_URL, api_key=api_key)
        print(f"Roboflow hosted model: {model_id}")

        def detect(frame):
            result = client.infer(frame, model_id=model_id)
            det = sv.Detections.from_inference(result)
            if det.confidence is not None:
                det = det[det.confidence >= args.conf]
            return det

        return detect

    # local YOLO
    from ultralytics import YOLO
    model = YOLO(args.model)

    # Generic COCO models (yolo11n.pt, yolo26n.pt, …) detect 80 classes, so we
    # filter to the vehicle ones. A custom-trained model already only has the
    # classes you labelled, so use all of them.
    is_generic = os.path.basename(args.model).lower().startswith("yolo")
    keep_classes = VEHICLE_CLASS_IDS if is_generic else None
    print(f"YOLO model: {args.model} ({'generic COCO' if is_generic else 'custom'})")

    def detect(frame):
        result = model(frame, conf=args.conf, classes=keep_classes,
                       imgsz=args.imgsz, agnostic_nms=True, verbose=False)[0]
        return sv.Detections.from_ultralytics(result)

    return detect


def _text(frame, s, org, text_scale, thickness, color):
    """Draw text with a dark outline for readability."""
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, text_scale,
                (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, text_scale,
                color, thickness, cv2.LINE_AA)


_FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
_FONT_REG = "/System/Library/Fonts/Supplemental/Arial.ttf"


def _font(size, bold=True):
    try:
        return ImageFont.truetype(_FONT_BOLD if bold else _FONT_REG, size)
    except Exception:
        return ImageFont.load_default()


def draw_lane_panel(frame_bgr, lanes, scale):
    """Render a dashboard-style per-lane counter card (PIL) at bottom-left.

    lanes: list of (name, count, color_index).
    """
    s = scale
    pad = int(22 * s)
    title_f, sub_f = _font(int(30 * s)), _font(int(18 * s), bold=False)
    lane_f, num_f = _font(int(18 * s)), _font(int(42 * s))
    bar_w, gap = max(3, int(5 * s)), int(34 * s)

    probe = ImageDraw.Draw(Image.new("RGBA", (4, 4)))
    cells = []
    for name, count, ci in lanes:
        nstr = str(count)
        cw = int(max(probe.textlength(name, font=lane_f),
                     probe.textlength(nstr, font=num_f))) + bar_w + int(14 * s)
        cells.append((name, nstr, ci, cw))

    title, subtitle = "Lane Traffic", "Cars counted"
    lanes_w = sum(cw for *_, cw in cells) + gap * max(0, len(cells) - 1)
    inner_w = max(int(probe.textlength(title, font=title_f)), lanes_w)
    card_w = inner_w + pad * 2
    card_h = pad + int(34 * s) + int(24 * s) + int(16 * s) + int(72 * s) + pad

    card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(card)
    d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=int(22 * s),
                        fill=(255, 255, 255, 236), outline=(223, 225, 231, 255),
                        width=max(1, int(s)))
    d.text((pad, pad), title, font=title_f, fill=(26, 28, 36, 255))
    d.text((pad, pad + int(36 * s)), subtitle, font=sub_f, fill=(140, 144, 154, 255))

    ly = pad + int(34 * s) + int(24 * s) + int(16 * s)
    lx = pad
    for name, nstr, ci, cw in cells:
        color = PANEL_COLORS[ci % len(PANEL_COLORS)]
        d.rounded_rectangle([lx, ly + int(2 * s), lx + bar_w, ly + int(60 * s)],
                            radius=bar_w // 2, fill=color + (255,))
        tx = lx + bar_w + int(13 * s)
        d.text((tx, ly), name, font=lane_f, fill=(95, 99, 109, 255))
        d.text((tx, ly + int(26 * s)), nstr, font=num_f, fill=color + (255,))
        lx += cw + gap

    base = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    base.alpha_composite(card, (int(20 * s), int(20 * s)))   # top-left
    return cv2.cvtColor(np.array(base.convert("RGB")), cv2.COLOR_RGB2BGR)


def write_excel(path, lane_defs, lane_ids, id_to_class, speed_kmh):
    """Write a per-lane summary: vehicle counts by class, total, and avg speed."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    classes = sorted({id_to_class[t]
                      for ids in lane_ids.values() for t in ids
                      if t in id_to_class})

    wb = Workbook()
    ws = wb.active
    ws.title = "Lane summary"
    header = ["Lane"] + [c.capitalize() for c in classes] + ["Total", "Avg speed (km/h)"]
    ws.append(header)
    for cell in ws[1]:
        cell.font = Font(bold=True)

    for name, _ in lane_defs:
        ids = lane_ids.get(name, set())
        counts = {c: 0 for c in classes}
        speeds = []
        for t in ids:
            cls = id_to_class.get(t, "?")
            if cls in counts:
                counts[cls] += 1
            if t in speed_kmh:
                speeds.append(speed_kmh[t])
        avg = round(sum(speeds) / len(speeds), 1) if speeds else ""
        ws.append([name] + [counts[c] for c in classes] + [len(ids), avg])

    for col in ws.columns:
        width = max(len(str(c.value)) for c in col if c.value is not None) + 2
        ws.column_dimensions[col[0].column_letter].width = width

    wb.save(path)


def open_capture(url: str, retries: int = 5, delay: float = 3.0) -> cv2.VideoCapture:
    """Open an RTSP (or file) capture, retrying on failure."""
    for attempt in range(1, retries + 1):
        cap = cv2.VideoCapture(url)
        if cap.isOpened():
            return cap
        print(f"  [capture] attempt {attempt}/{retries} failed, retrying in {delay}s…")
        cap.release()
        time.sleep(delay)
    raise RuntimeError(f"Could not open stream after {retries} attempts: {url}")


def live_frames(url: str):
    """Yield frames from a live RTSP stream, reconnecting on drops."""
    cap = open_capture(url)
    consecutive_failures = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            consecutive_failures += 1
            print(f"  [capture] frame read failed ({consecutive_failures}), reconnecting…")
            cap.release()
            if consecutive_failures > 10:
                raise RuntimeError("Too many consecutive read failures — aborting.")
            time.sleep(2)
            cap = open_capture(url)
            continue
        consecutive_failures = 0
        yield frame


def main():
    parser = argparse.ArgumentParser(description="Frame-by-frame vehicle detection")
    parser.add_argument("--source", required=True,
                        help="video file path, or 'live' to use RTSP_URL from .env")
    parser.add_argument("--output", default="annotated.mp4", help="output video path")
    parser.add_argument("--backend", choices=["roboflow", "yolo"], default="yolo",
                        help="detection backend (default: yolo, runs locally)")
    parser.add_argument("--model", default="yolo11n.pt",
                        help="YOLO weights for the yolo backend (auto-downloads)")
    parser.add_argument("--conf", type=float, default=0.6,
                        help="confidence threshold for the yolo backend")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="yolo inference resolution; raise (e.g. 1280) for "
                             "high-res footage to catch small/distant vehicles")
    parser.add_argument("--stride", type=int, default=1,
                        help="run inference every Nth frame (reuses last result in between)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="stop after N frames (0 = whole video)")
    parser.add_argument("--lanes", default=None,
                        help="JSON file of lane polygons from pick_lanes.py "
                             "(defaults to the built-in LANE_ZONES)")
    parser.add_argument("--zones", action="store_true", default=True,
                        help="draw lane zones and count vehicles per lane (default on)")
    parser.add_argument("--no-zones", dest="zones", action="store_false",
                        help="disable lane zones")
    parser.add_argument("--speed", action="store_true", default=True,
                        help="estimate per-vehicle speed in km/h (default on)")
    parser.add_argument("--no-speed", dest="speed", action="store_false",
                        help="disable speed estimation")
    parser.add_argument("--show", action="store_true",
                        help="open a live preview window (press q to quit)")
    parser.add_argument("--window-width", type=int, default=1280,
                        help="downscale preview window to this width (default 1280)")
    parser.add_argument("--excel", default="results.xlsx",
                        help="write per-lane summary spreadsheet (set '' to skip)")
    parser.add_argument("--speed-cal", default=None,
                        help="JSON file from calibrate_speed.py (overrides built-in SPEED_SOURCE)")
    args = parser.parse_args()

    # Resolve 'live' to the RTSP URL stored in .env
    is_live = args.source.lower() == "live"
    if is_live:
        rtsp_url = os.getenv("RTSP_URL")
        if not rtsp_url:
            raise ValueError("RTSP_URL not set in .env — add it and try again.")
        args.source = rtsp_url

    # Load speed calibration from JSON if provided, else use built-in values
    if args.speed_cal:
        with open(args.speed_cal) as f:
            cal = json.load(f)
        speed_source = np.array(cal["SPEED_SOURCE"])
        speed_target_wh = (cal["SPEED_TARGET_W"], cal["SPEED_TARGET_H"])
        print(f"Loaded speed cal from {args.speed_cal}: {speed_target_wh[0]}m wide x {speed_target_wh[1]}m long")
    else:
        speed_source = SPEED_SOURCE
        speed_target_wh = SPEED_TARGET_WH

    detect = build_detector(args)

    if is_live:
        # For live streams, probe a single frame to get resolution/fps
        cap = open_capture(args.source)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        video_info = sv.VideoInfo(width=w, height=h, fps=fps, total_frames=0)
        print(f"Backend: {args.backend} | Live RTSP: {w}x{h} @ {fps}fps")
    else:
        video_info = sv.VideoInfo.from_video_path(args.source)
        print(f"Backend: {args.backend} | Video: {video_info.width}x{video_info.height} "
              f"@ {video_info.fps}fps, {video_info.total_frames} frames")

    # Scale annotation sizes to the video resolution so labels stay readable
    # on high-res (e.g. 4K) footage.
    resolution_wh = (video_info.width, video_info.height)
    thickness = sv.calculate_optimal_line_thickness(resolution_wh=resolution_wh)
    text_scale = sv.calculate_optimal_text_scale(resolution_wh=resolution_wh)
    panel_scale = max(0.85, video_info.width / 1400)   # size of the lane-counter card
    box_annotator = sv.BoxAnnotator(thickness=thickness)
    label_annotator = sv.LabelAnnotator(
        text_scale=text_scale,
        text_thickness=thickness,
        text_padding=int(text_scale * 6),
    )
    trace_annotator = sv.TraceAnnotator(thickness=thickness, trace_length=30)

    # ByteTrack assigns each vehicle a persistent id across frames. It expects
    # detections on consecutive frames, so use --stride 1 (the default) for it.
    tracker = sv.ByteTrack(frame_rate=int(video_info.fps))

    # Lane definitions come from a JSON file (pick_lanes.py) if given, else the
    # built-in LANE_ZONES. Each is (name, polygon-as-fractions).
    if args.lanes:
        with open(args.lanes) as f:
            lane_defs = [(d["name"], d["polygon"]) for d in json.load(f)]
        print(f"Loaded {len(lane_defs)} lane(s) from {args.lanes}")
    else:
        lane_defs = LANE_ZONES

    # Build a PolygonZone per lane. A vehicle counts toward a lane when its
    # bottom-center (tires) falls inside that lane's polygon.
    lane_zones = []
    if args.zones:
        for name, pts in lane_defs:
            polygon = np.array([[int(fx * video_info.width), int(fy * video_info.height)]
                                for fx, fy in pts])
            zone = sv.PolygonZone(polygon=polygon,
                                  triggering_anchors=(sv.Position.BOTTOM_CENTER,))
            lane_zones.append((name, zone))
    lane_ids = {name: set() for name, _ in lane_defs}  # unique track ids per lane

    # Speed estimation: map each vehicle's road position to metres, then fit a
    # line through the last ~1s of positions (robust to per-frame box jitter)
    # and lightly smooth the result so the displayed km/h stays stable.
    fps = int(video_info.fps)
    view_transformer = ViewTransformer(speed_source, speed_target_wh)
    source_zone = sv.PolygonZone(
        polygon=speed_source,
        triggering_anchors=(sv.Position.BOTTOM_CENTER,)) if args.speed else None
    speed_window = defaultdict(lambda: deque(maxlen=fps))  # tid -> (t_sec, y_m)
    speed_kmh = {}                       # tid -> smoothed speed
    min_samples = max(8, int(0.6 * fps))
    ema = 0.3                            # smoothing factor for displayed speed

    frames = live_frames(args.source) if is_live else sv.get_video_frames_generator(args.source)
    detections = sv.Detections.empty()
    inferred = 0

    id_to_class = {}   # tracker_id -> class name (first seen), for the Excel summary

    def run_loop(frame_iter, sink=None):
        nonlocal detections, inferred
        for i, frame in enumerate(frame_iter):
            if args.max_frames and i >= args.max_frames:
                break

            if i % args.stride == 0:
                detections = detect(frame)
                # Drop suppressed classes (e.g. the stray "Truckrotation" label).
                if EXCLUDE_CLASSES and len(detections):
                    names = detections.data.get("class_name", [])
                    keep = np.array([n not in EXCLUDE_CLASSES for n in names], dtype=bool)
                    detections = detections[keep]
                detections = tracker.update_with_detections(detections)
                inferred += 1

                names = detections.data.get("class_name", [])
                for tid, name in zip(detections.tracker_id, names):
                    id_to_class.setdefault(tid, name)

                for name, zone in lane_zones:
                    in_zone = zone.trigger(detections)
                    for tid in detections.tracker_id[in_zone]:
                        lane_ids[name].add(tid)

                if args.speed:
                    in_source = source_zone.trigger(detections)
                    anchors = detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                    warped = view_transformer.transform_points(anchors)
                    for tid, inside, point in zip(detections.tracker_id, in_source, warped):
                        if not inside:
                            continue
                        window = speed_window[tid]
                        window.append((i / fps, point[1]))
                        if len(window) >= min_samples:
                            t = np.array([a for a, _ in window])
                            y = np.array([b for _, b in window])
                            slope = np.polyfit(t, y, 1)[0]
                            kmh = abs(slope) * 3.6
                            prev = speed_kmh.get(tid)
                            speed_kmh[tid] = kmh if prev is None else ema * kmh + (1 - ema) * prev

                lane_summary = " | ".join(f"{n}={len(lane_ids[n])}" for n, _ in lane_zones)
                print(f"frame {i:>4}: {len(detections)} tracked | lanes: {lane_summary}")

            labels = []
            if detections.tracker_id is not None and detections.confidence is not None:
                class_names = detections.data.get("class_name", [])
                for name, tid, conf in zip(class_names, detections.tracker_id,
                                           detections.confidence):
                    spd = speed_kmh.get(tid) if args.speed else None
                    label = f"{name} {conf:.2f}"
                    if spd is not None:
                        label += f"  {int(spd)} km/h"
                    labels.append(label)

            annotated = frame.copy()
            for idx, (name, zone) in enumerate(lane_zones):
                color = LANE_COLORS[idx % len(LANE_COLORS)]
                cx = int(zone.polygon[:, 0].mean())
                cy = int(zone.polygon[:, 1].mean())
                _text(annotated, str(idx + 1), (cx - int(12 * text_scale), cy),
                      text_scale * 1.4, thickness + 1, color)
            annotated = trace_annotator.annotate(annotated, detections)
            annotated = box_annotator.annotate(annotated, detections)
            annotated = label_annotator.annotate(annotated, detections, labels)
            # Dashboard-style per-lane counter (lane-zone counts only).
            if lane_zones:
                lanes_data = [(name, len(lane_ids[name]), idx)
                              for idx, (name, _) in enumerate(lane_zones)]
                annotated = draw_lane_panel(annotated, lanes_data, panel_scale)

            if sink:
                sink.write_frame(annotated)

            if args.show:
                scale = args.window_width / annotated.shape[1]
                preview = cv2.resize(annotated, None, fx=scale, fy=scale)
                cv2.imshow("Vehicle Detection (press q to quit)", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    if is_live:
        run_loop(frames)
    else:
        with sv.VideoSink(args.output, video_info) as sink:
            run_loop(frames, sink)
        print(f"\nDone. Ran inference on {inferred} frame(s). Output written to {args.output}")

    if args.show:
        cv2.destroyAllWindows()

    if args.excel and not is_live:
        write_excel(args.excel, lane_defs, lane_ids, id_to_class, speed_kmh)
        print(f"Wrote per-lane summary to {args.excel}")


if __name__ == "__main__":
    main()
