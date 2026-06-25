"""Diagnostic: how noisy is the per-vehicle speed signal?

Runs detection+tracking, transforms each vehicle's bottom-center to metres, and
for every track compares the frame-to-frame instantaneous speed (what flickers)
against a regression-smoothed speed over the whole track.
"""
import os
import sys
import numpy as np
import supervision as sv
from collections import defaultdict
from ultralytics import YOLO

# Allow importing detect_video.py from the repo root (this file lives in tools/).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detect_video import (ViewTransformer, SPEED_SOURCE, SPEED_TARGET_WH,
                          VEHICLE_CLASS_IDS)

VIDEO = "vehicles.mp4"
info = sv.VideoInfo.from_video_path(VIDEO)
fps = int(info.fps)
model = YOLO("yolo11n.pt")
tracker = sv.ByteTrack(frame_rate=fps)
vt = ViewTransformer(SPEED_SOURCE, SPEED_TARGET_WH)
src = sv.PolygonZone(polygon=SPEED_SOURCE,
                     triggering_anchors=(sv.Position.BOTTOM_CENTER,))

hist = defaultdict(list)  # tid -> [(frame, y_metres)]
for i, frame in enumerate(sv.get_video_frames_generator(VIDEO)):
    det = model(frame, conf=0.6, classes=VEHICLE_CLASS_IDS,
                agnostic_nms=True, verbose=False)[0]
    det = tracker.update_with_detections(sv.Detections.from_ultralytics(det))
    if len(det) == 0:
        continue
    inside = src.trigger(det)
    pts = vt.transform_points(det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
    for tid, ins, p in zip(det.tracker_id, inside, pts):
        if ins:
            hist[tid].append((i, float(p[1])))

print(f"\nfps={fps}\n")
print(f"{'id':>3} {'n':>4} {'reg km/h':>9} {'inst min/med/max':>20}")
for tid, samples in sorted(hist.items()):
    if len(samples) < fps // 2:
        continue
    f = np.array([s[0] for s in samples], float)
    y = np.array([s[1] for s in samples], float)
    df = np.diff(f)
    inst = np.abs(np.diff(y)) / (df / fps) * 3.6
    A = np.vstack([f / fps, np.ones_like(f)]).T
    slope = np.linalg.lstsq(A, y, rcond=None)[0][0]
    reg = abs(slope) * 3.6
    print(f"{tid:>3} {len(samples):>4} {reg:>9.0f} "
          f"{inst.min():>5.0f}/{np.median(inst):>3.0f}/{inst.max():>4.0f}")
