"""
Find frames that contain specific vehicle types, for targeted labeling.

Blind sampling (extract_frames.py) gives mostly cars. To fix class imbalance you
need frames that actually contain the rare class. This runs a detector over the
video and saves only frames where a target class (e.g. truck, bus) appears, so
you can label those for your custom classes.

Uses a bigger model (yolo11m) for better recall on the rare classes.

Examples:
    # pull frames containing trucks or buses
    python find_frames.py --source clip.mp4 --classes truck bus --output-dir frames_trucks
"""
import argparse
import os
from datetime import datetime

import cv2
import supervision as sv
from ultralytics import YOLO

# COCO class name -> id
COCO_IDS = {"bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}


def main():
    p = argparse.ArgumentParser(description="Find frames containing target vehicle types")
    p.add_argument("--source", required=True, help="video file path")
    p.add_argument("--classes", nargs="+", default=["truck", "bus"],
                   help="COCO classes to look for (default: truck bus)")
    p.add_argument("--output-dir", default="frames_targeted", help="where to save JPGs")
    p.add_argument("--model", default="yolo11m.pt", help="detector (bigger = better recall)")
    p.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    p.add_argument("--min-gap", type=int, default=8,
                   help="min frames between saves (avoids near-duplicate saves)")
    p.add_argument("--max", type=int, default=0, help="stop after saving N frames")
    args = p.parse_args()

    target_ids = [COCO_IDS[c] for c in args.classes if c in COCO_IDS]
    if not target_ids:
        raise SystemExit(f"No valid classes in {args.classes}. Choose from {list(COCO_IDS)}")

    os.makedirs(args.output_dir, exist_ok=True)
    model = YOLO(args.model)

    saved = 0
    last_saved = -10_000
    info = sv.VideoInfo.from_video_path(args.source)
    print(f"Scanning {args.source} ({info.total_frames} frames) for {args.classes} "
          f"with {args.model}…")

    for i, frame in enumerate(sv.get_video_frames_generator(args.source)):
        if i - last_saved < args.min_gap:
            continue
        r = model(frame, conf=args.conf, classes=target_ids, verbose=False)[0]
        if len(r.boxes) == 0:
            continue
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        cv2.imwrite(os.path.join(args.output_dir, f"truck_{saved:05d}_{stamp}.jpg"), frame)
        saved += 1
        last_saved = i
        n = len(r.boxes)
        print(f"  frame {i:>5}: {n} target vehicle(s) -> saved ({saved} total)")
        if args.max and saved >= args.max:
            break

    print(f"\nDone. Saved {saved} frame(s) with {args.classes} to {args.output_dir}/")


if __name__ == "__main__":
    main()
