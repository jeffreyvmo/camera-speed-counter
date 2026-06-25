"""
Extract frames from a video file or live RTSP feed for labeling (e.g. Roboflow).

Samples frames at an interval rather than consecutively — back-to-back frames are
near-duplicates and hurt training. Saves JPGs ready to upload to a dataset.

For a good custom-training set, aim for variety: different times of day, traffic
density, weather, and plenty of the hard cases (distant / occluded vehicles).

Examples:
    # ~1 frame/sec from a recording, up to 300 frames
    python extract_frames.py --source clip.mp4 --interval 1 --max 300

    # from the live camera (RTSP_URL in .env): 1 frame every 2s for 10 minutes
    python extract_frames.py --source live --interval 2 --duration 600
"""
import argparse
import os
import time
from datetime import datetime

import cv2

# Reuse the RTSP open/reconnect helpers and .env loading from the main script.
from detect_video import open_capture, live_frames


def file_frames(path):
    """Yield frames from a video file."""
    cap = open_capture(path)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
    cap.release()


def main():
    p = argparse.ArgumentParser(description="Extract frames for labeling")
    p.add_argument("--source", required=True,
                   help="video file path, or 'live' for RTSP_URL in .env")
    p.add_argument("--output-dir", default="frames", help="where to save JPGs")
    p.add_argument("--interval", type=float, default=1.0,
                   help="save one frame every N seconds (default 1)")
    p.add_argument("--every", type=int, default=0,
                   help="alternatively, save every Nth frame (overrides --interval)")
    p.add_argument("--max", type=int, default=0,
                   help="stop after saving N frames (0 = no limit)")
    p.add_argument("--duration", type=float, default=0,
                   help="live: stop after N seconds (0 = until interrupted)")
    p.add_argument("--prefix", default="frame", help="filename prefix")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    is_live = args.source.lower() == "live"
    if is_live:
        url = os.getenv("RTSP_URL")
        if not url:
            raise ValueError("RTSP_URL not set in .env — add it and try again.")
        frames = live_frames(url)
        fps = 25.0  # streams don't report a reliable fps; assume 25 for timing
    else:
        probe = open_capture(args.source)
        fps = probe.get(cv2.CAP_PROP_FPS) or 25.0
        probe.release()
        frames = file_frames(args.source)

    stride = args.every if args.every > 0 else max(1, int(round(args.interval * fps)))
    print(f"source={'live' if is_live else args.source} | fps~{fps:.0f} | "
          f"saving every {stride} frame(s) -> {args.output_dir}/")

    saved = 0
    start = time.time()
    for i, frame in enumerate(frames):
        if args.duration and (time.time() - start) >= args.duration:
            break
        if i % stride != 0:
            continue
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        cv2.imwrite(os.path.join(args.output_dir, f"{args.prefix}_{saved:05d}_{stamp}.jpg"),
                    frame)
        saved += 1
        if saved % 25 == 0:
            print(f"  saved {saved} frames…")
        if args.max and saved >= args.max:
            break

    print(f"Done. Saved {saved} frame(s) to {args.output_dir}/")


if __name__ == "__main__":
    main()
