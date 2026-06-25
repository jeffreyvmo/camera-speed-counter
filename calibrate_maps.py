"""
Distance-based speed calibration — the "Google Maps" method.

For footage where you DON'T know the camera's height/tilt (stock clips, a phone on
an overpass) but you CAN measure real-world distances on the road from Google Maps
satellite (or standard lane markings):

  1. On Google Maps, measure a rectangle on the road — its WIDTH across the road
     and its LENGTH along the road, in metres.
  2. Run this tool and click that rectangle's 4 corners in the video, in order:
        Near-Left → Near-Right → Far-Right → Far-Left
  3. It writes a speed_cal JSON that detect_video.py reads with --speed-cal.

Example:
    python calibrate_maps.py --source snapshot_miami.jpg --width 3.5 --length 30 \
        --output speed_cal_miami.json

Controls:  left click = place point (4 total) · u = undo · s = save · q/Esc = quit
"""
import argparse
import json

import cv2
import numpy as np

LABELS = ["Near-Left", "Near-Right", "Far-Right", "Far-Left"]
COLORS = [(0, 255, 0), (0, 200, 255), (0, 100, 255), (255, 100, 0)]


def main():
    p = argparse.ArgumentParser(description="Distance-based speed calibration")
    p.add_argument("--source", required=True, help="snapshot image or video")
    p.add_argument("--width", type=float, required=True,
                   help="rectangle width ACROSS the road, in metres")
    p.add_argument("--length", type=float, required=True,
                   help="rectangle length ALONG the road, in metres")
    p.add_argument("--output", default="speed_cal.json")
    p.add_argument("--window-width", type=int, default=1100)
    args = p.parse_args()

    img = cv2.imread(args.source)
    if img is None:
        cap = cv2.VideoCapture(args.source)
        ok, img = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"Could not read {args.source}")

    h, w = img.shape[:2]
    scale = args.window_width / w
    base = cv2.resize(img, None, fx=scale, fy=scale)
    pts = []

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((int(x / scale), int(y / scale)))

    win = "Maps calibration | click NearL, NearR, FarR, FarL | u=undo s=save q=quit"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        c = base.copy()
        disp = [(int(px * scale), int(py * scale)) for px, py in pts]
        if len(disp) >= 2:
            cv2.polylines(c, [np.array(disp, np.int32)], len(disp) == 4,
                          (0, 255, 255), 2)
        for i, dp in enumerate(disp):
            cv2.circle(c, dp, 5, COLORS[i], -1)
            cv2.putText(c, LABELS[i], (dp[0] + 6, dp[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[i], 2)
        cv2.putText(c, f"{len(pts)}/4 points   rectangle = {args.width}m x {args.length}m",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(win, c)

        k = cv2.waitKey(20) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("u") and pts:
            pts.pop()
        if k == ord("s") and len(pts) == 4:
            data = {
                "SPEED_SOURCE": [list(pt) for pt in pts],
                "SPEED_TARGET_W": args.width,
                "SPEED_TARGET_H": args.length,
            }
            with open(args.output, "w") as f:
                json.dump(data, f, indent=2)
            print(f"Saved {args.output}  ({args.width}m x {args.length}m)")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
