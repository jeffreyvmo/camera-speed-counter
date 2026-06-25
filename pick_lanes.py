"""
Interactive lane-zone editor.

Opens a frame from the video and lets you click the corners of each lane to
build polygon zones. Coordinates are saved as fractions of the frame size (so
they scale to any resolution) into a JSON file that detect_video.py can load
with --lanes.

Controls (mouse + keyboard, focus must be on the window):
    left click   add a corner to the current lane
    n            finish current lane, start the next one
    u            undo the last point
    c            clear the current (unfinished) lane
    s            save all lanes to the output file and quit
    q / Esc      quit without saving

Tip: click each lane's 4 corners in order (e.g. top-left, top-right,
bottom-right, bottom-left). 3+ points per lane is enough.

Example:
    python pick_lanes.py --source vehicles.mp4 --output lanes.json
    python detect_video.py --source vehicles.mp4 --backend yolo --lanes lanes.json --show
"""
import argparse
import json

import cv2
import numpy as np

COLORS = [(0, 255, 0), (0, 140, 255), (255, 200, 0), (200, 0, 255),
          (255, 0, 0), (0, 255, 255)]


def main():
    parser = argparse.ArgumentParser(description="Interactive lane-zone editor")
    parser.add_argument("--source", required=True, help="input video path")
    parser.add_argument("--output", default="lanes.json", help="where to save lanes")
    parser.add_argument("--frame", type=int, default=20, help="frame number to draw on")
    parser.add_argument("--window-width", type=int, default=1280, help="window width")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.source)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read frame {args.frame} from {args.source}")

    full_h, full_w = frame.shape[:2]
    scale = args.window_width / full_w
    base = cv2.resize(frame, None, fx=scale, fy=scale)
    disp_h, disp_w = base.shape[:2]

    lanes = []          # finished lanes, each a list of (x, y) in display coords
    current = []        # points of the lane being drawn

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append((x, y))

    window = "Lane editor  |  click corners, n=next lane, u=undo, s=save, q=quit"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    while True:
        canvas = base.copy()
        # draw finished lanes
        for i, pts in enumerate(lanes):
            color = COLORS[i % len(COLORS)]
            arr = np.array(pts, np.int32)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [arr], color)
            canvas = cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0)
            cv2.polylines(canvas, [arr], True, color, 2)
            cx, cy = arr[:, 0].mean(), arr[:, 1].min()
            cv2.putText(canvas, f"Lane {i + 1}", (int(cx) - 30, int(cy) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        # draw the lane being edited
        color = COLORS[len(lanes) % len(COLORS)]
        for p in current:
            cv2.circle(canvas, p, 4, color, -1)
        if len(current) >= 2:
            cv2.polylines(canvas, [np.array(current, np.int32)], False, color, 2)
        hint = f"Lane {len(lanes) + 1}: {len(current)} pts   (saved lanes: {len(lanes)})"
        cv2.putText(canvas, hint, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)

        cv2.imshow(window, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key in (ord("q"), 27):           # q or Esc
            break
        elif key == ord("u") and current:   # undo last point
            current.pop()
        elif key == ord("c"):               # clear current lane
            current.clear()
        elif key == ord("n") and len(current) >= 3:  # finish this lane
            lanes.append(current.copy())
            current.clear()
        elif key == ord("s"):               # save and quit
            if len(current) >= 3:
                lanes.append(current.copy())
                current.clear()
            data = [
                {
                    "name": f"Lane {i + 1}",
                    "polygon": [[round(x / disp_w, 4), round(y / disp_h, 4)]
                                for x, y in pts],
                }
                for i, pts in enumerate(lanes)
            ]
            with open(args.output, "w") as f:
                json.dump(data, f, indent=2)
            print(f"Saved {len(data)} lane(s) to {args.output}")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
