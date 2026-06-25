"""
Speed calibration tool for a fixed PTZ camera.

Click 4 points on the road forming a trapezoid:
  1. Near-left   (bottom of image, left lane edge)
  2. Near-right  (bottom of image, right lane edge)
  3. Far-right   (top of image, right lane edge)
  4. Far-left    (top of image, left lane edge)

The tool uses camera geometry (height + tilt + FOV) to convert pixel
positions to real-world metres, then writes SPEED_SOURCE and
SPEED_TARGET_WH into .env so detect_video.py picks them up.

Controls:
    left click   place a point (in order: near-L, near-R, far-R, far-L)
    u            undo last point
    s            compute + save calibration
    q / Esc      quit without saving
"""
import argparse
import os
import json
import numpy as np
import cv2
from dotenv import load_dotenv, set_key

load_dotenv()

# Camera specs — AXIS Q6225-LE at zoom=1
CAMERA_HEIGHT_M  = float(os.getenv("CAMERA_HEIGHT_M",  "10.0"))
CAMERA_TILT_DEG  = float(os.getenv("CAMERA_TILT_DEG",  "17.19"))   # degrees below horizontal
HFOV_DEG         = float(os.getenv("HFOV_DEG",          "63.8"))
VFOV_DEG         = float(os.getenv("VFOV_DEG",          "37.0"))
LANE_WIDTH_M     = float(os.getenv("LANE_WIDTH_M",      "3.75"))

POINT_LABELS = ["Near-Left", "Near-Right", "Far-Right", "Far-Left"]
COLORS = [(0, 255, 0), (0, 200, 255), (0, 100, 255), (255, 100, 0)]


def pixel_to_ground(px, py, img_w, img_h):
    """Convert a pixel coordinate to (x_metres, y_metres) on the ground plane.

    y_metres = distance along road away from camera base
    x_metres = lateral offset (positive = right)
    """
    # Angle below horizontal for this pixel row
    vert_offset = (py / img_h - 0.5) * VFOV_DEG
    angle_v = CAMERA_TILT_DEG + vert_offset          # degrees below horizontal

    if angle_v <= 0.5:
        return None   # at or above horizon — can't project to ground

    y_m = CAMERA_HEIGHT_M / np.tan(np.radians(angle_v))

    # Lateral angle for this pixel column
    horiz_offset = (px / img_w - 0.5) * HFOV_DEG
    x_m = y_m * np.tan(np.radians(horiz_offset))

    return (x_m, y_m)


def main():
    parser = argparse.ArgumentParser(description="Speed calibration tool")
    parser.add_argument("--source", default="snapshot.jpg", help="reference image")
    parser.add_argument("--output", default="speed_cal.json", help="calibration output")
    parser.add_argument("--window-width", type=int, default=1280)
    args = parser.parse_args()

    frame = cv2.imread(args.source)
    if frame is None:
        raise SystemExit(f"Could not read {args.source}")

    img_h, img_w = frame.shape[:2]
    scale = args.window_width / img_w
    base = cv2.resize(frame, None, fx=scale, fy=scale)
    disp_h, disp_w = base.shape[:2]

    points = []   # display-space (x, y)

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    win = "Speed calibration  |  click: near-L, near-R, far-R, far-L  |  u=undo  s=save  q=quit"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        canvas = base.copy()

        # Draw placed points and lines
        for i, (x, y) in enumerate(points):
            cv2.circle(canvas, (x, y), 6, COLORS[i], -1)
            label = POINT_LABELS[i]
            cv2.putText(canvas, label, (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[i], 2)

        if len(points) == 4:
            arr = np.array(points, np.int32)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [arr], (255, 255, 100))
            canvas = cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0)
            cv2.polylines(canvas, [arr], True, (255, 255, 100), 2)

        hint = f"Point {len(points)+1}/4: {POINT_LABELS[len(points)] if len(points) < 4 else 'done — press s to save'}"
        cv2.putText(canvas, hint, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(win, canvas)

        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("u") and points:
            points.pop()
        elif key == ord("s") and len(points) == 4:
            # Convert display coords back to full-res image coords
            full_pts = [(int(x / scale), int(y / scale)) for x, y in points]

            # Project each to ground plane
            ground = []
            for px, py in full_pts:
                gp = pixel_to_ground(px, py, img_w, img_h)
                if gp is None:
                    print(f"  WARNING: point ({px},{py}) is at/above horizon — move it lower.")
                    break
                ground.append(gp)
            else:
                xs = [g[0] for g in ground]
                ys = [g[1] for g in ground]

                width_m  = max(xs) - min(xs)
                length_m = max(ys) - min(ys)

                # Snap width to nearest lane multiple for accuracy
                lanes = round(width_m / LANE_WIDTH_M)
                width_snapped = lanes * LANE_WIDTH_M

                print(f"\nCalibration zone:")
                print(f"  Pixel points (full res): {full_pts}")
                print(f"  Ground coords (m):       {[(round(x,1), round(y,1)) for x,y in ground]}")
                print(f"  Width:  {width_m:.2f}m  → snapped to {lanes} lanes × {LANE_WIDTH_M}m = {width_snapped:.2f}m")
                print(f"  Length: {length_m:.1f}m along road")

                cal = {
                    "SPEED_SOURCE": [list(p) for p in full_pts],
                    "SPEED_TARGET_W": round(width_snapped, 2),
                    "SPEED_TARGET_H": round(length_m, 1),
                    "ground_coords_m": [(round(x, 2), round(y, 2)) for x, y in ground],
                    "camera": {
                        "height_m": CAMERA_HEIGHT_M,
                        "tilt_deg": CAMERA_TILT_DEG,
                        "hfov_deg": HFOV_DEG,
                        "vfov_deg": VFOV_DEG,
                        "lane_width_m": LANE_WIDTH_M
                    }
                }
                with open(args.output, "w") as f:
                    json.dump(cal, f, indent=2)
                print(f"\nSaved to {args.output}")
                print(f"\nAdd to detect_video.py:")
                print(f"  SPEED_SOURCE    = np.array({full_pts})")
                print(f"  SPEED_TARGET_WH = ({width_snapped:.2f}, {length_m:.1f})")
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
