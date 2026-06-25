# Project Notes — commands & how-to

Reference for running the pipeline, drawing lanes, calibrating speed, and training
your own model. (The story and results are in [`README.md`](README.md).)

## Setup
```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
A generic YOLO model (`yolo11n.pt`) auto-downloads on first run. Videos, datasets,
and trained weights are gitignored — they're not in the repo.

Grab a free sample traffic video to try it:
```bash
python -c "from supervision.assets import download_assets, VideoAssets; download_assets(VideoAssets.VEHICLES)"
```
(creates `vehicles.mp4`)

## Run the pipeline
```bash
# detection + lane counting + speed + a per-lane Excel summary, with a preview window
python detect_video.py --source vehicles.mp4 --backend yolo --model yolo11n.pt \
    --imgsz 1280 --lanes lanes.json --show
```
Swap `--model` for your own trained `.pt` once you have one. Outputs an annotated
video and `results.xlsx` (both gitignored).

**Useful flags**
- `--backend yolo` (local) or `roboflow` (hosted API; `--model project/version`)
- `--imgsz 1280` — higher inference resolution; catches small/distant vehicles
- `--lanes <file>` — lane polygons from `pick_lanes.py`
- `--speed-cal <file>` — speed calibration from `calibrate_speed.py` / `calibrate_maps.py`
- `--no-zones` / `--no-speed` — turn those stages off
- `--source live` — read an RTSP feed (set `RTSP_URL` in a `.env` file)

## Draw lane zones
```bash
python pick_lanes.py --source vehicles.mp4 --frame 100 --output lanes.json
```
Click each lane's corners → `n` for the next lane → `s` to save. Coordinates are
stored as fractions of the frame, so they scale to any resolution.

## Calibrate speed
Two ways to turn pixels into real metres:

**A. Camera geometry** (if you know the mounting height/tilt/FOV):
```bash
python calibrate_speed.py --source snapshot.jpg --output speed_cal.json
```

**B. Measured distance — the "Google Maps" method** (no camera specs needed):
On Google Maps satellite, measure a rectangle on the road (width across + length
along, in metres). Then click those 4 corners in the video:
```bash
python calibrate_maps.py --source snapshot.jpg --width 10.36 --length 48.8 \
    --output speed_cal.json
```

## Train your own model (free, local)
1. Label data in [Roboflow](https://roboflow.com) and **Download Dataset** (free) →
   unzip to `dataset/`, set the paths in `dataset/data.yaml` to absolute.
2. Train:
   ```bash
   yolo detect train data=dataset/data.yaml model=yolo11n.pt epochs=80 \
       patience=15 imgsz=640 device=mps
   ```
3. Use the result: copy `runs/.../weights/best.pt` to the project root and pass it
   with `--model`.

Tip: class **balance** matters more than image count — make sure every class has
enough examples.

## Collecting training frames
```bash
python extract_frames.py --source clip.mp4 --interval 1 --max 300   # sample frames
python find_frames.py --source clip.mp4 --classes truck bus         # frames with a target class
```

## Tools
- `tools/speed_debug.py` — diagnostic that shows how noisy the raw speed signal is
  vs the smoothed estimate (run from the repo root).

## Notes
- **Calibration is per-camera-angle.** Lane zones and the speed transform are
  specific to one camera's exact view and must be redrawn if it moves.
- The default `SPEED_SOURCE` in `detect_video.py` is an example; always set your own
  via `--speed-cal` for real footage.
