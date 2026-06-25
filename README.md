# Camera-Based Vehicle Detection, Lane Counting and Speed Estimation

A computer vision project that counts vehicles per lane and estimates speed from existing traffic cameras.

<img src="docs/demo.gif" width="320" alt="Live demo: detection, lane counting and speed" />


## The Idea

I work as a testing specialist deploying AXIS cameras and Wavetronix radar sensors on traffic projects. The Wavetronix sensor (the "NITS" data) reads how many vehicles pass in each lane and how fast they are going, data that feeds traffic management systems to improve mobility.

But it is a dedicated sensor: it costs material and labor to install, and it has to be configured and tuned before it reads reliably. Meanwhile, on those same projects, we already had traffic cameras pointed at the exact same lanes.

So the question: can computer vision pull the same counts and speeds out of cameras that are already installed and save the cost of the extra sensor?

This was a learning project to find out.




---

## How I Built It

### 1. Training a Model to Detect Vehicles

I started with a generic model (COCO, 80 object classes) but it was too general. Trained on everything from people to animals, it struggled with the specific overhead traffic view. So I trained my own.

I used Roboflow to label data: I pulled real footage, sample videos, and existing datasets and labeled cars to start. The labeling workflow was fast and dataset management was clean, which let me focus on the pipeline logic rather than data wrangling. Roboflow handled the train/val/test split and augmentation automatically, and the dataset export dropped straight into the YOLO training command without any conversion work.

I went through several iterations learning what not to do. An early model scored badly until I figured out the problem was class balance, not image count. Cleaning that up and retraining made the biggest jump in accuracy. I trained the model locally and tuned the confidence threshold until it was reliably detecting vehicles.

<img width="1100" height="620" alt="roboflow" src="https://github.com/user-attachments/assets/db0a7900-36d7-43e8-9d1e-c3f3ef5e0e0e" />


### 2. Counting Per Lane

Once detection was solid, I added lane counting. I grabbed a frame, drew the lane polygon zones, and set it to count a vehicle when its bottom center point (where the tires meet the road) enters a lane. A vehicle only counts once per lane, matching how the radar sensor reports per-lane volume.

<img width="900" height="1599" alt="lanes" src="https://github.com/user-attachments/assets/04841717-bfb9-4b42-94c2-6ce8ce0be9bd" />


### 3. Measuring Speed

I marked a speed zone on the road and calibrated it using real camera geometry: mounting height, tilt angle, and field of view pulled directly from site drawings on a project I was deployed on. That gave me the perspective math to convert pixels into real metres and then into km/h.

One thing I had to fix: raw frame-to-frame speed was extremely jumpy, ranging from 2 to over 600 km/h on the same vehicle. I fixed it by fitting the vehicle's position over a full second of frames instead of comparing two frames directly. That brought it down to about plus or minus 1 km/h variance.

<img width="900" height="1599" alt="speed" src="https://github.com/user-attachments/assets/f1e533e3-d42d-420a-930b-0935bbf9c60d" />

### 4. Validating Against the Real Sensor

To check accuracy I recorded a short clip from a camera that also had a Wavetronix sensor on the same lanes and compared the two. Note: this is a small sample since full traffic was not flowing, but it was enough to compare the pipeline against real ground truth.

| Metric | Wavetronix (NITS) | This pipeline |
|---|---|---|
| Vehicle counts | 3 (2 / 1 lane split) | 3 (2 / 1 split), exact match |
| Speed (clean tracks) | 40 to 43 km/h | Within 0.5 to 7% |

Counts matched exactly and speeds were within 7% on cleanly tracked vehicles.

### 5. Demo on Footage I Never Trained On

For a clean demo I ran it on a public street in Brickell, Miami, footage I never used during training, to see if it generalizes. The footage is not from a traffic camera, but it was selected because it matches the angle and properties of one: overhead view, fixed position, and consistent lane structure.

I calibrated using Google Maps street view and the measure distance tool since I did not have site drawings for that location.

It detected, counted, and read speeds across all lanes. Note on the Miami speeds: that calibration distance is approximate since it came from Google Maps rather than a site survey. In a real deployment you would measure it precisely from drawings or camera geometry as I did in the validation above. Relative speeds (which car is faster) hold regardless; only the absolute number scales with that measurement.

▶ [Watch the full demo video](docs/miami_demo.mp4)

---

## Lessons Learned

- **Tracking is the backbone.** Detection alone is just flickering boxes. Giving each vehicle a persistent ID across frames is what makes counting and speed possible.
- **Data quality beats quantity.** Balancing classes mattered more than adding more images. A couple of underrepresented classes tanked an early model until I cleaned them out.
- **Always test on footage the model never trained on.** Testing on training video looks great but is not honest. I made this mistake early and caught it.
- **Calibration is per camera.** Lane zones and the speed math are specific to each camera's exact angle and have to be redone if it moves.
- **Be honest about what is measured vs estimated.** The relative results are solid. Absolute speed is only as good as the calibration input.

---

## What's Next

This started as an idea on the job. Natural next steps: run it live on RTSP camera feeds, train per-site models for different camera angles, and validate counts over longer windows with more traffic volume.

---

## Tech Stack

Python, Ultralytics YOLO (detection and local training), Supervision (tracking, zones, annotation), OpenCV (video and perspective math), Roboflow (labeling and dataset management)

---

## Run It

> The trained model (`car_v6.pt`) is not included in this repo. Place it in the root directory before running. Contact me if you want to test it.

```bash
pip install -r requirements.txt

# Detection, lanes, and speed with a live preview window
python detect_video.py --source vehicles.mp4 --backend yolo --model car_v6.pt \
    --imgsz 1280 --lanes lanes.json --show
```

Draw lane zones with `pick_lanes.py`. Calibrate speed from camera geometry with `calibrate_speed.py`, or from a measured road distance with `calibrate_maps.py`. All commands are in `PROJECT_NOTES.md`.

---

*Screenshots use public and non-sensitive footage. The trained model, site footage, and sensor data are kept private.*
