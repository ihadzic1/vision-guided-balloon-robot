# Robolloon

Camera-guided balloon detection, tracking and laser pointing. Simulation first,
hardware later. The simulator is CoppeliaSim, driven from Python over the ZMQ
remote API. ROS 2 is a later transport choice for the physical stage, not the
current simulation stack.

## Run the robot

1. Install CoppeliaSim Edu (already installed on this machine at
   `C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu`).
2. Start CoppeliaSim and open `archive/coppelia-sim/scenes/balloon_robot.ttt`. The ZMQ add-on must be enabled (it is by default on this machine).
3. Run from this folder while CoppeliaSim is open:

```powershell
python -m robolloon.run --seconds 10 --views external --fusion auto --log data/runs/run.csv
```

The pipeline connects to the open simulator, runs and writes a CSV per frame in
`data/runs/`. Add `--launch` only if you want Python to start CoppeliaSim for
you; the stable path is to open it yourself.

## Test the cameras

Open `notebooks/camera_test.ipynb` and run the cells in order. It starts with
one setup and one scene, then can run all six setups (A to F). The measuring
cells read the CSVs with pandas, print the table, apply the rule and plot.

Rule: a setup wins only if it is at least 20 percent better in RMS pointing
error or pop rate, while time to lock and frame cost get no more than 20 percent
worse. Ties go to the simpler setup. Depth measurement is reported beside it.

Change geometry, detector or timing in `configs/default.yaml`, restart the
kernel, and rerun from the top.

## Depth camera readiness

Every view has a `depth_enabled` flag and the fusion stage has a depth range
step. With a depth camera: set `depth_enabled: true` on a view and
`fusion.range_mode: depth`; the pipeline reads metres from the sensor, takes the
median depth inside the detection box, adds the balloon radius to reach the
centre, and logs `range_m`, `range_source` and `gt_range_m`. With no depth
camera the normal (RGB-only) path is unchanged: stereo, apparent radius, plane.

## Layout

```text
robolloon/          the pipeline, plain module names
├── coppelia.py     ZMQ adapter: images, depth, joints, truth, balloon motion
├── config.py       typed settings from configs/default.yaml
├── kinematics.py   transforms, FK, IK, Jacobian, projection, triangulation
├── cameras.py      three views, association, fusion, range sources
├── scene.py        synthetic renderer and balloon scenes
├── capture.py      synthetic, video, image folder and webcam sources
├── detect.py       HSV baseline + optional Ultralytics adapter
├── track.py        stability filter, tracker, scan policy
├── gimbal.py       aim, rate limit, joint limits
├── laser.py        virtual beam, spot detection, pop dwell
├── safety.py       interlock, arming timer, watchdog
├── logging.py      CSV rows and run metadata
├── evaluate.py     metrics, distance error, camera decision rule
├── run.py          end-to-end loop and CLI
configs/default.yaml          every tunable
notebooks/camera_test.ipynb   the camera test
archive/coppelia-sim/         colleague's original demo and .ttt scene
data/runs/                    logs and results (generated)
```

## Install

```powershell
python -m pip install -r requirements.txt
```

## Safety

Class 2 laser, 650 nm, at most 1 mW, fixed to the gimbal, fail-closed, hardware
switch in series. Simulation only until you decide otherwise.