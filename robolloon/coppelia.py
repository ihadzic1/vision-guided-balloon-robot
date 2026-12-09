"""CoppeliaSim backend for Robolloon.

The archived scene is opened over the ZMQ remote API. The Python pipeline never
sees simulator handles: this module gives it frames, joint angles and ground
truth through the same interfaces as the synthetic backend.

CoppeliaSim coordinates and conventions:

- world is +Z up, +X forward, matching the pipeline.
- a vision sensor's local +Z is forward, +X left, +Y up. The OpenCV camera
  pose used by the pipeline has +X right and +Y down, so the rotation columns
  are flipped in X and Y when a pose is sent to a sensor.
- ``getVisionSensorImg`` returns bottom-up RGB; ``getVisionSensorDepth`` with
  option 1 returns metres as float32.

Balloons move on deterministic slow sine paths around their scene positions.
A hit hides the balloon below the floor; ``restore`` puts everything back.
"""

from __future__ import annotations

import math
import pathlib
import time
from typing import Sequence

import cv2
import numpy as np

from robolloon import config, kinematics as kin

ROOT = pathlib.Path(__file__).resolve().parents[1]
SENSOR_FLIP = np.diag([-1.0, -1.0, 1.0])


def connect(cfg, launch: bool = False, headless: bool = True):
    """Connect to CoppeliaSim. Optionally start it with the configured scene.

    When ``launch`` is true the simulator is started as a normal subprocess and
    we wait for its ZMQ port before creating the client. This avoids the Python
    client's in-process launcher, which keeps the interpreter alive on exit.
    """
    from coppeliasim_zmqremoteapi_client import RemoteAPIClient

    proc = None
    if launch:
        import subprocess
        import time

        args = [cfg.coppelia.executable]
        if headless:
            args.append("-h")
        args.append(str(ROOT / cfg.coppelia.scene))
        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        # The ZMQ add-on opens its port about two seconds after start. The
        # client itself launches a second simulator on import, so connect
        # only once the port is live.
        import socket

        for _ in range(120):
            try:
                with socket.create_connection((cfg.coppelia.host, cfg.coppelia.port), 0.2):
                    break
            except OSError:
                if proc.poll() is not None:
                    raise RuntimeError("CoppeliaSim exited before ZMQ was ready")
                time.sleep(0.25)
        else:
            proc.terminate()
            raise RuntimeError("CoppeliaSim ZMQ port did not open in time")

        # The add-on opens the port before the API is fully ready. Wait a
        # moment, then retry require until the server answers.
        time.sleep(1.0)

    last_error = None
    client = None
    sim = None
    for _ in range(20):
        client = RemoteAPIClient(host=cfg.coppelia.host, port=cfg.coppelia.port)
        try:
            sim = client.require("sim")
            break
        except Exception as exc:
            last_error = exc
            try:
                client.context.term()
            except Exception:
                pass
            time.sleep(0.5)
    if sim is None:
        if proc is not None:
            proc.terminate()
        raise RuntimeError(f"CoppeliaSim ZMQ API was not ready: {last_error}")
    return CoppeliaSession(cfg, client, sim, proc)


def _pose_to_sensor_matrix(pose: np.ndarray) -> list[float]:
    return np.column_stack((pose[:3, :3] @ SENSOR_FLIP, pose[:3, 3])).ravel().tolist()


def _image_from_bytes(data, width: int, height: int) -> np.ndarray:
    return np.frombuffer(bytes(data), dtype=np.uint8).reshape(height, width, 3)[::-1, :, ::-1].copy()


def _depth_from_bytes(data, width: int, height: int) -> np.ndarray:
    return np.frombuffer(bytes(data), dtype=np.float32).reshape(height, width)[::-1].copy()


def _ray_sphere(origin: np.ndarray, direction: np.ndarray,
                centre: np.ndarray, radius: float) -> float | None:
    offset = origin - centre
    b = 2.0 * float(np.dot(offset, direction))
    c = float(np.dot(offset, offset) - radius ** 2)
    discriminant = b * b - 4.0 * c
    if discriminant < 0.0:
        return None
    roots = [(-b - math.sqrt(discriminant)) / 2.0, (-b + math.sqrt(discriminant)) / 2.0]
    positive = [value for value in roots if value > 1e-6]
    return min(positive) if positive else None


class CoppeliaGimbal:
    """Commands the two archived kinematic joints in radians."""

    def __init__(self, session: "CoppeliaSession"):
        self.session = session
        self.q = np.zeros(2, dtype=float)

    def command(self, yaw: float, pitch: float) -> None:
        self.q = np.array([float(yaw), float(pitch)], dtype=float)
        self.session.set_joints(self.q)

    def state(self) -> tuple[float, float]:
        return float(self.q[0]), float(self.q[1])

    def step(self, dt: float) -> None:
        self.session.step(float(dt))


class CoppeliaSession:
    """Frame source, gimbal driver and ground truth for one simulation run."""

    def __init__(self, cfg, client, sim, proc=None):
        self.cfg = cfg
        self.client = client
        self.sim = sim
        self.proc = proc
        base = np.asarray(self.cfg.gimbal.base, dtype=float)
        self.geo = kin.Geometry(
            base_pose=kin.translation(*base),
            pan_origin=base.copy(),
            pan_rotation=np.eye(3),
            L1=float(self.cfg.gimbal.L1),
            L2=float(self.cfg.gimbal.L2),
            pan_limit=float(np.deg2rad(self.cfg.gimbal.pan_limit_deg)),
            pitch_limit=float(np.deg2rad(self.cfg.gimbal.pitch_limit_deg)),
        )
        self.joints: dict[str, int] = {}
        self.balloons: dict[int, int] = {}
        self.original: dict[int, np.ndarray] = {}
        self.popped: set[int] = set()
        self.sensors: dict[str, int] = {}
        self.drawing = None
        self.shot = None
        self.t = 0.0
        self.scene_id = 0
        self.gimbal = CoppeliaGimbal(self)
        self.started = False
        self.stepping = False

    def prepare(self, views: Sequence[str], scene_id: int = 0) -> None:
        sim = self.sim
        self.scene_id = int(scene_id)
        self.joints = {
            "pan": sim.getObject("/base/pan"),
            "tilt": sim.getObject("/base/pan/holder/tilt"),
        }
        for handle in self.joints.values():
            sim.setJointMode(handle, sim.jointmode_kinematic, 0)
            sim.setJointPosition(handle, 0.0)
        count = min(int(self.cfg.sim.balloons), 3)
        rng = np.random.default_rng(int(self.cfg.sim.seed) + int(scene_id))
        for index in range(count):
            handle = sim.getObject(f"/balloon{index + 1}")
            self.balloons[index] = handle
            base = np.asarray(sim.getObjectPosition(handle, sim.handle_world), dtype=float)
            if int(scene_id):
                base = base + rng.uniform(-0.10, 0.10, size=3) * np.array([0.25, 1.0, 1.0])
                sim.setObjectPosition(handle, base.tolist(), sim.handle_world)
            self.original[index] = base.copy()
        for name in views:
            view = self.cfg.view(name)
            sensor = sim.createVisionSensor(
                2, [view.width, view.height, 0, 0],
                [0.05, 5.0, math.radians(view.fov_deg), 0.02, 0, 0, 0, 0, 0, 0, 0],
            )
            self.sensors[name] = sensor
            pose = self.camera_pose(name, self.gimbal.q)
            sim.setObjectMatrix(sensor, _pose_to_sensor_matrix(pose), sim.handle_world)
        if sim.getSimulationState() == sim.simulation_stopped:
            sim.setStepping(True)
            self.stepping = True
            sim.startSimulation()
            self.started = True
            sim.step()
        else:
            # The user's simulator is already running. Take control of its
            # clock so our frames and its frames do not race.
            sim.setStepping(True)
            self.stepping = True
            self.started = False

    def camera_pose(self, view: str, q: Sequence[float]) -> np.ndarray:
        rig_view = self.cfg.view(view)
        if rig_view.kind == "fixed":
            return kin.look_at_pose(rig_view.position, rig_view.look_at)
        pose = kin.tool_pose(q, self.geo)
        position = pose[:3, 3] + pose[:3, :3] @ np.asarray(rig_view.offset)
        forward = pose[:3, :3] @ np.array([1.0, 0.0, 0.0])
        up = pose[:3, :3] @ np.array([0.0, 0.0, 1.0])
        return kin.look_at_pose(position, position + forward, up=up)

    def set_joints(self, q: Sequence[float]) -> None:
        self.gimbal.q = np.asarray(q, dtype=float)
        self.sim.setJointPosition(self.joints["pan"], float(q[0]))
        self.sim.setJointPosition(self.joints["tilt"], float(q[1]))

    def step(self, dt: float) -> None:
        self.t += float(dt)
        speed = math.radians(float(self.cfg.coppelia.motion_speed))
        amplitude = self.cfg.coppelia.motion_m
        for index, handle in self.balloons.items():
            if index in self.popped:
                continue
            base = self.original[index]
            phase = 0.7 * index + 0.3 * self.scene_id
            offset = np.array([
                amplitude * math.sin(speed * self.t + phase),
                amplitude * math.cos(0.7 * speed * self.t + phase),
                0.4 * amplitude * math.sin(0.5 * speed * self.t + phase),
            ])
            self.sim.setObjectPosition(handle, (base + offset).tolist(), self.sim.handle_world)
        self.sim.step()

    def read(self, view: str = "external") -> np.ndarray:
        sensor = self.sensors[view]
        if self.cfg.view(view).kind == "tcp":
            pose = self.camera_pose(view, self.gimbal.q)
            self.sim.setObjectMatrix(sensor, _pose_to_sensor_matrix(pose), self.sim.handle_world)
        config_view = self.cfg.view(view)
        data, resolution = self.sim.getVisionSensorImg(sensor)
        width, height = int(resolution[0]), int(resolution[1])
        frame = _image_from_bytes(data, width, height)
        if self.shot is not None:
            intrinsics = kin.camera_intrinsics(width, height, config_view.fov_deg)
            u, v, depth = kin.project(self.shot, self.camera_pose(view, self.gimbal.q), intrinsics)
            if depth > 0.0 and kin.in_image(u, v, width, height):
                cv2.circle(frame, (int(round(u)), int(round(v))), 4, (255, 255, 255), -1)
        return frame

    def depth(self, view: str = "external") -> np.ndarray | None:
        if not self.cfg.view(view).depth_enabled:
            return None
        data, resolution = self.sim.getVisionSensorDepth(self.sensors[view], 1)
        width, height = int(resolution[0]), int(resolution[1])
        return _depth_from_bytes(data, width, height)

    def balloon_centre(self, index: int) -> np.ndarray:
        return np.asarray(
            self.sim.getObjectPosition(self.balloons[int(index)], self.sim.handle_world),
            dtype=float,
        )

    def boxes(self, view: str = "external") -> list[dict]:
        config_view = self.cfg.view(view)
        pose = self.camera_pose(view, self.gimbal.q)
        intrinsics = kin.camera_intrinsics(config_view.width, config_view.height,
                                           config_view.fov_deg)
        out = []
        for index in self.balloons:
            if index in self.popped:
                continue
            centre = self.balloon_centre(index)
            u, v, depth = kin.project(centre, pose, intrinsics)
            if depth <= 0.05 or not kin.in_image(u, v, config_view.width, config_view.height):
                continue
            radius_px = float(intrinsics[0, 0]) * self.cfg.sim.balloon_radius / depth
            out.append({
                "id": int(index), "u": float(u), "v": float(v),
                "w": 2.0 * radius_px, "h": 2.0 * radius_px,
                "radius_px": radius_px, "center": centre.copy(),
            })
        return out

    def shot_hit(self, origin, direction):
        origin = np.asarray(origin, dtype=float)
        direction = np.asarray(direction, dtype=float)
        best = None
        for index in self.balloons:
            if index in self.popped:
                continue
            distance = _ray_sphere(origin, direction, self.balloon_centre(index),
                                   self.cfg.sim.balloon_radius)
            if distance is not None and (best is None or distance < best[0]):
                best = (distance, index)
        return None if best is None else best[1]

    def set_shot(self, origin, direction) -> None:
        origin = np.asarray(origin, dtype=float)
        direction = np.asarray(direction, dtype=float)
        hit = self.shot_hit(origin, direction)
        if hit is not None:
            distance = _ray_sphere(origin, direction, self.balloon_centre(hit),
                                   self.cfg.sim.balloon_radius)
            if distance is None:
                distance = float(np.linalg.norm(self.balloon_centre(hit) - origin))
            self.shot = origin + direction * distance
        else:
            plane = kin.intersect_plane(origin, direction, self.cfg.fusion.plane_x)
            self.shot = plane[1] if plane is not None else None

    def clear_shot(self) -> None:
        self.shot = None

    def pop(self, index: int) -> None:
        index = int(index)
        self.popped.add(index)
        hidden = self.original[index].copy()
        hidden[2] = -10.0
        self.sim.setObjectPosition(self.balloons[index], hidden.tolist(), self.sim.handle_world)

    def close(self) -> None:
        # Restore and remove scene objects first, while the API is still live.
        for index, handle in self.balloons.items():
            try:
                self.sim.setObjectPosition(handle, self.original[index].tolist(),
                                           self.sim.handle_world)
            except Exception:
                pass
        self.popped.clear()
        for handle in self.joints.values():
            try:
                self.sim.setJointPosition(handle, 0.0)
            except Exception:
                pass
        for sensor in list(self.sensors.values()):
            try:
                self.sim.removeObjects([sensor])
            except Exception:
                pass
        self.sensors.clear()
        if self.started and self.sim.getSimulationState() != self.sim.simulation_stopped:
            try:
                self.sim.stopSimulation(False)
            except Exception:
                pass
            self.started = False
        if self.stepping:
            try:
                self.sim.setStepping(False)
            except Exception:
                pass
            self.stepping = False
        try:
            self.client.socket.close(linger=0)
            self.client.context.term()
        except Exception:
            pass
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                pass
