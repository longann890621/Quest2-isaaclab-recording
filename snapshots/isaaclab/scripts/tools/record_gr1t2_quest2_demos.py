# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Record GR1T2 pick-place demonstrations from Quest 2 controller teleoperation.

This script records HDF5 episodes through Isaac Lab's ActionStateRecorderManagerCfg.
Quest 2 controller poses can be read from UDP packets sent by
``quest_bridge_pkg/dual_main.py`` or directly from Isaac Sim XR input devices
when VR mode owns the OpenXR session.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import socket
import time
from dataclasses import dataclass

import h5py
from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(
    description="Record GR1T2 Quest 2 teleoperation demonstrations.",
    allow_abbrev=False,
)
parser.add_argument("--task", type=str, default="Isaac-PickPlace-GR1T2-Abs-v0", help="Name of the task.")
parser.add_argument(
    "--dataset_file",
    type=str,
    default="./datasets/gr1t2_quest2_pickplace.hdf5",
    help="Output HDF5 dataset path.",
)
parser.add_argument("--num_demos", type=int, default=5, help="Number of successful demos to record.")
parser.add_argument(
    "--num_success_steps",
    type=int,
    default=10,
    help="Consecutive successful steps required before exporting a demo.",
)
parser.add_argument("--step_hz", type=int, default=30, help="Environment stepping rate in Hz.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments. Quest2 recording currently expects 1.")
parser.add_argument("--overwrite", action="store_true", help="Overwrite --dataset_file if it already exists.")
parser.add_argument(
    "--enable_pinocchio",
    action="store_true",
    default=False,
    help="Enable Pinocchio before launching Isaac Sim.",
)
parser.add_argument("--udp-host", default="127.0.0.1", help="UDP host/interface to bind for Quest 2 packets.")
parser.add_argument("--udp-port", type=int, default=50051, help="UDP port to bind for Quest 2 packets.")
parser.add_argument("--position-scale", type=float, default=1.0, help="Scale from controller displacement to wrist displacement.")
parser.add_argument("--trigger-threshold", type=float, default=0.35, help="Trigger value needed to move a wrist.")
parser.add_argument("--grip-close-scale", type=float, default=1.0, help="Scale applied to grip values for hand closing.")
parser.add_argument("--stale-timeout", type=float, default=0.5, help="Seconds before a controller sample is stale.")
parser.add_argument("--input-poll-timeout", type=float, default=0.0, help="Input polling timeout per loop in seconds.")
parser.add_argument(
    "--input-source",
    choices=("udp", "isaac-xr"),
    default="udp",
    help="Controller input source. Use 'isaac-xr' when Isaac Sim VR mode owns OpenXR.",
)
parser.add_argument(
    "--xr-pose-name",
    type=str,
    default="grip",
    help="Isaac XR controller pose to read, usually 'grip' or 'aim'.",
)
parser.add_argument(
    "--xr-pose-space",
    choices=("virtual-world", "pose", "raw"),
    default="virtual-world",
    help="Coordinate space used for Isaac XR poses.",
)
parser.add_argument(
    "--xr-print-devices",
    action="store_true",
    help="Print Isaac XR input devices and gestures when they become available.",
)
parser.add_argument(
    "--xr-initial-view",
    choices=("default", "robot-pov-cam"),
    default="default",
    help="Initial XR view. 'robot-pov-cam' starts VR from the RobotPOVCam view.",
)
parser.add_argument(
    "--xr-initial-view-camera-prim",
    type=str,
    default="",
    help="Optional USD camera prim path for --xr-initial-view robot-pov-cam.",
)
parser.add_argument("--max_steps", type=int, default=0, help="Maximum recorded steps per attempt. Set 0 to disable.")
parser.add_argument(
    "--controller-to-robot-quat-xyzw",
    default="0.7071,0.0,0.0,0.7071",
    help="Quaternion mapping OpenXR controller deltas into the robot action frame, in x,y,z,w order.",
)
parser.add_argument("--workspace-x", nargs=2, type=float, default=(-0.55, 0.55), metavar=("MIN", "MAX"))
parser.add_argument("--workspace-y", nargs=2, type=float, default=(-0.05, 0.75), metavar=("MIN", "MAX"))
parser.add_argument("--workspace-z", nargs=2, type=float, default=(0.75, 1.45), metavar=("MIN", "MAX"))

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.input_source == "isaac-xr" or args_cli.xr_initial_view != "default":
    args_cli.xr = True

app_launcher_args = vars(args_cli).copy()

if args_cli.enable_pinocchio:
    import pinocchio  # noqa: F401

app_launcher = AppLauncher(app_launcher_args)
simulation_app = app_launcher.app


import gymnasium as gym
import carb
import numpy as np
import omni.log
import omni.usd
import torch
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation as R

from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

if args_cli.enable_pinocchio:
    import isaaclab_tasks.manager_based.manipulation.pick_place  # noqa: F401


EXPECTED_ACTION_DIM = 36
SCRIPT_NAME = "record_gr1t2_quest2_demos"


@dataclass
class PoseSample:
    position: np.ndarray
    quat_xyzw: np.ndarray
    received_time: float


@dataclass
class JoySample:
    axes: list[float]
    buttons: list[int]
    received_time: float


@dataclass
class SideAnchor:
    controller_pos: np.ndarray
    controller_rot: R
    robot_pos: np.ndarray
    robot_rot: R


@dataclass
class DemoRecord:
    key: str
    num_samples: int


class RateLimiter:
    """Small helper for keeping the teleop loop near a target rate."""

    def __init__(self, hz: int):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.033, self.sleep_duration)

    def sleep(self, env: gym.Env):
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()

        self.last_time += self.sleep_duration
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


def normalize_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=float).reshape(4)
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(norm) or norm <= 1.0e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    return quat / norm


def normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=float).reshape(4)
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(norm) or norm <= 1.0e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return quat / norm


def xyzw_to_wxyz(quat: np.ndarray) -> np.ndarray:
    quat = normalize_quat_xyzw(quat)
    return np.array([quat[3], quat[0], quat[1], quat[2]], dtype=float)


def wxyz_to_xyzw(quat: np.ndarray) -> np.ndarray:
    quat = normalize_quat_wxyz(quat)
    return np.array([quat[1], quat[2], quat[3], quat[0]], dtype=float)


def parse_quat_xyzw(value: str) -> np.ndarray:
    parts = [float(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--controller-to-robot-quat-xyzw must contain four comma-separated numbers.")
    return normalize_quat_xyzw(np.array(parts, dtype=float))


def monotonic_time() -> float:
    return time.monotonic()


class Quest2UdpInput:
    """Stores Quest 2 controller samples received from the publisher UDP copy."""

    def __init__(self, host: str, port: int):
        self.left_pose: PoseSample | None = None
        self.right_pose: PoseSample | None = None
        self.joy: JoySample | None = None
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setblocking(False)
        self.socket.bind((host, int(port)))
        print(f"Listening for Quest 2 UDP controller packets on {host}:{port}")

    def poll(self, timeout_sec: float = 0.0):
        deadline = monotonic_time() + max(0.0, timeout_sec)
        while True:
            try:
                data, _ = self.socket.recvfrom(65535)
            except BlockingIOError:
                if timeout_sec <= 0.0:
                    break
                remaining = deadline - monotonic_time()
                if remaining <= 0.0:
                    break
                readable, _, _ = select.select([self.socket], [], [], remaining)
                if not readable:
                    break
                continue

            try:
                packet = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            self._update_from_packet(packet)

    def _update_from_packet(self, packet: dict):
        received_time = monotonic_time()
        poses = packet.get("poses", {})
        self.left_pose = self._parse_pose(poses.get("left"), received_time) or self.left_pose
        self.right_pose = self._parse_pose(poses.get("right"), received_time) or self.right_pose

        axes = packet.get("axes", [])
        buttons = packet.get("buttons", [])
        self.joy = JoySample(
            axes=[float(value) for value in axes],
            buttons=[int(value) for value in buttons],
            received_time=received_time,
        )

    @staticmethod
    def _parse_pose(pose: dict | None, received_time: float) -> PoseSample | None:
        if pose is None:
            return None
        try:
            position = np.array(pose["position"], dtype=float).reshape(3)
            quat = normalize_quat_xyzw(np.array(pose["orientation_xyzw"], dtype=float).reshape(4))
        except (KeyError, TypeError, ValueError):
            return None
        return PoseSample(position=position, quat_xyzw=quat, received_time=received_time)

    def get_pose(self, side: str, stale_timeout: float) -> PoseSample | None:
        pose = self.left_pose if side == "left" else self.right_pose
        if pose is None:
            return None
        if monotonic_time() - pose.received_time > stale_timeout:
            return None
        return pose

    def get_axes(self, count: int = 8) -> list[float]:
        axes = [] if self.joy is None else list(self.joy.axes)
        if len(axes) < count:
            axes.extend([0.0] * (count - len(axes)))
        return axes[:count]

    def get_buttons(self, count: int = 4) -> list[int]:
        buttons = [] if self.joy is None else list(self.joy.buttons)
        if len(buttons) < count:
            buttons.extend([0] * (count - len(buttons)))
        return buttons[:count]

    def shutdown(self):
        self.socket.close()


class IsaacXrInput:
    """Reads Quest controller samples from Isaac Sim XR input devices."""

    HAND_PATHS = {
        "left": "/user/hand/left",
        "right": "/user/hand/right",
    }
    XR_STATUS_DESCRIPTIONS = {
        1: "WAITING / waiting for VR mode or controllers",
        2: "LEFT_CONTROLLER_DETECTED / left controller detected",
        3: "RIGHT_CONTROLLER_DETECTED / right controller detected",
        4: "BOTH_CONTROLLER_POSES_VALID / both controller poses valid",
        5: "READY_FOR_TELEOPERATION / ready; press B to anchor",
    }

    def __init__(self, pose_name: str, pose_space: str, print_devices: bool = False):
        self.left_pose: PoseSample | None = None
        self.right_pose: PoseSample | None = None
        self.joy: JoySample | None = None
        self.pose_name = pose_name.strip() or "grip"
        self.pose_space = pose_space
        self.print_devices = bool(print_devices)
        self._last_wait_print_time = 0.0
        self._last_device_signature: tuple[str, ...] | None = None
        self._last_xr_status: int | None = None
        self._reported_xr_statuses: set[int] = set()

        self._enable_xr_extensions()
        from omni.kit.xr.core import XRCore  # pylint: disable=import-outside-toplevel

        self.xr_core = XRCore.get_singleton()
        print(
            "Reading Quest controller input from Isaac Sim XR "
            f"({self.pose_space}/{self.pose_name})."
        )
        self._set_xr_status(1)

    @staticmethod
    def _enable_xr_extensions() -> None:
        try:
            import omni.kit.app  # pylint: disable=import-outside-toplevel

            manager = omni.kit.app.get_app().get_extension_manager()
            for extension_name in ("omni.kit.xr.core", "omni.kit.xr.profile.vr"):
                if hasattr(manager, "set_extension_enabled_immediate"):
                    manager.set_extension_enabled_immediate(extension_name, True)
                else:
                    manager.set_extension_enabled(extension_name, True)
        except Exception as exc:  # noqa: BLE001
            omni.log.warn(f"Could not pre-enable Isaac XR extensions: {exc}")

    def poll(self, timeout_sec: float = 0.0):
        del timeout_sec
        received_time = monotonic_time()

        left_device = self._get_device("left")
        right_device = self._get_device("right")

        if left_device is not None:
            self._set_xr_status(2)
        if right_device is not None:
            self._set_xr_status(3)

        if left_device is None or right_device is None:
            self._maybe_print_waiting(left_device, right_device, received_time)
            if self.print_devices:
                self._print_devices_if_changed()
            return

        left_pose = self._read_pose(left_device, received_time)
        right_pose = self._read_pose(right_device, received_time)
        if left_pose is not None:
            self.left_pose = left_pose
        if right_pose is not None:
            self.right_pose = right_pose
        poses_are_valid = left_pose is not None and right_pose is not None
        if poses_are_valid:
            self._set_xr_status(4)

        self.joy = JoySample(
            axes=[
                self._read_value(left_device, (("trigger", "value"),)),
                self._read_value(right_device, (("trigger", "value"),)),
                self._read_value(left_device, (("squeeze", "value"), ("grip", "value"))),
                self._read_value(right_device, (("squeeze", "value"), ("grip", "value"))),
                self._read_value(left_device, (("thumbstick", "x"), ("trackpad", "x"))),
                self._read_value(left_device, (("thumbstick", "y"), ("trackpad", "y"))),
                self._read_value(right_device, (("thumbstick", "x"), ("trackpad", "x"))),
                self._read_value(right_device, (("thumbstick", "y"), ("trackpad", "y"))),
            ],
            buttons=[
                self._read_button(left_device, (("x", "click"),)),
                self._read_button(left_device, (("y", "click"),)),
                self._read_button(right_device, (("a", "click"),)),
                self._read_button(right_device, (("b", "click"),)),
            ],
            received_time=received_time,
        )
        if poses_are_valid:
            self._set_xr_status(5)
        if self.print_devices:
            self._print_devices_if_changed()

    def _get_device(self, side: str):
        try:
            return self.xr_core.get_input_device(self.HAND_PATHS[side])
        except Exception as exc:  # noqa: BLE001
            omni.log.warn(f"Failed to query Isaac XR {side} controller: {exc}")
            return None

    def _read_pose(self, device, received_time: float) -> PoseSample | None:
        matrix = self._read_pose_matrix(device)
        if matrix is None:
            return None
        try:
            position_gf = matrix.ExtractTranslation()
            position = np.array(
                [float(position_gf[0]), float(position_gf[1]), float(position_gf[2])],
                dtype=float,
            )
            quat_xyzw = self._matrix_quat_xyzw(matrix)
        except Exception as exc:  # noqa: BLE001
            omni.log.warn(f"Failed to convert Isaac XR pose: {exc}")
            return None
        return PoseSample(position=position, quat_xyzw=quat_xyzw, received_time=received_time)

    def _read_pose_matrix(self, device):
        pose_names = self._pose_name_candidates(device)
        for pose_name in pose_names:
            matrix = self._read_pose_matrix_with_desc(device, pose_name)
            if matrix is not None:
                return matrix
            matrix = self._read_pose_matrix_direct(device, pose_name)
            if matrix is not None:
                return matrix
        return None

    def _pose_name_candidates(self, device) -> list[str]:
        candidates = [self.pose_name, "grip", "aim", ""]
        try:
            pose_names = [str(name) for name in device.get_pose_names()]
        except Exception:  # noqa: BLE001
            pose_names = []
        for pose_name in pose_names:
            candidates.append(pose_name)

        unique_candidates: list[str] = []
        for pose_name in candidates:
            if pose_name in unique_candidates:
                continue
            if pose_name and hasattr(device, "has_pose"):
                try:
                    if not device.has_pose(pose_name):
                        continue
                except Exception:  # noqa: BLE001
                    pass
            unique_candidates.append(pose_name)
        return unique_candidates

    def _read_pose_matrix_with_desc(self, device, pose_name: str):
        method_name = {
            "virtual-world": "get_virtual_world_pose_desc",
            "pose": "get_pose_desc",
            "raw": "get_raw_pose_desc",
        }[self.pose_space]
        method = getattr(device, method_name, None)
        if method is None:
            return None
        try:
            desc = method(pose_name) if pose_name else method()
        except Exception:  # noqa: BLE001
            return None
        if desc is None or not self._pose_desc_valid(desc):
            return None
        return getattr(desc, "pose_matrix", None)

    def _read_pose_matrix_direct(self, device, pose_name: str):
        method_name = {
            "virtual-world": "get_virtual_world_pose",
            "pose": "get_pose",
            "raw": "get_raw_pose",
        }[self.pose_space]
        method = getattr(device, method_name, None)
        if method is None:
            return None
        try:
            return method(pose_name) if pose_name else method()
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _pose_desc_valid(desc) -> bool:
        flags = getattr(desc, "validity_flags", None)
        if flags is None:
            return True
        try:
            flags_int = int(flags)
        except TypeError:
            return True
        if flags_int == 0:
            return False
        try:
            from omni.kit.xr.core import XRPoseValidityFlags  # pylint: disable=import-outside-toplevel

            required = int(XRPoseValidityFlags.POSITION_VALID) | int(
                XRPoseValidityFlags.ORIENTATION_VALID
            )
            return (flags_int & required) == required
        except Exception:  # noqa: BLE001
            return True

    @staticmethod
    def _matrix_quat_xyzw(matrix) -> np.ndarray:
        try:
            quat = matrix.ExtractRotationQuat()
        except Exception:  # noqa: BLE001
            quat = matrix.ExtractRotation().GetQuat()

        real = quat.GetReal() if hasattr(quat, "GetReal") else quat.real
        imaginary = quat.GetImaginary() if hasattr(quat, "GetImaginary") else quat.imaginary
        return normalize_quat_xyzw(
            np.array([imaginary[0], imaginary[1], imaginary[2], real], dtype=float)
        )

    @staticmethod
    def _read_value(device, candidates: tuple[tuple[str, str], ...]) -> float:
        for input_name, gesture_name in candidates:
            try:
                if hasattr(device, "has_input") and not device.has_input(input_name):
                    continue
                if hasattr(device, "has_input_gesture") and not device.has_input_gesture(
                    input_name, gesture_name
                ):
                    continue
                return float(device.get_input_gesture_value(input_name, gesture_name))
            except Exception:  # noqa: BLE001
                continue
        return 0.0

    @classmethod
    def _read_button(cls, device, candidates: tuple[tuple[str, str], ...]) -> int:
        return int(cls._read_value(device, candidates) > 0.5)

    def _set_xr_status(self, status: int) -> None:
        if status == 1:
            if self._last_xr_status != 1:
                self._print_xr_status(status)
            self._last_xr_status = status
            self._reported_xr_statuses = {1}
            return

        if status in self._reported_xr_statuses:
            return
        self._reported_xr_statuses.add(status)
        self._last_xr_status = status
        self._print_xr_status(status)

    def _print_xr_status(self, status: int) -> None:
        description = self.XR_STATUS_DESCRIPTIONS.get(status, "UNKNOWN")
        print(f"XR status changed: {status} ({description})", flush=True)

    def _maybe_print_waiting(self, left_device, right_device, now: float) -> None:
        if now - self._last_wait_print_time < 2.0:
            return
        self._last_wait_print_time = now
        left_status = "ready" if left_device is not None else "missing"
        right_status = "ready" if right_device is not None else "missing"
        print(
            "Waiting for Isaac XR controllers "
            f"(left: {left_status}, right: {right_status}). Start VR mode in Isaac Sim."
        )

    def _print_devices_if_changed(self) -> None:
        devices = self._get_all_devices()
        signature = tuple(sorted(self._device_name(device) for device in devices))
        if signature == self._last_device_signature:
            return
        self._last_device_signature = signature
        if not devices:
            print("Isaac XR input devices: none reported yet.")
            return

        print("Isaac XR input devices:")
        for device in devices:
            name = self._device_name(device)
            pose_names = self._safe_list(device, "get_pose_names")
            input_names = self._safe_list(device, "get_input_names")
            print(f"  {name}")
            if pose_names:
                print(f"    poses: {', '.join(pose_names)}")
            if input_names:
                print(f"    inputs: {', '.join(input_names)}")
                for input_name in input_names:
                    gestures = self._safe_gestures(device, input_name)
                    if gestures:
                        print(f"      {input_name}: {', '.join(gestures)}")

    def _get_all_devices(self) -> list:
        try:
            return list(self.xr_core.get_all_input_devices())
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _device_name(device) -> str:
        try:
            return str(device.get_name())
        except Exception:  # noqa: BLE001
            return str(device)

    @staticmethod
    def _safe_list(device, method_name: str) -> list[str]:
        try:
            return [str(value) for value in getattr(device, method_name)()]
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _safe_gestures(device, input_name: str) -> list[str]:
        try:
            return [str(value) for value in device.get_input_gesture_names(input_name)]
        except Exception:  # noqa: BLE001
            return []

    def get_pose(self, side: str, stale_timeout: float) -> PoseSample | None:
        pose = self.left_pose if side == "left" else self.right_pose
        if pose is None:
            return None
        if monotonic_time() - pose.received_time > stale_timeout:
            return None
        return pose

    def get_axes(self, count: int = 8) -> list[float]:
        axes = [] if self.joy is None else list(self.joy.axes)
        if len(axes) < count:
            axes.extend([0.0] * (count - len(axes)))
        return axes[:count]

    def get_buttons(self, count: int = 4) -> list[int]:
        buttons = [] if self.joy is None else list(self.joy.buttons)
        if len(buttons) < count:
            buttons.extend([0] * (count - len(buttons)))
        return buttons[:count]

    def shutdown(self):
        pass


class Quest2Gr1T2Driver:
    """Converts Quest 2 controller deltas into GR1T2 absolute Pink IK actions."""

    LEFT_POS = slice(0, 3)
    LEFT_QUAT = slice(3, 7)
    RIGHT_POS = slice(7, 10)
    RIGHT_QUAT = slice(10, 14)
    HAND = slice(14, 36)

    def __init__(
        self,
        env,
        position_scale: float,
        trigger_threshold: float,
        grip_close_scale: float,
        stale_timeout: float,
        controller_to_robot_quat_xyzw: np.ndarray,
        workspace_x: list[float] | tuple[float, float],
        workspace_y: list[float] | tuple[float, float],
        workspace_z: list[float] | tuple[float, float],
    ):
        if int(env.action_space.shape[-1]) != EXPECTED_ACTION_DIM:
            raise RuntimeError(
                f"Task action dimension is {env.action_space.shape[-1]}; expected {EXPECTED_ACTION_DIM}."
            )

        self.env = env
        self.num_envs = env.num_envs
        self.device = env.device
        self.position_scale = float(position_scale)
        self.trigger_threshold = float(trigger_threshold)
        self.grip_close_scale = float(grip_close_scale)
        self.stale_timeout = float(stale_timeout)
        self.controller_to_robot_rot = R.from_quat(controller_to_robot_quat_xyzw)
        self.position_min = np.array([workspace_x[0], workspace_y[0], workspace_z[0]], dtype=float)
        self.position_max = np.array([workspace_x[1], workspace_y[1], workspace_z[1]], dtype=float)

        idle_action = torch.as_tensor(getattr(env.cfg, "idle_action"), dtype=torch.float32).flatten()
        if idle_action.numel() != EXPECTED_ACTION_DIM:
            raise RuntimeError(
                f"Task idle_action contains {idle_action.numel()} values; expected {EXPECTED_ACTION_DIM}."
            )
        self.idle_action = idle_action.cpu().numpy().astype(float)
        self.command = self.idle_action.copy()
        self.left_anchor: SideAnchor | None = None
        self.right_anchor: SideAnchor | None = None

        self.left_closed_hand = self._build_closed_hand(side="left")
        self.right_closed_hand = self._build_closed_hand(side="right")

    @property
    def anchored(self) -> bool:
        return self.left_anchor is not None and self.right_anchor is not None

    def reset_command(self):
        self.command = self.idle_action.copy()
        self.left_anchor = None
        self.right_anchor = None

    def anchor_from_input(self, controller_input) -> bool:
        anchored_sides = []
        for side, pos_slice, quat_slice in (
            ("left", self.LEFT_POS, self.LEFT_QUAT),
            ("right", self.RIGHT_POS, self.RIGHT_QUAT),
        ):
            pose = controller_input.get_pose(side, self.stale_timeout)
            if pose is None:
                continue

            robot_pos = self.command[pos_slice].copy()
            robot_rot = R.from_quat(wxyz_to_xyzw(self.command[quat_slice]))
            anchor = SideAnchor(
                controller_pos=pose.position.copy(),
                controller_rot=R.from_quat(pose.quat_xyzw),
                robot_pos=robot_pos,
                robot_rot=robot_rot,
            )
            if side == "left":
                self.left_anchor = anchor
            else:
                self.right_anchor = anchor
            anchored_sides.append(side)

        if anchored_sides:
            print(f"Quest2 anchor updated for: {', '.join(anchored_sides)}")
        else:
            print("Quest2 anchor not updated: no fresh controller pose was available.")
        return self.anchored

    def advance(self, controller_input) -> torch.Tensor:
        axes = controller_input.get_axes()
        left_trigger, right_trigger = axes[0], axes[1]
        left_grip, right_grip = axes[2], axes[3]

        if left_trigger > self.trigger_threshold:
            self._update_side("left", controller_input.get_pose("left", self.stale_timeout))
        if right_trigger > self.trigger_threshold:
            self._update_side("right", controller_input.get_pose("right", self.stale_timeout))

        self._apply_hand_grips(left_grip, right_grip)

        action = torch.as_tensor(self.command, dtype=torch.float32, device=self.device).unsqueeze(0)
        return action.repeat(self.num_envs, 1)

    def _update_side(self, side: str, pose: PoseSample | None):
        if pose is None:
            return

        if side == "left":
            anchor = self.left_anchor
            pos_slice = self.LEFT_POS
            quat_slice = self.LEFT_QUAT
        else:
            anchor = self.right_anchor
            pos_slice = self.RIGHT_POS
            quat_slice = self.RIGHT_QUAT

        if anchor is None:
            return

        controller_rot = R.from_quat(pose.quat_xyzw)
        delta_pos_controller = pose.position - anchor.controller_pos
        delta_pos_robot = self.controller_to_robot_rot.apply(delta_pos_controller) * self.position_scale
        target_pos = np.clip(anchor.robot_pos + delta_pos_robot, self.position_min, self.position_max)

        delta_rot_controller = controller_rot * anchor.controller_rot.inv()
        delta_rot_robot = self.controller_to_robot_rot * delta_rot_controller * self.controller_to_robot_rot.inv()
        target_rot = delta_rot_robot * anchor.robot_rot
        target_quat_wxyz = xyzw_to_wxyz(target_rot.as_quat())
        target_quat_wxyz = self._canonicalize_wxyz(target_quat_wxyz, self.command[quat_slice])

        self.command[pos_slice] = target_pos
        self.command[quat_slice] = target_quat_wxyz

    def _apply_hand_grips(self, left_grip: float, right_grip: float):
        left_alpha = np.clip(left_grip * self.grip_close_scale, 0.0, 1.0)
        right_alpha = np.clip(right_grip * self.grip_close_scale, 0.0, 1.0)
        idle_hand = self.idle_action[self.HAND]
        hand = idle_hand.copy()
        hand += left_alpha * (self.left_closed_hand - idle_hand)
        hand += right_alpha * (self.right_closed_hand - idle_hand)
        self.command[self.HAND] = hand

    def _build_closed_hand(self, side: str) -> np.ndarray:
        hand = self.idle_action[self.HAND].copy()
        if side == "left":
            hand[[0, 1, 2, 3]] = np.array([-1.50, -1.10, -1.50, -1.50], dtype=float)
            hand[4] = -1.52
            hand[[10, 11, 12, 13]] = -0.89
            hand[14] = 1.02
            hand[20] = 0.59
        else:
            hand[[5, 6, 7, 8]] = np.array([-1.40, -1.50, -1.50, -1.50], dtype=float)
            hand[9] = -1.70
            hand[[15, 16, 17, 18]] = -0.89
            hand[19] = 0.95
            hand[21] = 0.59
        return hand

    @staticmethod
    def _canonicalize_wxyz(quat: np.ndarray, previous_quat: np.ndarray) -> np.ndarray:
        quat = normalize_quat_wxyz(quat)
        previous_quat = normalize_quat_wxyz(previous_quat)
        if float(np.dot(quat, previous_quat)) < 0.0:
            quat = -quat
        return quat


def _create_controller_input():
    if args_cli.input_source == "udp":
        return Quest2UdpInput(args_cli.udp_host, args_cli.udp_port)
    if args_cli.input_source == "isaac-xr":
        return IsaacXrInput(
            pose_name=args_cli.xr_pose_name,
            pose_space=args_cli.xr_pose_space,
            print_devices=args_cli.xr_print_devices,
        )
    raise ValueError(f"Unsupported --input-source: {args_cli.input_source}")


def _configure_xr_initial_view() -> None:
    if args_cli.xr_initial_view == "default":
        return

    if args_cli.xr_initial_view == "robot-pov-cam":
        _configure_xr_initial_view_from_robot_pov_cam()
        return

    raise ValueError(f"Unsupported --xr-initial-view: {args_cli.xr_initial_view}")


def _configure_xr_initial_view_from_robot_pov_cam() -> None:
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        omni.log.warn("XR initial view was requested, but no USD stage is available yet.")
        return

    camera_prim_path = args_cli.xr_initial_view_camera_prim.strip()
    if not camera_prim_path:
        camera_prim_path = _find_first_prim_path_by_name(stage, "RobotPOVCam")

    if not camera_prim_path:
        omni.log.warn("Could not find a RobotPOVCam prim for XR initial view.")
        return

    camera_prim_path = _resolve_camera_prim_path(stage, camera_prim_path)
    if not camera_prim_path:
        omni.log.warn("XR initial view camera prim path is invalid or is not a camera.")
        return

    _set_xr_custom_anchor(camera_prim_path)
    print(f"XR initial view configured from camera: {camera_prim_path}")


def _find_first_prim_path_by_name(stage, prim_name: str) -> str:
    for prim in stage.Traverse():
        if prim.GetName() == prim_name:
            return str(prim.GetPath())
    return ""


def _resolve_camera_prim_path(stage, prim_path: str) -> str:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return ""
    if prim.IsA(UsdGeom.Camera):
        return str(prim.GetPath())

    for child in Usd.PrimRange(prim):
        if child.IsA(UsdGeom.Camera):
            return str(child.GetPath())
    return ""


def _set_xr_custom_anchor(custom_anchor_path: str) -> None:
    settings = carb.settings.get_settings()
    for persistent_path, scene_path in _xr_profile_setting_paths():
        settings.set(persistent_path + "anchorMode", "custom anchor")
        settings.set(persistent_path + "adjustForUserHeight", False)
        settings.set(scene_path + "customAnchor", custom_anchor_path)
    settings.set("/xr/anchor/reset", True)


def _xr_profile_setting_paths() -> list[tuple[str, str]]:
    setting_paths: list[tuple[str, str]] = []

    def add_paths(persistent_path: str, scene_path: str):
        if persistent_path and scene_path:
            pair = (persistent_path, scene_path)
            if pair not in setting_paths:
                setting_paths.append(pair)

    for profile_name in ("vr", "ar", "tabletar"):
        add_paths(f"/persistent/xr/profile/{profile_name}/", f"/xrstage/profile/{profile_name}/")
        add_paths(f"/xr/profile/{profile_name}/", f"/xrstage/profile/{profile_name}/")

    try:
        from omni.kit.xr.core import XRCore  # pylint: disable=import-outside-toplevel

        current_profile = XRCore.get_singleton().get_current_xr_profile()
        scene_path = current_profile.get_scene_persistent_path()
        add_paths(current_profile.get_persistent_path(), scene_path)
        add_paths(current_profile.get_non_persistent_path(), scene_path)
    except Exception:  # noqa: BLE001
        pass

    return setting_paths


def _validate_arguments() -> None:
    if args_cli.num_demos <= 0:
        raise ValueError("--num_demos must be >= 1.")
    if args_cli.num_success_steps <= 0:
        raise ValueError("--num_success_steps must be >= 1.")
    if args_cli.step_hz <= 0:
        raise ValueError("--step_hz must be >= 1.")
    if args_cli.num_envs != 1:
        raise ValueError("Quest2 recording currently supports --num_envs 1.")
    if args_cli.position_scale <= 0.0:
        raise ValueError("--position-scale must be > 0.")
    if args_cli.trigger_threshold < 0.0:
        raise ValueError("--trigger-threshold must be >= 0.")
    if args_cli.stale_timeout <= 0.0:
        raise ValueError("--stale-timeout must be > 0.")
    if args_cli.max_steps < 0:
        raise ValueError("--max_steps must be >= 0.")


def _configure_environment():
    output_path = os.path.abspath(args_cli.dataset_file)
    output_dir = os.path.dirname(output_path) or "."
    output_filename = os.path.splitext(os.path.basename(output_path))[0]
    os.makedirs(output_dir, exist_ok=True)
    if os.path.exists(output_path):
        if not args_cli.overwrite:
            raise FileExistsError(f"Output dataset already exists: {output_path}. Pass --overwrite to replace it.")
        os.remove(output_path)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.env_name = args_cli.task
    env_cfg.terminations.time_out = None

    success_term = getattr(env_cfg.terminations, "success", None)
    if success_term is None:
        raise AttributeError(f"Task {args_cli.task} does not define a success termination.")
    env_cfg.terminations.success = None

    if hasattr(env_cfg.observations, "policy"):
        env_cfg.observations.policy.concatenate_terms = False

    env_cfg.recorders = ActionStateRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = output_dir
    env_cfg.recorders.dataset_filename = output_filename
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    return env_cfg, success_term, output_path


def _check_success(env, success_term) -> torch.Tensor:
    params = success_term.params if success_term.params is not None else {}
    success = success_term.func(env, **params)
    if not isinstance(success, torch.Tensor):
        success = torch.as_tensor(success, device=env.device)
    success = success.to(device=env.device, dtype=torch.bool).reshape(-1)
    if success.numel() != env.num_envs:
        raise RuntimeError(f"Unexpected success shape {success.shape}; expected ({env.num_envs},).")
    return success


def _get_dataset_file_handler(env):
    recorder_manager = getattr(env, "recorder_manager", None)
    if recorder_manager is None:
        return None
    return getattr(recorder_manager, "_dataset_file_handler", None)


def _demo_index_from_key(demo_key: str) -> int | None:
    if not demo_key.startswith("demo_"):
        return None
    try:
        return int(demo_key.removeprefix("demo_"))
    except ValueError:
        return None


def _find_last_demo_key(data_group) -> str:
    demo_keys: list[tuple[int, str]] = []
    for key in data_group.keys():
        demo_index = _demo_index_from_key(str(key))
        if demo_index is not None:
            demo_keys.append((demo_index, str(key)))
    if not demo_keys:
        return ""
    return max(demo_keys)[1]


def _get_demo_num_samples(data_group, demo_key: str) -> int:
    try:
        return int(data_group[demo_key].attrs.get("num_samples", 0))
    except (KeyError, TypeError, ValueError):
        return 0


def _sync_dataset_demo_count(handler) -> None:
    data_group = getattr(handler, "_hdf5_data_group", None)
    if data_group is None:
        return
    demo_indices = []
    for key in data_group.keys():
        demo_index = _demo_index_from_key(str(key))
        if demo_index is not None:
            demo_indices.append(demo_index)
    handler._demo_count = max(demo_indices) + 1 if demo_indices else 0


def _decrement_recorder_success_count(env) -> None:
    recorder_manager = getattr(env, "recorder_manager", None)
    exported_counts = getattr(recorder_manager, "_exported_successful_episode_count", None)
    if not isinstance(exported_counts, dict):
        return
    exported_counts[0] = max(0, int(exported_counts.get(0, 0)) - 1)


def _export_successful_episode(env) -> DemoRecord | None:
    handler = _get_dataset_file_handler(env)
    before_count = int(getattr(handler, "_demo_count", 0)) if handler is not None else 0

    env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
    env.recorder_manager.set_success_to_episodes(
        [0],
        torch.ones((1, 1), dtype=torch.bool, device=env.device),
    )
    env.recorder_manager.export_episodes([0])

    if handler is None:
        return None
    data_group = getattr(handler, "_hdf5_data_group", None)
    if data_group is None:
        return None

    after_count = int(getattr(handler, "_demo_count", before_count))
    demo_key = f"demo_{after_count - 1}" if after_count > before_count else _find_last_demo_key(data_group)
    if not demo_key or demo_key not in data_group:
        return None
    return DemoRecord(key=demo_key, num_samples=_get_demo_num_samples(data_group, demo_key))


def _delete_last_exported_demo(env, demo_history: list[DemoRecord]) -> DemoRecord | None:
    handler = _get_dataset_file_handler(env)
    data_group = getattr(handler, "_hdf5_data_group", None) if handler is not None else None
    if data_group is None:
        print("Cannot delete demo: dataset file handler is not available.")
        return None

    demo_key = ""
    while demo_history:
        candidate = demo_history[-1].key
        if candidate in data_group:
            demo_key = candidate
            break
        demo_history.pop()
    if not demo_key:
        demo_key = _find_last_demo_key(data_group)
    if not demo_key:
        print("No exported demo is available to delete.")
        return None

    # Keep HDF5 demo numbering contiguous by always deleting the newest demo group.
    newest_demo_key = _find_last_demo_key(data_group)
    if newest_demo_key:
        demo_key = newest_demo_key

    num_samples = _get_demo_num_samples(data_group, demo_key)
    del data_group[demo_key]
    current_total = int(data_group.attrs.get("total", 0))
    data_group.attrs["total"] = max(0, current_total - num_samples)
    _sync_dataset_demo_count(handler)
    _decrement_recorder_success_count(env)
    if hasattr(handler, "flush"):
        handler.flush()

    while demo_history and demo_history[-1].key == demo_key:
        demo_history.pop()
    return DemoRecord(key=demo_key, num_samples=num_samples)


def _set_dataset_metadata_attrs(data_group, successful_demos: int) -> None:
    data_group.attrs["task"] = args_cli.task
    data_group.attrs["num_demos_requested"] = int(args_cli.num_demos)
    data_group.attrs["num_demos_recorded"] = int(successful_demos)
    data_group.attrs["num_success_steps"] = int(args_cli.num_success_steps)
    data_group.attrs["generation_method"] = "quest2_human_teleoperation"
    data_group.attrs["input_source"] = args_cli.input_source
    data_group.attrs["xr_initial_view"] = args_cli.xr_initial_view
    if args_cli.xr_initial_view_camera_prim:
        data_group.attrs["xr_initial_view_camera_prim"] = args_cli.xr_initial_view_camera_prim
    if args_cli.input_source == "isaac-xr":
        data_group.attrs["xr_pose_name"] = args_cli.xr_pose_name
        data_group.attrs["xr_pose_space"] = args_cli.xr_pose_space


def _write_dataset_metadata(output_path: str, successful_demos: int, env=None) -> None:
    if successful_demos <= 0:
        return

    handler = _get_dataset_file_handler(env) if env is not None else None
    data_group = getattr(handler, "_hdf5_data_group", None) if handler is not None else None
    if data_group is not None:
        _set_dataset_metadata_attrs(data_group, successful_demos)
        if hasattr(handler, "flush"):
            handler.flush()
        return

    if not os.path.isfile(output_path):
        return
    with h5py.File(output_path, "a") as dataset:
        data_group = dataset.get("data")
        if data_group is None:
            return
        _set_dataset_metadata_attrs(data_group, successful_demos)


def _reset_for_next_attempt(env, driver: Quest2Gr1T2Driver, reason: str, print_anchor_prompt: bool = True) -> None:
    print(reason)
    env.reset()
    driver.reset_command()
    if print_anchor_prompt:
        print("Press B to anchor and start the next recording attempt.")


def main() -> None:
    _validate_arguments()
    controller_to_robot_quat = parse_quat_xyzw(args_cli.controller_to_robot_quat_xyzw)
    rate_limiter = RateLimiter(args_cli.step_hz)
    env = None
    controller_input = None
    successful_demos = 0
    demo_history: list[DemoRecord] = []

    try:
        env_cfg, success_term, output_path = _configure_environment()
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        controller_input = _create_controller_input()
        driver = Quest2Gr1T2Driver(
            env=env,
            position_scale=args_cli.position_scale,
            trigger_threshold=args_cli.trigger_threshold,
            grip_close_scale=args_cli.grip_close_scale,
            stale_timeout=args_cli.stale_timeout,
            controller_to_robot_quat_xyzw=controller_to_robot_quat,
            workspace_x=args_cli.workspace_x,
            workspace_y=args_cli.workspace_y,
            workspace_z=args_cli.workspace_z,
        )
    except Exception as exc:
        omni.log.error(f"Failed to initialize Quest2 GR1T2 recorder: {exc}")
        if controller_input is not None:
            controller_input.shutdown()
        if env is not None:
            env.close()
        simulation_app.close()
        return

    env.sim.reset()
    env.reset()
    _configure_xr_initial_view()
    previous_buttons = [0, 0, 0, 0]
    recording_active = False
    success_step_count = 0
    recorded_step_count = 0
    finish_requested = False
    target_review_prompt_printed = False

    print("Quest2 GR1T2 demo recording started.")
    print(f"Dataset target: {output_path}")
    print(f"Input source: {args_cli.input_source}")
    print(f"Recording target: {args_cli.num_demos} successful demo(s)")
    print("Press B to anchor and start a demo.")
    print("Press Y while idle to delete the last exported demo (works in UDP and Isaac XR modes).")
    print("Hold left/right trigger to move the corresponding wrist. Use left/right grip to close that hand.")
    if args_cli.input_source == "isaac-xr" and args_cli.xr_initial_view != "default":
        discard_reset_hint = "Press A to discard/reset the current attempt."
        print(f"Press X to recenter the XR view. {discard_reset_hint}")
    else:
        discard_reset_hint = "Press A or X to discard/reset the current attempt."
        print(discard_reset_hint)

    try:
        with torch.inference_mode():
            while simulation_app.is_running() and not finish_requested:
                controller_input.poll(timeout_sec=args_cli.input_poll_timeout)
                buttons = controller_input.get_buttons()
                x_pressed = buttons[0] and not previous_buttons[0]
                y_pressed = buttons[1] and not previous_buttons[1]
                a_pressed = buttons[2] and not previous_buttons[2]
                b_pressed = buttons[3] and not previous_buttons[3]
                anchor_pressed = b_pressed
                recenter_view_pressed = (
                    args_cli.input_source == "isaac-xr" and args_cli.xr_initial_view != "default" and x_pressed
                )
                reset_pressed = a_pressed or (x_pressed and not recenter_view_pressed)
                target_reached = successful_demos >= args_cli.num_demos

                if recenter_view_pressed:
                    _configure_xr_initial_view()
                    print("XR view recenter requested from X button.")
                    previous_buttons = buttons
                    rate_limiter.sleep(env)
                    continue

                if reset_pressed:
                    _reset_for_next_attempt(env, driver, "Manual reset requested. Current attempt discarded.")
                    recording_active = False
                    success_step_count = 0
                    recorded_step_count = 0
                    previous_buttons = buttons
                    rate_limiter.sleep(env)
                    continue

                if y_pressed:
                    if recording_active:
                        print(
                            "Y deletes only exported demos while idle. "
                            f"{discard_reset_hint} before export."
                        )
                    else:
                        deleted_demo = _delete_last_exported_demo(env, demo_history)
                        if deleted_demo is not None:
                            successful_demos = max(0, successful_demos - 1)
                            target_review_prompt_printed = False
                            print(
                                f"Deleted exported {deleted_demo.key} "
                                f"({deleted_demo.num_samples} samples)."
                            )
                            print(
                                f"Recording target: {successful_demos}/{args_cli.num_demos}. "
                                "Press B to anchor and record a replacement."
                            )
                        previous_buttons = buttons
                        rate_limiter.sleep(env)
                        continue

                if target_reached and not recording_active:
                    if b_pressed:
                        finish_requested = True
                        print("Recording target accepted. Finishing.")
                        previous_buttons = buttons
                        break
                    if not target_review_prompt_printed:
                        print(
                            "Recording target reached. Press B to accept/finish, "
                            "or press Y to delete the last demo and retry."
                        )
                        target_review_prompt_printed = True
                    env.sim.render()
                    previous_buttons = buttons
                    if env.sim.is_stopped():
                        break
                    rate_limiter.sleep(env)
                    continue

                if anchor_pressed:
                    if driver.anchor_from_input(controller_input):
                        if not recording_active:
                            recording_active = True
                            success_step_count = 0
                            recorded_step_count = 0
                            print(
                                f"Recording demo {successful_demos + 1}/{args_cli.num_demos}.",
                                flush=True,
                            )
                    else:
                        print("Anchor requires fresh left and right controller poses.")

                if recording_active:
                    actions = driver.advance(controller_input)
                    _, _, terminated, truncated, _ = env.step(actions)
                    recorded_step_count += 1

                    terminated_or_truncated = bool(
                        torch.logical_or(terminated.to(dtype=torch.bool), truncated.to(dtype=torch.bool))[0].item()
                    )
                    if terminated_or_truncated:
                        recording_active = False
                        success_step_count = 0
                        recorded_step_count = 0
                        driver.reset_command()
                        print("Environment terminated/reset before success. Attempt discarded.")
                        print("Press B to anchor and start the next recording attempt.")
                    else:
                        success = bool(_check_success(env, success_term)[0].item())
                        success_step_count = success_step_count + 1 if success else 0

                        if success_step_count >= args_cli.num_success_steps:
                            exported_demo = _export_successful_episode(env)
                            if exported_demo is not None:
                                demo_history.append(exported_demo)
                            successful_demos += 1
                            target_review_prompt_printed = False
                            print(
                                f"Exported successful demo {successful_demos}/{args_cli.num_demos} "
                                f"({recorded_step_count} steps).",
                                flush=True,
                            )
                            recording_active = False
                            success_step_count = 0
                            recorded_step_count = 0
                            _reset_for_next_attempt(
                                env,
                                driver,
                                "Success recorded. Resetting environment.",
                                print_anchor_prompt=successful_demos < args_cli.num_demos,
                            )

                        elif args_cli.max_steps > 0 and recorded_step_count >= args_cli.max_steps:
                            _reset_for_next_attempt(
                                env,
                                driver,
                                f"Attempt reached --max_steps {args_cli.max_steps}. Current attempt discarded.",
                            )
                            recording_active = False
                            success_step_count = 0
                            recorded_step_count = 0
                else:
                    env.sim.render()

                previous_buttons = buttons
                if env.sim.is_stopped():
                    break
                rate_limiter.sleep(env)
    except KeyboardInterrupt:
        pass
    finally:
        _write_dataset_metadata(output_path, successful_demos, env=env)
        if controller_input is not None:
            controller_input.shutdown()
        if env is not None:
            env.close()
        print(
            f"Quest2 recording stopped with {successful_demos}/{args_cli.num_demos} successful demo(s)."
        )
        print(f"Dataset path: {output_path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
