# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Open a GR1T2 pick-place scene in Quest 2 / OpenXR first-person view.

This script is intentionally independent from the existing Quest 2 UDP teleop
and HDF5 recording scripts. It only launches the scene in XR and keeps the
environment stepping with an idle action so the headset display can be checked.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


DEFAULT_ROBOT_POV_POS = (0.0, 0.12, 1.67675)
DEFAULT_ROBOT_POV_ROT_WXYZ = (-0.19848, 0.9801, 0.0, 0.0)
DEFAULT_XR_NEAR_PLANE = 0.15


def _parse_csv_floats(value: str, expected_len: int, arg_name: str) -> tuple[float, ...]:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != expected_len:
        raise argparse.ArgumentTypeError(
            f"{arg_name} expects {expected_len} comma-separated numbers, got {len(parts)}."
        )
    try:
        return tuple(float(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{arg_name} must contain only numbers.") from exc


def parse_vec3(value: str) -> tuple[float, float, float]:
    return _parse_csv_floats(value, 3, "--xr-anchor-pos")


def parse_quat_wxyz(value: str) -> tuple[float, float, float, float]:
    return _parse_csv_floats(value, 4, "--xr-anchor-rot-wxyz")


parser = argparse.ArgumentParser(description="View the GR1T2 pick-place scene through Quest 2 / OpenXR.")
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-PickPlace-GR1T2-Abs-Visuomotor-v0",
    help="Name of the task to load.",
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument(
    "--enable_pinocchio",
    action="store_true",
    default=False,
    help="Enable Pinocchio before launching Isaac Sim.",
)
parser.add_argument(
    "--xr-anchor-pos",
    type=parse_vec3,
    default=DEFAULT_ROBOT_POV_POS,
    metavar="X,Y,Z",
    help="World-frame XR anchor position. Default is near the GR1T2 RobotPOVCam.",
)
parser.add_argument(
    "--xr-anchor-rot-wxyz",
    type=parse_quat_wxyz,
    default=DEFAULT_ROBOT_POV_ROT_WXYZ,
    metavar="W,X,Y,Z",
    help="World-frame XR anchor orientation as a WXYZ quaternion.",
)
parser.add_argument(
    "--xr-near-plane",
    type=float,
    default=DEFAULT_XR_NEAR_PLANE,
    help="Near clipping plane used by the XR view.",
)
parser.add_argument(
    "--keep-camera-configs",
    action="store_true",
    default=False,
    help="Keep task camera sensors in the environment. By default they are removed for XR stability.",
)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher_args = vars(args_cli)
app_launcher_args["xr"] = True

if args_cli.enable_pinocchio:
    import pinocchio  # noqa: F401

app_launcher = AppLauncher(app_launcher_args)
simulation_app = app_launcher.app


import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.devices.openxr import OpenXRDevice, OpenXRDeviceCfg, remove_camera_configs
from isaaclab_tasks.utils import parse_env_cfg

if args_cli.enable_pinocchio:
    import isaaclab_tasks.manager_based.manipulation.pick_place  # noqa: F401


def _configure_environment():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.env_name = args_cli.task

    if hasattr(env_cfg, "terminations") and hasattr(env_cfg.terminations, "time_out"):
        env_cfg.terminations.time_out = None

    if hasattr(env_cfg, "xr"):
        env_cfg.xr.anchor_pos = args_cli.xr_anchor_pos
        env_cfg.xr.anchor_rot = args_cli.xr_anchor_rot_wxyz
        env_cfg.xr.near_plane = args_cli.xr_near_plane

    if args_cli.keep_camera_configs:
        print("XR viewer: keeping task camera configs because --keep-camera-configs was provided.")
    else:
        env_cfg = remove_camera_configs(env_cfg)

    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "render"):
        env_cfg.sim.render.antialiasing_mode = "DLSS"

    return env_cfg


def _make_idle_action(env, env_cfg):
    if hasattr(env_cfg, "idle_action"):
        action = torch.as_tensor(env_cfg.idle_action, dtype=torch.float32, device=env.unwrapped.device)
        return action.reshape(1, -1).repeat(env.unwrapped.num_envs, 1)
    return torch.zeros(env.action_space.shape, device=env.unwrapped.device)


def main() -> None:
    env = None
    xr_device = None
    try:
        env_cfg = _configure_environment()
        env = gym.make(args_cli.task, cfg=env_cfg)
        env.reset()
        idle_action = _make_idle_action(env, env_cfg)
        xr_device = OpenXRDevice(
            OpenXRDeviceCfg(
                sim_device=args_cli.device,
                xr_cfg=env_cfg.xr if hasattr(env_cfg, "xr") else None,
            )
        )
        xr_device.reset()

        print("GR1T2 Quest 2 XR viewer started.")
        print("This script only displays the scene in the headset; it does not read UDP or record HDF5 demos.")
        print("OpenXRDevice is active to keep the XR session and headset pose updates alive.")
        print("Close the Isaac Sim window or stop this terminal to exit.")
        print(f"XR anchor position: {args_cli.xr_anchor_pos}")
        print(f"XR anchor rotation WXYZ: {args_cli.xr_anchor_rot_wxyz}")

        while simulation_app.is_running():
            with torch.inference_mode():
                xr_device.advance()
                _, _, terminated, truncated, _ = env.step(idle_action)
                needs_reset = torch.logical_or(terminated.to(torch.bool), truncated.to(torch.bool))
                if bool(torch.any(needs_reset).item()):
                    env.reset()

    finally:
        if env is not None:
            env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
