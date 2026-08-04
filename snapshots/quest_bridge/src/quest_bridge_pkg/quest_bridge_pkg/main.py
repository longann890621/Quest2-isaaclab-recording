import argparse
import os
import select
import sys
import termios
import time
import tty
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R
import rclpy

# Prefer the sibling source tree when this entrypoint is executed directly.
PACKAGE_SOURCE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PACKAGE_SOURCE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_SOURCE_ROOT)

from quest_bridge_pkg.ros_interface import (
    GRIPPER_CLOSE_VALUE,
    GRIPPER_OPEN_VALUE,
    RosInterface,
    compute_action_from_robot_obs,
    gripper_value_is_closed,
)


DEFAULT_PUBLISH_RATE_HZ = 10.0
DEFAULT_CONTROL_RATE_HZ = 10.0
DEFAULT_ARM_CONTROL_MODE = "tm_script"
DEFAULT_INPUT_MODE = "xr"
DEFAULT_KEYBOARD_STEP_MM = 200.0
DEFAULT_KEYBOARD_Z_STEP_MM = DEFAULT_KEYBOARD_STEP_MM
DEFAULT_KEYBOARD_CONTROL_SCALE = 0.1
DEFAULT_TELEOP_MAX_SPEED = 0.3
DEFAULT_TELEOP_SMOOTHING_TAU = 0.05

ARROW_KEY_MAP = {
    "A": "UP",
    "B": "DOWN",
    "C": "RIGHT",
    "D": "LEFT",
}


@dataclass(frozen=True)
class KeyboardMoveCommand:
    dx_mm: float
    dy_mm: float
    dz_mm: float
    label: str


def build_keyboard_keymap(step_mm: float, z_step_mm: float) -> dict[str, KeyboardMoveCommand]:
    return {
        "LEFT": KeyboardMoveCommand(-step_mm, 0.0, 0.0, "x -"),
        "RIGHT": KeyboardMoveCommand(step_mm, 0.0, 0.0, "x +"),
        "UP": KeyboardMoveCommand(0.0, step_mm, 0.0, "y +"),
        "DOWN": KeyboardMoveCommand(0.0, -step_mm, 0.0, "y -"),
        "q": KeyboardMoveCommand(0.0, 0.0, z_step_mm, "z +"),
        "e": KeyboardMoveCommand(0.0, 0.0, -z_step_mm, "z -"),
        "Q": KeyboardMoveCommand(0.0, 0.0, z_step_mm, "z +"),
        "E": KeyboardMoveCommand(0.0, 0.0, -z_step_mm, "z -"),
    }


def read_keyboard_key(stdin_fd: int) -> str:
    key = os.read(stdin_fd, 1).decode(errors="ignore")
    if key != "\x1b":
        return key

    sequence = key
    deadline = time.monotonic() + 0.15
    while time.monotonic() < deadline:
        timeout = max(0.0, deadline - time.monotonic())
        if not select.select([sys.stdin], [], [], timeout)[0]:
            break

        chunk = os.read(stdin_fd, 8).decode(errors="ignore")
        if not chunk:
            break

        sequence += chunk
        if sequence in ("\x1b[A", "\x1b[B", "\x1b[C", "\x1b[D"):
            return ARROW_KEY_MAP[sequence[-1]]

    return "ESC"


def print_keyboard_controls(step_mm: float, z_step_mm: float, control_scale: float):
    print("\nKeyboard control is ready.")
    print(f"HDF5 action XY step = {step_mm:.3f} mm")
    print(f"HDF5 action Z step = {z_step_mm:.3f} mm")
    print(f"Robot control scale = {control_scale:.3f}")
    print(f"Actual robot XY step = {step_mm * control_scale:.3f} mm")
    print(f"Actual robot Z step = {z_step_mm * control_scale:.3f} mm")
    print("HDF5 publish = OFF")
    print("K     : toggle gripper")
    print("P     : toggle HDF5 publish")
    print("LEFT  : x -")
    print("RIGHT : x +")
    print("UP    : y +")
    print("DOWN  : y -")
    print("Q     : z +")
    print("E     : z -")
    print("R     : reset arm pose")
    print("X or ESC : exit")


def build_keyboard_dataset_action(command: KeyboardMoveCommand, gripper_action: float) -> np.ndarray:
    return np.array(
        [
            command.dx_mm / 1000.0,
            command.dy_mm / 1000.0,
            command.dz_mm / 1000.0,
            0.0,
            0.0,
            0.0,
            gripper_action,
        ],
        dtype=float,
    )


def build_keyboard_idle_action(gripper_action: float) -> np.ndarray:
    return np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, gripper_action],
        dtype=float,
    )


def scale_keyboard_command(command: KeyboardMoveCommand, control_scale: float) -> KeyboardMoveCommand:
    return KeyboardMoveCommand(
        dx_mm=command.dx_mm * control_scale,
        dy_mm=command.dy_mm * control_scale,
        dz_mm=command.dz_mm * control_scale,
        label=command.label,
    )


def normalize_quaternion_xyzw(quaternion) -> np.ndarray:
    quat = np.asarray(quaternion, dtype=float).reshape(4,)
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(norm) or norm <= 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    return quat / norm


def canonicalize_quaternion_xyzw(quaternion, prev_quaternion=None) -> np.ndarray:
    quat = normalize_quaternion_xyzw(quaternion)
    if prev_quaternion is not None:
        prev = normalize_quaternion_xyzw(prev_quaternion)
        if float(np.dot(quat, prev)) < 0.0:
            quat = -quat
    elif float(quat[3]) < 0.0:
        quat = -quat
    return quat


def canonicalize_feedback_obs(feedback_obs, prev_quaternion=None):
    if feedback_obs is None:
        return None, prev_quaternion

    eef_pos, eef_quat, gripper_pos = feedback_obs
    canonical_quat = canonicalize_quaternion_xyzw(eef_quat, prev_quaternion)
    return (eef_pos, canonical_quat.tolist(), gripper_pos), canonical_quat


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quest VR teleoperation bridge.",
    )
    parser.add_argument(
        "--input-mode",
        choices=["xr", "keyboard"],
        default=DEFAULT_INPUT_MODE,
        help="Choose whether commands come from XR or terminal keyboard input.",
    )
    parser.add_argument(
        "--arm-control-mode",
        choices=["target_pose", "tm_script"],
        default=DEFAULT_ARM_CONTROL_MODE,
        help="Choose how arm targets are sent to the robot.",
    )
    parser.add_argument(
        "--publish-rate-hz",
        type=float,
        default=DEFAULT_PUBLISH_RATE_HZ,
        help="Legacy teleop publish-rate default kept for backward compatibility.",
    )
    parser.add_argument(
        "--control-rate-hz",
        type=float,
        default=DEFAULT_CONTROL_RATE_HZ,
        help="XR arm command publish rate in Hz. Higher values usually feel more responsive.",
    )
    parser.add_argument(
        "--obs-action-rate-hz",
        type=float,
        default=30,
        help="Obs/action calculation and HDF5 publish max rate (Hz). Use 0 for unlimited.",
    )
    parser.add_argument(
        "--teleop-max-speed",
        type=float,
        default=DEFAULT_TELEOP_MAX_SPEED,
        help="SafetyMonitor end-effector speed limit in m/s for XR mode.",
    )
    parser.add_argument(
        "--teleop-smoothing-tau",
        type=float,
        default=DEFAULT_TELEOP_SMOOTHING_TAU,
        help="SafetyMonitor smoothing time constant in seconds for XR mode. Use 0 to disable smoothing.",
    )
    parser.add_argument(
        "--tm-script-blocking",
        action="store_true",
        help="Wait for each TM send_script response before sending the next XR pose command.",
    )
    parser.add_argument(
        "--keyboard-step-mm",
        type=float,
        default=DEFAULT_KEYBOARD_STEP_MM,
        help="XY delta command size in mm for keyboard mode.",
    )
    parser.add_argument(
        "--keyboard-z-step-mm",
        type=float,
        default=DEFAULT_KEYBOARD_Z_STEP_MM,
        help="Z delta command size in mm for keyboard mode.",
    )
    parser.add_argument(
        "--keyboard-control-scale",
        type=float,
        default=DEFAULT_KEYBOARD_CONTROL_SCALE,
        help="Scale applied only to robot control delta commands in keyboard mode. HDF5 actions stay unscaled.",
    )
    parser.add_argument(
        "--keyboard-command-id",
        default="demo",
        help="Command id sent to TM for keyboard mode.",
    )
    return parser.parse_args()


def run_xr_mode(args):
    from quest_bridge_pkg.graphics_context import setup_graphics_binding, cleanup_graphics
    from quest_bridge_pkg.point_transformation import IncrementalTeleoperation
    from quest_bridge_pkg.safety_monitor import SafetyMonitor
    from quest_bridge_pkg.xr_interface import XRInterface

    control_rate_hz = args.control_rate_hz if args.control_rate_hz > 0.0 else args.publish_rate_hz
    publish_interval = 1.0 / max(control_rate_hz, 1e-6)
    if args.obs_action_rate_hz > 0:
        obs_action_interval = 1.0 / args.obs_action_rate_hz
    else:
        obs_action_interval = 0.0
    window = None
    xr_app = None
    ros_app = None
    # -------------------------------------------------
    # Setup Graphics & XR
    # -------------------------------------------------
    try:
        window, graphics_binding, context_info = setup_graphics_binding()
        xr_app = XRInterface(graphics_binding, context_info=context_info)

        # -------------------------------------------------
        # Setup ROS
        # -------------------------------------------------
        ros_app = RosInterface()
    except Exception:
        cleanup_graphics(window)
        raise

    # -------------------------------------------------
    # Safety Monitor
    # -------------------------------------------------
    safety = SafetyMonitor(
        max_speed=args.teleop_max_speed,
        workspace_bounds={
            "x_min": -0.8, "x_max": 0.8,
            "y_min":  0.0, "y_max": 0.8,
            "z_min":  0.0, "z_max": 0.8,
        },
        smoothing_tau=args.teleop_smoothing_tau,
    )

    # # show safety bounds in graphics (optional, for debugging)
    # arm_example = [[0,0,0], [0,0.0,0.3], [0.0,0.2,0.5], [0.0,0.4,0.5]]  # base→mid→end
    # safety.visualize_bounds(arm_joints=arm_example)

    # -------------------------------------------------
    # State
    # -------------------------------------------------
    is_initialized = False
    teleop = IncrementalTeleoperation()
    gripper_closed = True
    current_gripper_action = GRIPPER_OPEN_VALUE  # 1.0=open, -1.0=closed
    gripper_action_initialized = False
    last_publish_time = 0.0  # 上次發佈控制指令的時間戳
    last_obs_action_time = 0.0  # 上次計算/發佈 obs/action 的時間戳
    prev_feedback_obs = None
    prev_feedback_stamp = None
    prev_feedback_quat = None
    prev_obs_eef_pos = None
    prev_obs_eef_quat = None
    prev_obs_gripper_pos = None

    print(
        "Running. Press B to anchor. "
        f"Arm control mode: {args.arm_control_mode}. "
        f"Command rate: {control_rate_hz:.2f} Hz. "
        f"Obs/action rate: {args.obs_action_rate_hz:.2f} Hz. "
        f"Max speed: {args.teleop_max_speed:.2f} m/s. "
        f"Smoothing tau: {args.teleop_smoothing_tau:.3f} s. "
        f"TM script blocking: {args.tm_script_blocking}."
    )

    try:
        latest_states = None
        while xr_app.poll_events():
            frame_state = xr_app.wait_frame()
            xr_app.begin_frame()
            display_time = frame_state.predicted_display_time

            now = time.time()
            # --- obs/action 計算與資料發佈（高頻）---
            if obs_action_interval == 0.0 or (now - last_obs_action_time) >= obs_action_interval:
                if xr_app.sync_actions():
                    states = xr_app.get_action_states(display_time)
                    latest_states = states
                    if "pose" in states:
                        pos_vr = np.asarray(states["pose"]["position"], dtype=float)
                        rot_vr = states["pose"]["orientation"]
                        if not isinstance(rot_vr, R):
                            raise TypeError(f"Expected scipy Rotation, got {type(rot_vr)}")
                        # Gripper button
                        if not gripper_action_initialized:
                            gripper_pos_fb = ros_app.get_gripper_feedback_pos(gripper_output_index=0)
                            if gripper_pos_fb is not None:
                                is_closed_fb = gripper_value_is_closed(gripper_pos_fb)
                                current_gripper_action = (
                                    GRIPPER_CLOSE_VALUE if is_closed_fb else GRIPPER_OPEN_VALUE
                                )
                                gripper_closed = not is_closed_fb
                                gripper_action_initialized = True
                        a_btn = states.get("a_button", {})
                        if a_btn.get("active") and a_btn.get("changed"):
                            ros_app.publish_gripper(close=gripper_closed)
                            current_gripper_action = (
                                GRIPPER_CLOSE_VALUE if gripper_closed else GRIPPER_OPEN_VALUE
                            )
                            gripper_closed = not gripper_closed
                        # Anchor/calibration
                        b_btn = states.get("b_button", {})
                        if b_btn.get("active") and b_btn.get("changed"):
                            target_sim_origin = np.array([0.0, 0.4, 0.3])
                            target_sim_rot = R.from_quat([-0.707, 0.707, -0.000, 0.000])
                            teleop.set_start_poses(
                                hand_start_pos=pos_vr,
                                hand_start_quat=rot_vr.as_quat(),
                                arm_start_pos=target_sim_origin,
                                arm_start_quat=target_sim_rot.as_quat(),
                            )
                            teleop.set_hand2arm_transform([0, 0, 0], [0.7071, 0, 0, 0.7071])
                            safety.reset()
                            is_initialized = True
                            prev_feedback_obs = None
                            prev_feedback_stamp = None
                            prev_feedback_quat = None
                            prev_obs_eef_pos = None
                            prev_obs_eef_quat = None
                            prev_obs_gripper_pos = None
                        # Trigger: Relative motion output
                        trigger_val = states.get("trigger", 0.0)
                        if is_initialized and trigger_val > 0.5:
                            sync_result = teleop.sync_teleoperation(pos_vr, rot_vr.as_quat())
                            pos_sim = sync_result['arm_pos']
                            sim_quat = sync_result['arm_quat']
                            pos_sim, sim_quat = safety.process_pose(pos_sim, now, sim_quat)
                            feedback_sample = ros_app.get_robot_feedback_obs(
                                gripper_output_index=0,
                                return_stamp=True,
                            )
                            if feedback_sample is None:
                                curr_feedback_obs = None
                                curr_feedback_stamp = None
                            else:
                                curr_feedback_obs, curr_feedback_stamp = feedback_sample
                            curr_feedback_obs, prev_feedback_quat = canonicalize_feedback_obs(
                                curr_feedback_obs,
                                prev_feedback_quat,
                            )
                            # --- pub_for_hdf5 ---
                            if (
                                curr_feedback_obs is not None
                                and prev_feedback_obs is not None
                                and prev_feedback_stamp is not None
                            ):
                                realized_action = compute_action_from_robot_obs(prev_feedback_obs, curr_feedback_obs)
                                prev_obs_eef_pos, prev_obs_eef_quat, prev_obs_gripper_pos = prev_feedback_obs
                                ros_app.pub_for_hdf5(
                                    prev_obs_eef_pos,
                                    prev_obs_eef_quat,
                                    realized_action,
                                    prev_obs_gripper_pos[0],
                                    stamp=prev_feedback_stamp,
                                )
                            if curr_feedback_obs is not None:
                                prev_feedback_obs = curr_feedback_obs
                                prev_feedback_stamp = curr_feedback_stamp
                last_obs_action_time = now

            # --- 控制指令發佈（低頻）---
            if latest_states is not None and "pose" in latest_states:
                trigger_val = latest_states.get("trigger", 0.0)
                if is_initialized and trigger_val > 0.5 and (now - last_publish_time) >= publish_interval:
                    pos_vr = np.asarray(latest_states["pose"]["position"], dtype=float)
                    rot_vr = latest_states["pose"]["orientation"]
                    sync_result = teleop.sync_teleoperation(pos_vr, rot_vr.as_quat())
                    pos_sim = sync_result['arm_pos']
                    sim_quat = sync_result['arm_quat']
                    pos_sim, sim_quat = safety.process_pose(pos_sim, now, sim_quat)
                    if args.arm_control_mode == 'tm_script':
                        publish_ok = ros_app.publish_tm_script_pose(
                            pos_sim,
                            sim_quat,
                            wait_for_completion=args.tm_script_blocking,
                        )
                    else:
                        ros_app.publish_pose(pos_sim, sim_quat)
                        publish_ok = True
                    if publish_ok:
                        last_publish_time = now

            rclpy.spin_once(ros_app.node, timeout_sec=0)
            xr_app.end_frame(display_time)
            time.sleep(0.001)

    except KeyboardInterrupt:
        pass
    finally:
        if xr_app is not None:
            xr_app.destroy()
        if ros_app is not None:
            ros_app.shutdown()
        cleanup_graphics(window)


def run_keyboard_mode(args):
    if args.arm_control_mode != "tm_script":
        raise ValueError("Keyboard mode requires --arm-control-mode tm_script.")
    if not sys.stdin.isatty():
        raise RuntimeError("Keyboard mode must be run in a terminal that supports raw keyboard input.")
    if args.keyboard_control_scale < 0.0:
        raise ValueError("Keyboard mode requires --keyboard-control-scale >= 0.")

    if args.obs_action_rate_hz > 0:
        obs_action_interval = 1.0 / args.obs_action_rate_hz
    else:
        obs_action_interval = 0.0

    ros_app = RosInterface()
    keymap = build_keyboard_keymap(args.keyboard_step_mm, args.keyboard_z_step_mm)
    stdin_fd = sys.stdin.fileno()
    original_term_settings = termios.tcgetattr(stdin_fd)

    gripper_closed = True
    current_gripper_action = GRIPPER_OPEN_VALUE
    gripper_action_initialized = False
    hdf5_publish_enabled = False
    pending_keyboard_action = build_keyboard_idle_action(current_gripper_action)
    last_obs_action_time = 0.0
    prev_feedback_quat = None

    print_keyboard_controls(
        args.keyboard_step_mm,
        args.keyboard_z_step_mm,
        args.keyboard_control_scale,
    )
    tty.setcbreak(stdin_fd)
    termios.tcflush(stdin_fd, termios.TCIFLUSH)

    try:
        while rclpy.ok():
            now = time.time()
            rclpy.spin_once(ros_app.node, timeout_sec=0)

            if not gripper_action_initialized:
                gripper_pos_fb = ros_app.get_gripper_feedback_pos(gripper_output_index=0)
                if gripper_pos_fb is not None:
                    is_closed_fb = gripper_value_is_closed(gripper_pos_fb)
                    current_gripper_action = (
                        GRIPPER_CLOSE_VALUE if is_closed_fb else GRIPPER_OPEN_VALUE
                    )
                    gripper_closed = not is_closed_fb
                    gripper_action_initialized = True
                    pending_keyboard_action[-1] = current_gripper_action

            ready, _, _ = select.select([sys.stdin], [], [], 0.0)
            if ready:
                key = read_keyboard_key(stdin_fd)
                if key == "":
                    break
                if key in ("x", "X", "ESC", "\x03"):
                    break

                if key in ("k", "K"):
                    ros_app.publish_gripper(close=gripper_closed)
                    current_gripper_action = (
                        GRIPPER_CLOSE_VALUE if gripper_closed else GRIPPER_OPEN_VALUE
                    )
                    gripper_closed = not gripper_closed
                    pending_keyboard_action[-1] = current_gripper_action
                    print("Key pressed: toggle gripper")
                elif key in ("p", "P"):
                    hdf5_publish_enabled = not hdf5_publish_enabled
                    pending_keyboard_action = build_keyboard_idle_action(current_gripper_action)
                    status = "ON" if hdf5_publish_enabled else "OFF"
                    print(f"Key pressed: HDF5 publish {status}")
                elif key in ("r", "R"):
                    publish_ok = ros_app.publish_tm_script_reset(
                        command_id=args.keyboard_command_id,
                    )
                    if publish_ok:
                        pending_keyboard_action = build_keyboard_idle_action(current_gripper_action)
                    print("Key pressed: reset arm pose")
                else:
                    command = keymap.get(key)
                    if command is not None:
                        scaled_command = scale_keyboard_command(command, args.keyboard_control_scale)
                        publish_ok = ros_app.publish_tm_script_delta(
                            scaled_command.dx_mm,
                            scaled_command.dy_mm,
                            scaled_command.dz_mm,
                            command_id=args.keyboard_command_id,
                        )
                        if publish_ok:
                            pending_keyboard_action = build_keyboard_dataset_action(
                                command,
                                current_gripper_action,
                            )
                        print(f"Key pressed: {command.label}")

            if obs_action_interval == 0.0 or (now - last_obs_action_time) >= obs_action_interval:
                current_feedback_obs = ros_app.get_robot_feedback_obs(gripper_output_index=0)
                current_feedback_obs, prev_feedback_quat = canonicalize_feedback_obs(
                    current_feedback_obs,
                    prev_feedback_quat,
                )
                if current_feedback_obs is not None:
                    eef_pos, eef_quat, gripper_pos = current_feedback_obs
                    if hdf5_publish_enabled:
                        action_to_publish = pending_keyboard_action.copy()
                        action_to_publish[-1] = current_gripper_action
                        ros_app.pub_for_hdf5(
                            eef_pos,
                            eef_quat,
                            action_to_publish,
                            gripper_pos[0],
                        )
                    pending_keyboard_action = build_keyboard_idle_action(current_gripper_action)
                last_obs_action_time = now

            time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(stdin_fd, termios.TCSADRAIN, original_term_settings)
        ros_app.shutdown()
        print("\nKeyboard control stopped.")


def main():
    args = parse_args()
    if args.control_rate_hz <= 0.0:
        raise ValueError("--control-rate-hz must be > 0.")
    if args.teleop_max_speed <= 0.0:
        raise ValueError("--teleop-max-speed must be > 0.")
    if args.teleop_smoothing_tau < 0.0:
        raise ValueError("--teleop-smoothing-tau must be >= 0.")
    if args.input_mode == "keyboard":
        run_keyboard_mode(args)
        return

    run_xr_mode(args)


if __name__ == "__main__":
    main()
