#!/usr/bin/env python3
"""Publish raw Quest 2 controller state from OpenXR to ROS 2 topics."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import xr
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import Joy


PACKAGE_SOURCE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PACKAGE_SOURCE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_SOURCE_ROOT)

from quest_bridge_pkg.graphics_context import cleanup_graphics, setup_graphics_binding


DEFAULT_PUBLISH_RATE_HZ = 60.0
DEFAULT_UDP_HOST = "127.0.0.1"
DEFAULT_UDP_PORT = 50051

SESSION_STATE_DESCRIPTIONS = {
    xr.SessionState.UNKNOWN: "UNKNOWN / 未知狀態",
    xr.SessionState.IDLE: "IDLE / 閒置，等待 OpenXR runtime 準備",
    xr.SessionState.READY: "READY / 已準備，可以開始 session",
    xr.SessionState.SYNCHRONIZED: "SYNCHRONIZED / 已同步，等待畫面可見或取得焦點",
    xr.SessionState.VISIBLE: "VISIBLE / 畫面可見，但尚未取得手把輸入焦點",
    xr.SessionState.FOCUSED: "FOCUSED / 已取得焦點，可讀取手把按鈕與姿態",
    xr.SessionState.STOPPING: "STOPPING / session 正在停止",
    xr.SessionState.LOSS_PENDING: "LOSS_PENDING / session 即將遺失",
    xr.SessionState.EXITING: "EXITING / runtime 正在退出",
}


def normalize_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=float).reshape(4)
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(norm) or norm <= 1.0e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    return quat / norm


class DualControllerXRInterface:
    """Small OpenXR wrapper for Oculus/Meta Touch controller input."""

    def __init__(self, graphics_binding, context_info=None):
        self.graphics_binding = graphics_binding
        self.context_info = context_info or {}
        self.session_state = xr.SessionState.UNKNOWN
        self.running = True
        self.available_extensions = self._enumerate_available_extensions()
        self.enabled_extensions = self._get_enabled_extensions()
        self.runtime_name = None
        self.runtime_version = None

        self.instance = self._create_instance()
        self._load_runtime_properties()
        self.system_id = self._get_system()
        self.session = self._create_session()
        self.action_set, self.actions = self._setup_actions()
        self._suggest_bindings()
        self._attach_action_sets()
        self.spaces = self._create_spaces()

    def _enumerate_available_extensions(self):
        extensions = set()
        for ext in xr.enumerate_instance_extension_properties():
            name = ext.extension_name.decode() if isinstance(ext.extension_name, bytes) else ext.extension_name
            extensions.add(name)
        return extensions

    def _get_enabled_extensions(self):
        enabled = []
        if self.graphics_binding is not None and xr.KHR_OPENGL_ENABLE_EXTENSION_NAME in self.available_extensions:
            enabled.append(xr.KHR_OPENGL_ENABLE_EXTENSION_NAME)
        if self.graphics_binding is None and xr.MND_HEADLESS_EXTENSION_NAME in self.available_extensions:
            enabled.append(xr.MND_HEADLESS_EXTENSION_NAME)
        return enabled

    def _create_instance(self):
        return xr.create_instance(
            xr.InstanceCreateInfo(
                enabled_extension_names=self.enabled_extensions,
                application_info=xr.ApplicationInfo(
                    application_name="quest2_dual_controller_bridge",
                    engine_name="quest_bridge_pkg",
                    api_version=xr.XR_API_VERSION_1_0,
                ),
            )
        )

    def _load_runtime_properties(self):
        properties = xr.get_instance_properties(self.instance)
        runtime_name = properties.runtime_name
        self.runtime_name = runtime_name.decode() if isinstance(runtime_name, bytes) else str(runtime_name)
        self.runtime_version = str(properties.runtime_version)

    def _get_runtime_failure_hints(self):
        hints = []
        log_candidates = [
            Path.home() / ".steam/steam/logs/vrcompositor.txt",
            Path.home() / ".steam/steam/logs/vrcompositor.previous.txt",
        ]
        for log_path in log_candidates:
            if not log_path.exists():
                continue
            try:
                log_text = log_path.read_text(errors="ignore")
            except OSError:
                continue
            if "VRInitError_Compositor_CannotDRMLeaseDisplay" in log_text:
                hints.append(
                    "SteamVR compositor is failing to start with "
                    "`VRInitError_Compositor_CannotDRMLeaseDisplay`."
                )
                break

        if self.runtime_name and "SteamVR" in self.runtime_name:
            hints.append(
                "If you are using ALVR on Linux, make sure the ALVR streamer is running "
                "and the headset is connected/trusted before launching this node."
            )
        return hints

    def _get_system(self):
        return xr.get_system(
            self.instance,
            xr.SystemGetInfo(form_factor=xr.FormFactor.HEAD_MOUNTED_DISPLAY),
        )

    def _create_session(self):
        requirements = None
        if self.graphics_binding is not None:
            requirements = xr.get_opengl_graphics_requirements_khr(self.instance, self.system_id)

        try:
            return xr.create_session(
                self.instance,
                xr.SessionCreateInfo(system_id=self.system_id, next=self.graphics_binding),
            )
        except xr.RuntimeFailureError as exc:
            details = [
                "OpenXR session creation failed.",
                f"Runtime: {self.runtime_name or 'unknown'} {self.runtime_version or ''}".strip(),
                f"Enabled extensions: {', '.join(self.enabled_extensions) if self.enabled_extensions else 'none'}",
            ]
            actual_gl_version = self.context_info.get("actual_gl_version")
            if actual_gl_version:
                details.append(f"Current OpenGL version: {actual_gl_version}")
            if requirements is not None:
                details.append(
                    "Runtime OpenGL requirement: "
                    f"{xr.Version(requirements.min_api_version_supported)} - "
                    f"{xr.Version(requirements.max_api_version_supported)}"
                )
            details.extend(self._get_runtime_failure_hints())
            raise RuntimeError("\n".join(details)) from exc

    def _setup_actions(self):
        action_set = xr.create_action_set(
            self.instance,
            xr.ActionSetCreateInfo(
                action_set_name="quest2_dual_controller",
                localized_action_set_name="Quest 2 Dual Controller",
            ),
        )

        actions = {}
        for hand in ("left", "right"):
            actions[f"{hand}_thumbstick"] = xr.create_action(
                action_set,
                xr.ActionCreateInfo(
                    action_type=xr.ActionType.VECTOR2F_INPUT,
                    action_name=f"{hand}_thumbstick",
                    localized_action_name=f"{hand.title()} Thumbstick",
                ),
            )
            actions[f"{hand}_trigger"] = xr.create_action(
                action_set,
                xr.ActionCreateInfo(
                    action_type=xr.ActionType.FLOAT_INPUT,
                    action_name=f"{hand}_trigger",
                    localized_action_name=f"{hand.title()} Trigger",
                ),
            )
            actions[f"{hand}_grip"] = xr.create_action(
                action_set,
                xr.ActionCreateInfo(
                    action_type=xr.ActionType.FLOAT_INPUT,
                    action_name=f"{hand}_grip",
                    localized_action_name=f"{hand.title()} Grip",
                ),
            )
            actions[f"{hand}_pose"] = xr.create_action(
                action_set,
                xr.ActionCreateInfo(
                    action_type=xr.ActionType.POSE_INPUT,
                    action_name=f"{hand}_pose",
                    localized_action_name=f"{hand.title()} Controller Pose",
                ),
            )

        for button_name, label in (("x_button", "X Button"), ("y_button", "Y Button"), ("a_button", "A Button"), ("b_button", "B Button")):
            actions[button_name] = xr.create_action(
                action_set,
                xr.ActionCreateInfo(
                    action_type=xr.ActionType.BOOLEAN_INPUT,
                    action_name=button_name,
                    localized_action_name=label,
                ),
            )

        return action_set, actions

    def _suggest_bindings(self):
        profile_path = xr.string_to_path(self.instance, "/interaction_profiles/oculus/touch_controller")
        suggested = [
            xr.ActionSuggestedBinding(
                self.actions["left_thumbstick"],
                xr.string_to_path(self.instance, "/user/hand/left/input/thumbstick"),
            ),
            xr.ActionSuggestedBinding(
                self.actions["right_thumbstick"],
                xr.string_to_path(self.instance, "/user/hand/right/input/thumbstick"),
            ),
            xr.ActionSuggestedBinding(
                self.actions["left_trigger"],
                xr.string_to_path(self.instance, "/user/hand/left/input/trigger/value"),
            ),
            xr.ActionSuggestedBinding(
                self.actions["right_trigger"],
                xr.string_to_path(self.instance, "/user/hand/right/input/trigger/value"),
            ),
            xr.ActionSuggestedBinding(
                self.actions["left_grip"],
                xr.string_to_path(self.instance, "/user/hand/left/input/squeeze/value"),
            ),
            xr.ActionSuggestedBinding(
                self.actions["right_grip"],
                xr.string_to_path(self.instance, "/user/hand/right/input/squeeze/value"),
            ),
            xr.ActionSuggestedBinding(
                self.actions["left_pose"],
                xr.string_to_path(self.instance, "/user/hand/left/input/grip/pose"),
            ),
            xr.ActionSuggestedBinding(
                self.actions["right_pose"],
                xr.string_to_path(self.instance, "/user/hand/right/input/grip/pose"),
            ),
            xr.ActionSuggestedBinding(
                self.actions["x_button"],
                xr.string_to_path(self.instance, "/user/hand/left/input/x/click"),
            ),
            xr.ActionSuggestedBinding(
                self.actions["y_button"],
                xr.string_to_path(self.instance, "/user/hand/left/input/y/click"),
            ),
            xr.ActionSuggestedBinding(
                self.actions["a_button"],
                xr.string_to_path(self.instance, "/user/hand/right/input/a/click"),
            ),
            xr.ActionSuggestedBinding(
                self.actions["b_button"],
                xr.string_to_path(self.instance, "/user/hand/right/input/b/click"),
            ),
        ]
        xr.suggest_interaction_profile_bindings(
            self.instance,
            xr.InteractionProfileSuggestedBinding(
                interaction_profile=profile_path,
                suggested_bindings=suggested,
            ),
        )

    def _attach_action_sets(self):
        xr.attach_session_action_sets(
            self.session,
            xr.SessionActionSetsAttachInfo(action_sets=[self.action_set]),
        )

    def _create_spaces(self):
        spaces = {}
        for hand in ("left", "right"):
            spaces[hand] = xr.create_action_space(
                self.session,
                xr.ActionSpaceCreateInfo(
                    action=self.actions[f"{hand}_pose"],
                    pose_in_action_space=xr.Posef(),
                ),
            )
        spaces["reference"] = xr.create_reference_space(
            self.session,
            xr.ReferenceSpaceCreateInfo(
                reference_space_type=xr.ReferenceSpaceType.LOCAL,
                pose_in_reference_space=xr.Posef(),
            ),
        )
        return spaces

    def poll_events(self):
        while True:
            try:
                event_buffer = xr.poll_event(self.instance)
                if event_buffer.type == xr.StructureType.EVENT_DATA_SESSION_STATE_CHANGED:
                    event = ctypes.cast(ctypes.byref(event_buffer), ctypes.POINTER(xr.EventDataSessionStateChanged)).contents
                    self._handle_session_state_change(event)
            except xr.EventUnavailable:
                break
            except Exception as exc:
                print(f"Poll error: {exc}")
                break
        return self.running

    def _handle_session_state_change(self, event):
        self.session_state = event.state
        state_description = SESSION_STATE_DESCRIPTIONS.get(
            event.state,
            "UNKNOWN_STATE / 未知 OpenXR session 狀態",
        )
        print(f"Session state changed: {int(event.state)} ({state_description})")
        if event.state == xr.SessionState.READY:
            xr.begin_session(
                self.session,
                xr.SessionBeginInfo(primary_view_configuration_type=xr.ViewConfigurationType.PRIMARY_STEREO),
            )
            print("Session began")
        elif event.state == xr.SessionState.STOPPING:
            xr.end_session(self.session)
            print("Session ended")
            self.running = False

    def wait_frame(self):
        return xr.wait_frame(self.session, xr.FrameWaitInfo())

    def begin_frame(self):
        xr.begin_frame(self.session, xr.FrameBeginInfo())

    def end_frame(self, display_time):
        xr.end_frame(
            self.session,
            xr.FrameEndInfo(
                display_time=display_time,
                environment_blend_mode=xr.EnvironmentBlendMode.OPAQUE,
                layers=[],
            ),
        )

    def sync_actions(self):
        if self.session_state == xr.SessionState.FOCUSED:
            active_action_set = xr.ActiveActionSet(action_set=self.action_set, subaction_path=xr.NULL_PATH)
            xr.sync_actions(
                self.session,
                xr.ActionsSyncInfo(active_action_sets=[active_action_set]),
            )
            return True
        return False

    def get_action_states(self, display_time):
        left_stick = self._get_vector2("left_thumbstick")
        right_stick = self._get_vector2("right_thumbstick")
        return {
            "poses": {
                "left": self._locate_controller("left", display_time),
                "right": self._locate_controller("right", display_time),
            },
            "axes": {
                "left_trigger": self._get_float("left_trigger"),
                "right_trigger": self._get_float("right_trigger"),
                "left_grip": self._get_float("left_grip"),
                "right_grip": self._get_float("right_grip"),
                "left_stick_x": left_stick[0],
                "left_stick_y": left_stick[1],
                "right_stick_x": right_stick[0],
                "right_stick_y": right_stick[1],
            },
            "buttons": {
                "x": self._get_bool("x_button"),
                "y": self._get_bool("y_button"),
                "a": self._get_bool("a_button"),
                "b": self._get_bool("b_button"),
            },
        }

    def _get_vector2(self, action_name):
        state = xr.get_action_state_vector2f(
            self.session,
            xr.ActionStateGetInfo(action=self.actions[action_name], subaction_path=xr.NULL_PATH),
        )
        if getattr(state, "is_active", True):
            return float(state.current_state.x), float(state.current_state.y)
        return 0.0, 0.0

    def _get_float(self, action_name):
        state = xr.get_action_state_float(
            self.session,
            xr.ActionStateGetInfo(action=self.actions[action_name], subaction_path=xr.NULL_PATH),
        )
        if getattr(state, "is_active", True):
            return float(state.current_state)
        return 0.0

    def _get_bool(self, action_name):
        state = xr.get_action_state_boolean(
            self.session,
            xr.ActionStateGetInfo(action=self.actions[action_name], subaction_path=xr.NULL_PATH),
        )
        if getattr(state, "is_active", True):
            return bool(state.current_state)
        return False

    def _locate_controller(self, hand, display_time):
        location = xr.locate_space(self.spaces[hand], self.spaces["reference"], display_time)
        valid_flags = xr.SPACE_LOCATION_POSITION_VALID_BIT | xr.SPACE_LOCATION_ORIENTATION_VALID_BIT
        if (location.location_flags & valid_flags) != valid_flags:
            return None

        position = location.pose.position
        orientation = location.pose.orientation
        return {
            "position": np.array([position.x, position.y, position.z], dtype=float),
            "orientation_xyzw": normalize_quat_xyzw(
                np.array([orientation.x, orientation.y, orientation.z, orientation.w], dtype=float)
            ),
        }

    def destroy(self):
        session = getattr(self, "session", None)
        if session:
            try:
                xr.destroy_session(session)
            except Exception:
                pass
        instance = getattr(self, "instance", None)
        if instance:
            xr.destroy_instance(instance)


class Quest2RosPublisher:
    """ROS 2 publisher for Quest 2 controller state."""

    def __init__(self, frame_id):
        rclpy.init()
        self.node = Node("quest2_dual_controller_bridge")
        self.frame_id = frame_id
        self.left_pose_pub = self.node.create_publisher(PoseStamped, "/quest2/left_pose", 10)
        self.right_pose_pub = self.node.create_publisher(PoseStamped, "/quest2/right_pose", 10)
        self.joy_pub = self.node.create_publisher(Joy, "/quest2/joy", 10)

    def publish(self, states):
        stamp = self.node.get_clock().now().to_msg()
        for hand, publisher in (("left", self.left_pose_pub), ("right", self.right_pose_pub)):
            pose = states["poses"].get(hand)
            if pose is None:
                continue
            msg = PoseStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = self.frame_id
            msg.pose.position.x = float(pose["position"][0])
            msg.pose.position.y = float(pose["position"][1])
            msg.pose.position.z = float(pose["position"][2])
            quat = pose["orientation_xyzw"]
            msg.pose.orientation.x = float(quat[0])
            msg.pose.orientation.y = float(quat[1])
            msg.pose.orientation.z = float(quat[2])
            msg.pose.orientation.w = float(quat[3])
            publisher.publish(msg)

        axes = states["axes"]
        buttons = states["buttons"]
        joy_msg = Joy()
        joy_msg.header.stamp = stamp
        joy_msg.header.frame_id = self.frame_id
        joy_msg.axes = [
            float(axes["left_trigger"]),
            float(axes["right_trigger"]),
            float(axes["left_grip"]),
            float(axes["right_grip"]),
            float(axes["left_stick_x"]),
            float(axes["left_stick_y"]),
            float(axes["right_stick_x"]),
            float(axes["right_stick_y"]),
        ]
        joy_msg.buttons = [
            int(buttons["x"]),
            int(buttons["y"]),
            int(buttons["a"]),
            int(buttons["b"]),
        ]
        self.joy_pub.publish(joy_msg)

    def shutdown(self):
        self.node.destroy_node()
        rclpy.shutdown()


class Quest2UdpPublisher:
    """UDP publisher that Isaac Sim's Python can read without importing ROS 2."""

    def __init__(self, host: str, port: int):
        self.address = (host, int(port))
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def publish(self, states):
        packet = {
            "time": time.time(),
            "poses": {
                "left": self._serialize_pose(states["poses"].get("left")),
                "right": self._serialize_pose(states["poses"].get("right")),
            },
            "axes": [
                float(states["axes"]["left_trigger"]),
                float(states["axes"]["right_trigger"]),
                float(states["axes"]["left_grip"]),
                float(states["axes"]["right_grip"]),
                float(states["axes"]["left_stick_x"]),
                float(states["axes"]["left_stick_y"]),
                float(states["axes"]["right_stick_x"]),
                float(states["axes"]["right_stick_y"]),
            ],
            "buttons": [
                int(states["buttons"]["x"]),
                int(states["buttons"]["y"]),
                int(states["buttons"]["a"]),
                int(states["buttons"]["b"]),
            ],
        }
        payload = json.dumps(packet, separators=(",", ":")).encode("utf-8")
        self.socket.sendto(payload, self.address)

    @staticmethod
    def _serialize_pose(pose):
        if pose is None:
            return None
        return {
            "position": np.asarray(pose["position"], dtype=float).tolist(),
            "orientation_xyzw": np.asarray(pose["orientation_xyzw"], dtype=float).tolist(),
        }

    def shutdown(self):
        self.socket.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Publish Quest 2 controller state to ROS 2.")
    parser.add_argument(
        "--publish-rate-hz",
        type=float,
        default=DEFAULT_PUBLISH_RATE_HZ,
        help="ROS topic publish rate.",
    )
    parser.add_argument(
        "--frame-id",
        default="openxr_local",
        help="Frame id used in published PoseStamped and Joy messages.",
    )
    parser.add_argument(
        "--udp-host",
        default=DEFAULT_UDP_HOST,
        help="Host/IP that receives a JSON UDP copy of controller state.",
    )
    parser.add_argument(
        "--udp-port",
        type=int,
        default=DEFAULT_UDP_PORT,
        help="UDP port that receives a JSON copy of controller state.",
    )
    parser.add_argument(
        "--disable-udp",
        action="store_true",
        help="Disable the UDP copy and only publish ROS 2 topics.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print a short controller-state heartbeat once per second.",
    )
    return parser.parse_args()


def print_usage_guide(args):
    udp_status = (
        f"已送出 UDP controller packets 到 {args.udp_host}:{args.udp_port}"
        if not args.disable_udp
        else "UDP 輸出已關閉，只發布 ROS 2 topics"
    )
    print()
    print("Quest 2 / IsaacLab GR1T2 操作提示")
    print("--------------------------------")
    print("這個終端機負責讀取 Quest 2 兩支手把，並發布到 ROS 2 topics / UDP。")
    print(udp_status)
    print()
    print("進入 IsaacLab 場景後：")
    print("  B           ：anchor 目前手把姿態，開始以當前位置作為操作基準")
    print("  Y           ：空閒時刪除上一筆已匯出的 demo，然後重錄")
    print("  A 或 X       ：丟棄目前 recording attempt，reset 場景後重來")
    print("  左 trigger   ：啟用左 wrist 位置 / 姿態控制")
    print("  右 trigger   ：啟用右 wrist 位置 / 姿態控制")
    print("  左 grip      ：閉合 / 放開左手")
    print("  右 grip      ：閉合 / 放開右手")
    print()
    print("建議流程：")
    print("  1. 等 Session state changed: 5 (FOCUSED)，代表已可讀取手把。")
    print("  2. 進入場景後，若想從乾淨狀態開始，先按 A 或 X reset。")
    print("  3. 把兩支手把放到舒服的起始姿勢。")
    print("  4. 按 B anchor，開始錄製目前這一筆 demo。")
    print("  5. 按住對應 trigger 移動手把，控制對應 wrist；使用 grip 控制手部閉合。")
    print("  6. 若上一筆成功 demo 不理想，空閒時按 Y 刪除，再按 B 重錄。")
    print("  7. 錄滿目標筆數後，按 B 接受並結束；或按 Y 刪最後一筆重錄。")
    print()


def main():
    args = parse_args()
    if args.publish_rate_hz <= 0.0:
        raise ValueError("--publish-rate-hz must be > 0.")

    window = None
    xr_app = None
    ros_pub = None
    udp_pub = None
    publish_interval = 1.0 / args.publish_rate_hz
    last_publish_time = 0.0
    last_verbose_time = 0.0

    try:
        window, graphics_binding, context_info = setup_graphics_binding()
        xr_app = DualControllerXRInterface(graphics_binding, context_info=context_info)
        ros_pub = Quest2RosPublisher(frame_id=args.frame_id)
        if not args.disable_udp:
            udp_pub = Quest2UdpPublisher(args.udp_host, args.udp_port)
        print(
            "Publishing Quest 2 controller topics: /quest2/left_pose, "
            "/quest2/right_pose, /quest2/joy"
        )
        if udp_pub is not None:
            print(f"Also sending UDP controller packets to {args.udp_host}:{args.udp_port}")
        print_usage_guide(args)

        while rclpy.ok() and xr_app.poll_events():
            frame_state = xr_app.wait_frame()
            xr_app.begin_frame()
            display_time = frame_state.predicted_display_time
            now = time.monotonic()

            if xr_app.sync_actions() and now - last_publish_time >= publish_interval:
                states = xr_app.get_action_states(display_time)
                ros_pub.publish(states)
                if udp_pub is not None:
                    udp_pub.publish(states)
                last_publish_time = now

                if args.verbose and now - last_verbose_time >= 1.0:
                    left_ok = states["poses"]["left"] is not None
                    right_ok = states["poses"]["right"] is not None
                    print(
                        "left_pose=%s right_pose=%s LT=%.2f RT=%.2f LG=%.2f RG=%.2f"
                        % (
                            left_ok,
                            right_ok,
                            states["axes"]["left_trigger"],
                            states["axes"]["right_trigger"],
                            states["axes"]["left_grip"],
                            states["axes"]["right_grip"],
                        )
                    )
                    last_verbose_time = now

            rclpy.spin_once(ros_pub.node, timeout_sec=0.0)
            xr_app.end_frame(display_time)
            time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        if xr_app is not None:
            xr_app.destroy()
        if ros_pub is not None:
            ros_pub.shutdown()
        if udp_pub is not None:
            udp_pub.shutdown()
        cleanup_graphics(window)


if __name__ == "__main__":
    main()
