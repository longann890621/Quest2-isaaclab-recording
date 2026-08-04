#!/usr/bin/env python3

"""Launch a GR1T2 IsaacLab scene and stream the desktop/window to Quest 2.

This is a 2D mirror workflow. It intentionally does not use Isaac Sim XR,
OpenXR, SteamVR rendering, or the Quest controller bridge.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


DEFAULT_TASK = "Isaac-PickPlace-GR1T2-Abs-v0"
DEFAULT_ISAAC_SCRIPT = "scripts/environments/teleoperation/teleop_gr1t2_quest2_ros2_agent.py"
DEFAULT_WINDOW_TITLE = "Isaac Sim"


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Launch the GR1T2 IsaacLab scene and stream a 2D view to Quest 2."
    )
    parser.add_argument("--task", default=DEFAULT_TASK, help=f"IsaacLab task. Default: {DEFAULT_TASK}")
    parser.add_argument(
        "--isaac-script",
        default=DEFAULT_ISAAC_SCRIPT,
        help=f"IsaacLab Python entrypoint. Default: {DEFAULT_ISAAC_SCRIPT}",
    )
    parser.add_argument(
        "--no-enable-pinocchio",
        action="store_true",
        help="Do not pass --enable_pinocchio to the IsaacLab scene script.",
    )
    parser.add_argument(
        "--capture",
        choices=["desktop", "window"],
        default="desktop",
        help="Capture full desktop or one X11 window. Default: desktop",
    )
    parser.add_argument(
        "--window-title",
        default=DEFAULT_WINDOW_TITLE,
        help=f"Window title substring when --capture window is used. Default: {DEFAULT_WINDOW_TITLE!r}",
    )
    parser.add_argument(
        "--wait-window-sec",
        type=float,
        default=90.0,
        help="Seconds to wait for the window title when --capture window is used. Default: 90",
    )
    parser.add_argument(
        "--stream-delay-sec",
        type=float,
        default=5.0,
        help="Seconds to wait after launching IsaacLab before starting desktop stream. Default: 5",
    )
    parser.add_argument("--host", default="0.0.0.0", help="HTTP bind host. Default: 0.0.0.0")
    parser.add_argument("--port", type=int, default=8088, help="HTTP port. Default: 8088")
    parser.add_argument("--fps", type=int, default=15, help="Capture FPS. Default: 15")
    parser.add_argument(
        "--scale-width",
        type=int,
        default=1280,
        help="Output width; 0 disables scaling. Default: 1280",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=6,
        help="MJPEG quality. Lower is better/larger. Default: 6",
    )
    parser.add_argument("--adb-reverse", action="store_true", help="Run adb reverse for USB browser access.")
    parser.add_argument(
        "isaac_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments passed to the IsaacLab scene after a literal --.",
    )
    args = parser.parse_args()

    extra_isaac_args = args.isaac_args
    if extra_isaac_args and extra_isaac_args[0] == "--":
        extra_isaac_args = extra_isaac_args[1:]

    return args, extra_isaac_args


def isaaclab_root_from_script() -> Path:
    return Path(__file__).resolve().parents[2]


def launch_process(command: list[str], cwd: Path) -> subprocess.Popen:
    return subprocess.Popen(command, cwd=str(cwd), preexec_fn=os.setsid)


def terminate_process(process: subprocess.Popen | None, name: str) -> None:
    if process is None or process.poll() is not None:
        return

    print(f"[INFO] Stopping {name}...")
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        process.wait(timeout=5)
    except ProcessLookupError:
        pass


def x11_window_exists(title: str) -> bool:
    try:
        output = subprocess.check_output(
            ["xwininfo", "-root", "-tree"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False

    return title.lower() in output.lower()


def wait_for_window(title: str, timeout_sec: float, isaac_proc: subprocess.Popen) -> bool:
    print(f"[INFO] Waiting for an X11 window containing {title!r}...")
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if isaac_proc.poll() is not None:
            print("[ERROR] IsaacLab exited before the target window appeared.", file=sys.stderr)
            return False
        if x11_window_exists(title):
            print("[INFO] Target window found.")
            return True
        time.sleep(1.0)

    print(
        f"[ERROR] Could not find an X11 window containing {title!r} within {timeout_sec:.0f} seconds.",
        file=sys.stderr,
    )
    return False


def main() -> int:
    args, extra_isaac_args = parse_args()
    isaaclab_root = isaaclab_root_from_script()
    isaaclab_sh = isaaclab_root / "isaaclab.sh"
    stream_script = isaaclab_root / "scripts/tools/stream_isaacsim_desktop_to_quest2.py"

    if not isaaclab_sh.exists():
        print(f"[ERROR] Could not find IsaacLab launcher: {isaaclab_sh}", file=sys.stderr)
        return 1
    if not stream_script.exists():
        print(f"[ERROR] Could not find streamer script: {stream_script}", file=sys.stderr)
        return 1

    isaac_cmd = [
        str(isaaclab_sh),
        "-p",
        args.isaac_script,
        "--task",
        args.task,
    ]
    if not args.no_enable_pinocchio:
        isaac_cmd.append("--enable_pinocchio")
    isaac_cmd.extend(extra_isaac_args)

    stream_cmd = [
        str(stream_script),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--fps",
        str(args.fps),
        "--scale-width",
        str(args.scale_width),
        "--quality",
        str(args.quality),
    ]
    if args.adb_reverse:
        stream_cmd.append("--adb-reverse")
    if args.capture == "window":
        stream_cmd.extend(["--window-title", args.window_title])

    print("[INFO] Launching IsaacLab scene:")
    print("       " + " ".join(isaac_cmd))
    isaac_proc: subprocess.Popen | None = launch_process(isaac_cmd, isaaclab_root)
    stream_proc: subprocess.Popen | None = None

    try:
        if args.capture == "window":
            if not wait_for_window(args.window_title, args.wait_window_sec, isaac_proc):
                return 1
        else:
            print(f"[INFO] Waiting {args.stream_delay_sec:.1f}s before starting desktop stream...")
            time.sleep(max(0.0, args.stream_delay_sec))

        if isaac_proc.poll() is not None:
            print("[ERROR] IsaacLab exited before streaming started.", file=sys.stderr)
            return int(isaac_proc.returncode or 1)

        print("[INFO] Starting Quest 2 2D stream:")
        print("       " + " ".join(stream_cmd))
        print("[INFO] Open the printed HTTP URL in the Quest 2 browser.")
        stream_proc = launch_process(stream_cmd, isaaclab_root)
        return int(stream_proc.wait())
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
        return 130
    finally:
        terminate_process(stream_proc, "stream server")
        terminate_process(isaac_proc, "IsaacLab")


if __name__ == "__main__":
    raise SystemExit(main())
