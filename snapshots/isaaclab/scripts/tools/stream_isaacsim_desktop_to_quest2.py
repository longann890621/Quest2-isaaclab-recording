#!/usr/bin/env python3

"""Stream an Isaac Sim desktop/window view to Quest 2 as a browser page.

This is a 2D mirror path. It does not use Isaac Sim XR, OpenXR rendering,
SteamVR Desktop View, or IsaacLab recording internals.
"""

from __future__ import annotations

import argparse
import http.server
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class CaptureRegion:
    x: int
    y: int
    width: int
    height: int
    label: str


def run_text(command: list[str]) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as exc:
        output = exc.output.strip()
        if output:
            raise RuntimeError(output) from exc
        raise


def parse_geometry(value: str) -> CaptureRegion:
    match = re.fullmatch(r"(\d+)x(\d+)(?:\+(\d+)\+(\d+))?", value)
    if not match:
        raise ValueError("geometry must be WIDTHxHEIGHT or WIDTHxHEIGHT+X+Y")

    width, height, x, y = match.groups()
    return CaptureRegion(
        x=int(x or 0),
        y=int(y or 0),
        width=int(width),
        height=int(height),
        label=f"geometry {value}",
    )


def get_desktop_region() -> CaptureRegion:
    output = run_text(["xdpyinfo"])
    match = re.search(r"dimensions:\s+(\d+)x(\d+)\s+pixels", output)
    if not match:
        raise RuntimeError("could not read desktop size from xdpyinfo")
    return CaptureRegion(
        x=0,
        y=0,
        width=int(match.group(1)),
        height=int(match.group(2)),
        label="full desktop",
    )


def find_window_id(title: str) -> str:
    output = run_text(["xwininfo", "-root", "-tree"])
    title_lower = title.lower()
    candidates: list[tuple[int, str, str]] = []

    for line in output.splitlines():
        if title_lower not in line.lower():
            continue
        match = re.search(r"(0x[0-9a-fA-F]+)", line)
        if not match:
            continue
        # Prefer shallower windows. Deep child widgets often share the title.
        indent = len(line) - len(line.lstrip())
        candidates.append((indent, match.group(1), line.strip()))

    if not candidates:
        raise RuntimeError(
            f"could not find any X11 window containing title: {title!r}. "
            "Start the Isaac Sim GUI first, run this script with --list-windows, "
            "or omit --window-title to stream the full desktop."
        )

    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def get_window_region(title: str) -> CaptureRegion:
    window_id = find_window_id(title)
    output = run_text(["xwininfo", "-id", window_id])

    def read_int(pattern: str) -> int:
        match = re.search(pattern, output)
        if not match:
            raise RuntimeError(f"could not parse xwininfo output for {pattern}")
        return int(match.group(1))

    return CaptureRegion(
        x=read_int(r"Absolute upper-left X:\s+(-?\d+)"),
        y=read_int(r"Absolute upper-left Y:\s+(-?\d+)"),
        width=read_int(r"Width:\s+(\d+)"),
        height=read_int(r"Height:\s+(\d+)"),
        label=f"window title {title!r} ({window_id})",
    )


def list_windows() -> None:
    output = run_text(["xwininfo", "-root", "-tree"])
    rows: list[tuple[str, str, str]] = []

    for line in output.splitlines():
        match = re.search(r"(0x[0-9a-fA-F]+)\s+\"([^\"]*)\":.*?(\d+x\d+\+\-?\d+\+\-?\d+)", line)
        if not match:
            continue
        window_id, title, geometry = match.groups()
        if title:
            rows.append((window_id, geometry, title))

    if not rows:
        print("[INFO] No named X11 windows found.")
        return

    print("[INFO] Named X11 windows:")
    for window_id, geometry, title in rows:
        print(f"  {window_id:>10}  {geometry:>18}  {title}")


def local_ips() -> list[str]:
    ips: list[str] = []
    try:
        output = run_text(["hostname", "-I"])
        ips.extend(ip for ip in output.split() if "." in ip and not ip.startswith("127."))
    except Exception:
        pass

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip not in ips and not ip.startswith("127."):
                ips.append(ip)
    except Exception:
        pass

    return ips


def build_ffmpeg_command(args: argparse.Namespace, region: CaptureRegion) -> list[str]:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-f",
        "x11grab",
        "-draw_mouse",
        "1" if args.draw_mouse else "0",
        "-framerate",
        str(args.fps),
        "-video_size",
        f"{region.width}x{region.height}",
        "-i",
        f"{args.display}+{region.x},{region.y}",
    ]

    if args.scale_width > 0:
        command.extend(["-vf", f"scale={args.scale_width}:-2"])

    command.extend(
        [
            "-q:v",
            str(args.quality),
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-",
        ]
    )
    return command


def iter_jpegs(stream) -> Iterable[bytes]:
    buffer = bytearray()
    while True:
        chunk = stream.read(8192)
        if not chunk:
            return
        buffer.extend(chunk)

        while True:
            start = buffer.find(b"\xff\xd8")
            if start < 0:
                if len(buffer) > 2:
                    del buffer[:-2]
                break

            end = buffer.find(b"\xff\xd9", start + 2)
            if end < 0:
                if start > 0:
                    del buffer[:start]
                break

            frame = bytes(buffer[start : end + 2])
            del buffer[: end + 2]
            yield frame


class StreamServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_class, args, region: CaptureRegion):
        super().__init__(server_address, handler_class)
        self.args = args
        self.region = region
        self.boundary = "isaacsim_frame"


class StreamHandler(http.server.BaseHTTPRequestHandler):
    server: StreamServer

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("[HTTP] " + fmt % args + "\n")

    def do_GET(self) -> None:
        if self.path in {"/", "/index.html"}:
            self.send_index()
        elif self.path.startswith("/stream.mjpg"):
            self.send_stream()
        else:
            self.send_error(404)

    def send_index(self) -> None:
        region = self.server.region
        body = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Isaac Sim 2D Stream</title>
  <style>
    html, body {{
      margin: 0;
      height: 100%;
      background: #050505;
      color: #e8e8e8;
      font-family: sans-serif;
      overflow: hidden;
    }}
    .wrap {{
      width: 100vw;
      height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #050505;
    }}
    img {{
      max-width: 100vw;
      max-height: 100vh;
      width: auto;
      height: auto;
      object-fit: contain;
    }}
    .badge {{
      position: fixed;
      left: 12px;
      bottom: 10px;
      padding: 7px 10px;
      border-radius: 4px;
      background: rgba(0, 0, 0, 0.62);
      font-size: 13px;
    }}
  </style>
</head>
<body>
  <div class="wrap"><img src="/stream.mjpg" alt="Isaac Sim stream"></div>
  <div class="badge">{region.label}: {region.width}x{region.height}+{region.x}+{region.y}</div>
</body>
</html>
"""
        encoded = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def send_stream(self) -> None:
        command = build_ffmpeg_command(self.server.args, self.server.region)
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        def log_stderr() -> None:
            assert process.stderr is not None
            for line in iter(process.stderr.readline, b""):
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    sys.stderr.write(f"[ffmpeg] {text}\n")

        threading.Thread(target=log_stderr, daemon=True).start()

        self.send_response(200)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={self.server.boundary}")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()

        try:
            assert process.stdout is not None
            for frame in iter_jpegs(process.stdout):
                self.wfile.write(f"--{self.server.boundary}\r\n".encode("ascii"))
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()


def maybe_enable_adb_reverse(port: int) -> None:
    if not shutil.which("adb"):
        print("[WARN] adb not found; skipping adb reverse.")
        return

    try:
        subprocess.check_call(["adb", "reverse", f"tcp:{port}", f"tcp:{port}"])
    except subprocess.CalledProcessError:
        print("[WARN] adb reverse failed. Check that Quest USB debugging is allowed.")
        return

    print(f"[INFO] adb reverse enabled. Quest browser can try: http://127.0.0.1:{port}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream a 2D desktop/window view to Quest 2 browser over HTTP."
    )
    parser.add_argument("--host", default="0.0.0.0", help="HTTP bind host. Default: 0.0.0.0")
    parser.add_argument("--port", type=int, default=8088, help="HTTP port. Default: 8088")
    parser.add_argument("--display", default=os.environ.get("DISPLAY", ":0"), help="X11 display.")
    parser.add_argument("--geometry", help="Capture geometry, e.g. 1920x1080+0+0.")
    parser.add_argument("--window-title", help="Capture first X11 window whose title contains this text.")
    parser.add_argument("--list-windows", action="store_true", help="List visible X11 windows and exit.")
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
    parser.add_argument("--no-draw-mouse", action="store_false", dest="draw_mouse")
    parser.add_argument("--adb-reverse", action="store_true", help="Run adb reverse for USB use.")
    parser.set_defaults(draw_mouse=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not shutil.which("ffmpeg"):
        print("[ERROR] ffmpeg is required but was not found.", file=sys.stderr)
        return 1
    if not shutil.which("xdpyinfo"):
        print("[ERROR] xdpyinfo is required but was not found.", file=sys.stderr)
        return 1
    if (args.window_title or args.list_windows) and not shutil.which("xwininfo"):
        print("[ERROR] xwininfo is required for --window-title or --list-windows.", file=sys.stderr)
        return 1

    if args.list_windows:
        list_windows()
        return 0

    if args.geometry:
        region = parse_geometry(args.geometry)
    elif args.window_title:
        region = get_window_region(args.window_title)
    else:
        region = get_desktop_region()

    if args.adb_reverse:
        maybe_enable_adb_reverse(args.port)

    server = StreamServer((args.host, args.port), StreamHandler, args, region)

    print("[INFO] Isaac Sim 2D browser stream is running.")
    print(f"[INFO] Capturing: {region.label} ({region.width}x{region.height}+{region.x}+{region.y})")
    print(f"[INFO] X11 display: {args.display}")
    print("[INFO] Open one of these URLs in Quest 2 Browser:")
    print(f"       http://127.0.0.1:{args.port}  (same machine or adb reverse)")
    for ip in local_ips():
        print(f"       http://{ip}:{args.port}")
    print("[INFO] Press Ctrl+C to stop.")

    def shutdown(signum, _frame) -> None:
        print("\n[INFO] Stopping stream server.")
        server.shutdown()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
