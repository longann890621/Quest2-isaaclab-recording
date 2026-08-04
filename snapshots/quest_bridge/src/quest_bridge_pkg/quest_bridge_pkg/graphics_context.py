import os

try:
    import glfw
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "quest_bridge_pkg XR mode requires the `glfw` Python package in the interpreter used by ros2 run. "
        "This node currently runs with /usr/bin/python3 via scripts/quest_bridge_node. "
        "Install it with `python3 -m pip install --user glfw`."
    ) from exc

try:
    import xr
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "quest_bridge_pkg XR mode requires the `pyopenxr` Python package in the interpreter used by ros2 run. "
        "This node currently runs with /usr/bin/python3 via scripts/quest_bridge_node. "
        "Install it with `python3 -m pip install --user pyopenxr`."
    ) from exc

from OpenGL import GLX, GL


GL_CONTEXT_CANDIDATES = [
    (4, 6),
    (4, 5),
    (4, 4),
    (4, 3),
]

def setup_graphics_binding():
    display = os.environ.get("DISPLAY")
    if not display:
        raise RuntimeError(
            "quest_bridge_pkg XR mode requires an active X11/GL display, but DISPLAY is not set. "
            "Run the node from a desktop session with SteamVR access, or export DISPLAY before launching ros2 run."
        )

    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")

    try:
        window = None
        for major, minor in GL_CONTEXT_CANDIDATES:
            glfw.default_window_hints()
            glfw.window_hint(glfw.CLIENT_API, glfw.OPENGL_API)
            glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
            glfw.window_hint(glfw.DOUBLEBUFFER, glfw.FALSE)
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, major)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, minor)
            glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
            window = glfw.create_window(640, 480, "OpenXR GL Context", None, None)
            if window:
                break

        if not window:
            raise RuntimeError(
                "Failed to create a hidden OpenGL 4.3+ GLFW context required by the OpenXR runtime"
            )

        glfw.make_context_current(window)

        actual_gl_version = GL.glGetString(GL.GL_VERSION)
        if actual_gl_version is not None:
            actual_gl_version = actual_gl_version.decode()

        graphics_binding = xr.GraphicsBindingOpenGLXlibKHR(
            x_display=GLX.glXGetCurrentDisplay(),
            glx_drawable=GLX.glXGetCurrentDrawable(),
            glx_context=GLX.glXGetCurrentContext(),
        )

        context_info = {
            "requested_versions": [f"{major}.{minor}" for major, minor in GL_CONTEXT_CANDIDATES],
            "actual_gl_version": actual_gl_version,
        }
        return window, graphics_binding, context_info
    except Exception:
        if window:
            glfw.destroy_window(window)
        glfw.terminate()
        raise

def cleanup_graphics(window):
    if window:
        glfw.destroy_window(window)
    glfw.terminate()
