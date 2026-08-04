import xr
import ctypes
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

class XRInterface:
    def __init__(self, graphics_binding, context_info=None):
        self.graphics_binding = graphics_binding
        self.context_info = context_info or {}
        self.session_state = xr.SessionState.UNKNOWN
        self.running = True
        self.available_extensions = self._enumerate_available_extensions()
        self.enabled_extensions = self._get_enabled_extensions()
        self.runtime_name = None
        self.runtime_version = None
        
        # 1. Create Instance
        self.instance = self._create_instance()
        self._load_runtime_properties()
        
        # 2. Get System
        self.system_id = self._get_system()
        
        # 3. Create Session
        self.session = self._create_session()
        
        # 4. Setup Actions
        self.action_set, self.actions = self._setup_actions()
        self._suggest_bindings()
        self._attach_action_sets()
        
        # 5. Create Spaces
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
                    application_name="quest_bridge_pkg",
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
                    "SteamVR compositor is failing to start with `VRInitError_Compositor_CannotDRMLeaseDisplay`. "
                    "OpenXR session creation cannot succeed until SteamVR can keep `vrcompositor` alive."
                )
                break

        if self.runtime_name and "SteamVR" in self.runtime_name:
            hints.append(
                "If you are using ALVR on Linux, make sure the ALVR dashboard/streamer is running and the headset is connected/trusted before launching this node."
            )
            hints.append(
                "If SteamVR was launched directly, restart it through the ALVR launcher or Steam with the ALVR-recommended `vrmonitor.sh %command%` launch option."
            )

        return hints

    def _get_system(self):
        return xr.get_system(
            self.instance,
            xr.SystemGetInfo(
                form_factor=xr.FormFactor.HEAD_MOUNTED_DISPLAY
            ),
        )

    def _create_session(self):
        requirements = None
        if self.graphics_binding is not None:
            requirements = xr.get_opengl_graphics_requirements_khr(self.instance, self.system_id)

        try:
            return xr.create_session(
                self.instance,
                xr.SessionCreateInfo(
                    system_id=self.system_id,
                    next=self.graphics_binding,
                ),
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
                    f"{xr.Version(requirements.min_api_version_supported)} - {xr.Version(requirements.max_api_version_supported)}"
                )
            details.extend(self._get_runtime_failure_hints())
            details.append(
                "SteamVR on this machine also fails in a minimal OpenXR probe. "
                "Check `~/.steam/steam/logs/vrserver.txt` and `~/.steam/steam/logs/vrcompositor.txt`, ensure the headset is awake, "
                "and verify that another OpenXR sample can create a session."
            )
            raise RuntimeError("\n".join(details)) from exc

    def _setup_actions(self):
        action_set = xr.create_action_set(
            self.instance,
            xr.ActionSetCreateInfo(
                action_set_name="gameplay",
                localized_action_set_name="GamePlay",
            ),
        )
        
        actions = {}
        actions['right_joystick'] = xr.create_action(
            action_set,
            xr.ActionCreateInfo(
                action_type=xr.ActionType.VECTOR2F_INPUT,
                action_name="right_joystick",
                localized_action_name="Right Joystick",
            ),
        )
        actions['a_button'] = xr.create_action(
            action_set,
            xr.ActionCreateInfo(
                action_type=xr.ActionType.BOOLEAN_INPUT,
                action_name="a_button",
                localized_action_name="A Button",
            ),
        )
        actions['b_button'] = xr.create_action(
            action_set,
            xr.ActionCreateInfo(
                action_type=xr.ActionType.BOOLEAN_INPUT,
                action_name="b_button",
                localized_action_name="B Button",
            ),
        )
        actions['right_trigger'] = xr.create_action(
            action_set,
            xr.ActionCreateInfo(
                action_type=xr.ActionType.FLOAT_INPUT,
                action_name="right_trigger",
                localized_action_name="Right Trigger",
            ),
        )
        actions['right_grip'] = xr.create_action(
            action_set,
            xr.ActionCreateInfo(
                action_type=xr.ActionType.FLOAT_INPUT,
                action_name="right_grip",
                localized_action_name="Right Grip",
            ),
        )
        actions['right_hand_pose'] = xr.create_action(
            action_set,
            xr.ActionCreateInfo(
                action_type=xr.ActionType.POSE_INPUT,
                action_name="right_hand_pose",
                localized_action_name="Right Hand Pose",
            ),
        )
        
        return action_set, actions

    def _suggest_bindings(self):
        interaction_profile_path = xr.string_to_path(self.instance, "/interaction_profiles/oculus/touch_controller")
        
        xr.suggest_interaction_profile_bindings(
            self.instance,
            xr.InteractionProfileSuggestedBinding(
                interaction_profile=interaction_profile_path,
                suggested_bindings=[
                    xr.ActionSuggestedBinding(self.actions['right_joystick'], xr.string_to_path(self.instance, "/user/hand/right/input/thumbstick")),
                    xr.ActionSuggestedBinding(self.actions['a_button'], xr.string_to_path(self.instance, "/user/hand/right/input/a/click")),
                    xr.ActionSuggestedBinding(self.actions['b_button'], xr.string_to_path(self.instance, "/user/hand/right/input/b/click")),
                    xr.ActionSuggestedBinding(self.actions['right_trigger'], xr.string_to_path(self.instance, "/user/hand/right/input/trigger/value")),
                    xr.ActionSuggestedBinding(self.actions['right_grip'], xr.string_to_path(self.instance, "/user/hand/right/input/squeeze/value")),
                    xr.ActionSuggestedBinding(self.actions['right_hand_pose'], xr.string_to_path(self.instance, "/user/hand/right/input/grip/pose")),
                ],
            ),
        )

    def _attach_action_sets(self):
        xr.attach_session_action_sets(
            self.session,
            xr.SessionActionSetsAttachInfo(
                action_sets=[self.action_set]
            ),
        )

    def _create_spaces(self):
        spaces = {}
        spaces['right_hand'] = xr.create_action_space(
            self.session,
            xr.ActionSpaceCreateInfo(
                action=self.actions['right_hand_pose'],
                pose_in_action_space=xr.Posef(),
            ),
        )
        spaces['reference'] = xr.create_reference_space(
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
                event_type = event_buffer.type
                if event_type == xr.StructureType.EVENT_DATA_SESSION_STATE_CHANGED:
                    event = ctypes.cast(ctypes.byref(event_buffer), ctypes.POINTER(xr.EventDataSessionStateChanged)).contents
                    self._handle_session_state_change(event)
            except xr.EventUnavailable:
                break
            except Exception as e:
                print(f"Poll error: {e}")
                break
        return self.running

    def _handle_session_state_change(self, event):
        self.session_state = event.state
        print(f"Session state changed: {event.state}")
        if event.state == xr.SessionState.READY:
            xr.begin_session(
                self.session,
                xr.SessionBeginInfo(
                    primary_view_configuration_type=xr.ViewConfigurationType.PRIMARY_STEREO
                ),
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
            active_action_set = xr.ActiveActionSet(
                action_set=self.action_set,
                subaction_path=xr.NULL_PATH,
            )
            xr.sync_actions(
                self.session,
                xr.ActionsSyncInfo(
                    active_action_sets=[active_action_set],
                ),
            )
            return True
        return False

    def get_action_states(self, display_time):
        states = {}
        
        # Joystick
        r_stick = xr.get_action_state_vector2f(self.session, xr.ActionStateGetInfo(action=self.actions['right_joystick'], subaction_path=xr.NULL_PATH))
        if r_stick.is_active:
            states['joystick'] = (r_stick.current_state.x, r_stick.current_state.y)

        # A Button
        a_btn = xr.get_action_state_boolean(self.session, xr.ActionStateGetInfo(action=self.actions['a_button'], subaction_path=xr.NULL_PATH))
        states['a_button'] = {
            'active': a_btn.current_state,
            'changed': a_btn.changed_since_last_sync
        }
        
        # B Button
        b_btn = xr.get_action_state_boolean(self.session, xr.ActionStateGetInfo(action=self.actions['b_button'], subaction_path=xr.NULL_PATH))
        states['b_button'] = {
            'active': b_btn.current_state,
            'changed': b_btn.changed_since_last_sync
        }
        
        # Trigger
        trigger = xr.get_action_state_float(self.session, xr.ActionStateGetInfo(action=self.actions['right_trigger'], subaction_path=xr.NULL_PATH))
        states['trigger'] = trigger.current_state
        
        # Grip
        grip = xr.get_action_state_float(self.session, xr.ActionStateGetInfo(action=self.actions['right_grip'], subaction_path=xr.NULL_PATH))
        states['grip'] = grip.current_state
        
        # Pose
        r_loc = xr.locate_space(self.spaces['right_hand'], self.spaces['reference'], display_time)
        if r_loc.location_flags & xr.SPACE_LOCATION_POSITION_VALID_BIT:
            p = r_loc.pose.position
            o = r_loc.pose.orientation
            states['pose'] = {
                'position': np.array([p.x, p.y, p.z]),
                'orientation': R.from_quat([o.x, o.y, o.z, o.w]) # Scipy: x, y, z, w
            }
            
        return states

    def destroy(self):
        session = getattr(self, 'session', None)
        if session:
            try:
                xr.destroy_session(session)
            except Exception:
                pass
        if self.instance:
            xr.destroy_instance(self.instance)
