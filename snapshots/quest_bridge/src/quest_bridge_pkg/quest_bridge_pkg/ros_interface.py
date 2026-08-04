import rclpy
import numpy as np
from rclpy.node import Node
from robot_interface.msg import TargetPose, GripperState
from sensor_msgs.msg import JointState
from quest_bridge_msgs.msg import RobotState
from tm_msgs.msg import FeedbackState
from tm_msgs.srv import SendScript
from scipy.spatial.transform import Rotation as R
from gripper_contract import (
    GRIPPER_OPEN_VALUE,
    GRIPPER_CLOSE_VALUE,
    read_gripper_digital,
    digital_to_state,
)


TM_PTP_USE_TOOL_COORD = True
TM_PTP_VELOCITY_DEFAULT = 100
TM_PTP_ACCEL = 200
TM_PTP_BLEND = 100
TM_PTP_TAIL = (
    f"{TM_PTP_VELOCITY_DEFAULT}, {TM_PTP_ACCEL}, {TM_PTP_BLEND}, "
    f"{'true' if TM_PTP_USE_TOOL_COORD else 'false'}"
)  # velocity, acceleration, blend, tool_coord
TM_KEYBOARD_RESET_SCRIPT = 'PTP("CPP",0 ,400 ,200 ,-180, 0, -90, 50, 200, 100, false)'
EXPECTED_JOINT_DIM = 6
EXPECTED_TCP_SPEED_DIM = 6
EXPECTED_TCP_FORCE_DIM = 3


def _coerce_float32_list(values, expected_dim=None, allow_truncate=False):
    if values is None:
        return None

    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return None

    if expected_dim is not None:
        if arr.size < expected_dim:
            return None
        if arr.size > expected_dim:
            if not allow_truncate:
                return None
            arr = arr[:expected_dim]

    if not np.all(np.isfinite(arr)):
        return None

    return arr.tolist()


def gripper_value_is_closed(gripper_value: float) -> bool:
    return float(gripper_value) < 0.0


def gripper_digital_to_state_value(gripper_digital: int, close_value: int = 1) -> float:
    # Delegates to the shared gripper_contract so recording and inference use
    # the exact same digital->state mapping.
    return digital_to_state(gripper_digital, close_value)


def compute_action_from_robot_obs(prev_obs, curr_obs):
    """Build a dataset action from two consecutive robot feedback observations.

    The action represents the realized state transition from ``prev_obs`` to
    ``curr_obs`` in the same delta-action space used by inference:
    [dx, dy, dz, dRx_rad, dRy_rad, dRz_rad, gripper_state].
    """
    prev_eef_pos, prev_eef_quat, _prev_gripper_pos = prev_obs
    curr_eef_pos, curr_eef_quat, curr_gripper_pos = curr_obs

    prev_eef_pos = np.asarray(prev_eef_pos, dtype=float)
    curr_eef_pos = np.asarray(curr_eef_pos, dtype=float)
    prev_rot = R.from_quat(np.asarray(prev_eef_quat, dtype=float))
    curr_rot = R.from_quat(np.asarray(curr_eef_quat, dtype=float))

    delta_pos = curr_eef_pos - prev_eef_pos
    delta_rot = curr_rot * prev_rot.inv()
    delta_euler = delta_rot.as_euler('xyz', degrees=False)
    gripper_state = float(np.asarray(curr_gripper_pos, dtype=float).reshape(-1)[0])

    return np.concatenate([delta_pos, delta_euler, [gripper_state]])

class RosInterface:
    def __init__(self, node_name='quest_vr_publisher'):
        if not rclpy.ok():
            rclpy.init()
        self.node = Node(node_name)
        
        self.pose_pub = self.node.create_publisher(TargetPose, '/target_pose', 10)
        self.gripper_pub = self.node.create_publisher(GripperState, '/gripper_command', 10)
        self.send_script_client = self.node.create_client(SendScript, 'send_script')

        self.joint_states = None
        self.joint_states_sub = self.node.create_subscription(JointState, '/joint_states_isaac', self.joint_states_callback, 10)

        self.feedback_state = None
        self.feedback_sub = self.node.create_subscription(FeedbackState, '/feedback_states', self.feedback_callback, 10)

        self.hdf5_pub = self.node.create_publisher(RobotState, '/robot_state', 10)
        self.clock = self.node.get_clock()
        self.pending_send_script_future = None

    def _build_tm_ptp_cpp_script(self, pos, rot_quat, velocity=None):
        pos_mm = np.asarray(pos, dtype=float) * 1000.0
        rot_deg = R.from_quat(np.asarray(rot_quat, dtype=float)).as_euler('xyz', degrees=True)
        rot_deg = (rot_deg + 180.0) % 360.0 - 180.0

        values = [*pos_mm.tolist(), *rot_deg.tolist()]
        values_str = ' ,'.join(f'{value:.3f}' for value in values)
        if velocity is not None:
            vel = int(velocity)
            tool_coord = 'true' if TM_PTP_USE_TOOL_COORD else 'false'
            return f'PTP("CPP",{values_str}, {vel}, {TM_PTP_ACCEL}, {TM_PTP_BLEND}, {tool_coord})'
        return f'PTP("CPP",{values_str}, {TM_PTP_TAIL})'

    def _build_tm_move_ptp_cpp_script(self, dx_mm, dy_mm, dz_mm):
        return (
            'Move_PTP("CPP",'
            f'{float(dx_mm):.3f} ,{float(dy_mm):.3f} ,{float(dz_mm):.3f} ,'
            '0.000 ,0.000 ,0.000, '
            f'{TM_PTP_TAIL})'
        )

    def _call_send_script(self, script: str, command_id: str = 'demo', wait_for_completion: bool = True) -> bool:
        request = SendScript.Request()
        request.id = command_id
        request.script = script

        while not self.send_script_client.wait_for_service(timeout_sec=1.0):
            if not rclpy.ok():
                self.node.get_logger().error(
                    'Interrupted while waiting for send_script service. Exiting publish.'
                )
                return False
            self.node.get_logger().info('send_script service not available, waiting again...')

        if not wait_for_completion:
            if self.pending_send_script_future is not None and not self.pending_send_script_future.done():
                return False
            self.pending_send_script_future = self.send_script_client.call_async(request)
            return True

        future = self.send_script_client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future)

        if future.result() is None:
            self.node.get_logger().error('Failed to call send_script service.')
            return False

        return True

    def publish_pose(self, pos, rot_quat):
        """
        Publishes the pose to ROS2 using TargetPose message.
        
        Args:
            pos (list/array): [x, y, z] position
            rot_quat (list/array): [x, y, z, w] quaternion
        """
        msg = TargetPose()
        
        msg.pose.position.x = float(pos[0])
        msg.pose.position.y = float(pos[1])
        msg.pose.position.z = float(pos[2])
        
        msg.pose.orientation.x = float(rot_quat[0])
        msg.pose.orientation.y = float(rot_quat[1])
        msg.pose.orientation.z = float(rot_quat[2])
        msg.pose.orientation.w = float(rot_quat[3])
        
        msg.plan_only_ik = True
        
        self.pose_pub.publish(msg)

    def publish_tm_script_pose(self, pos, rot_quat, command_id='demo', wait_for_completion=True, velocity=None):
        script = self._build_tm_ptp_cpp_script(pos, rot_quat, velocity=velocity)
        return self._call_send_script(
            script,
            command_id=command_id,
            wait_for_completion=wait_for_completion,
        )

    def publish_tm_script_raw(self, script: str, command_id='demo', wait_for_completion=True):
        return self._call_send_script(
            script,
            command_id=command_id,
            wait_for_completion=wait_for_completion,
        )

    def publish_tm_script_delta(self, dx_mm, dy_mm, dz_mm, command_id='demo', wait_for_completion=True):
        script = self._build_tm_move_ptp_cpp_script(dx_mm, dy_mm, dz_mm)
        return self._call_send_script(
            script,
            command_id=command_id,
            wait_for_completion=wait_for_completion,
        )

    def publish_tm_script_reset(self, command_id='demo'):
        return self.publish_tm_script_raw(TM_KEYBOARD_RESET_SCRIPT, command_id=command_id)

    def publish_gripper(self, close):
        """
        Publishes the gripper command to ROS2 using GripperState message.
        
        Args:
            open_gripper (bool): True to open gripper, False to close
        """
        msg = GripperState()
        msg.close = close
        self.gripper_pub.publish(msg)

    def shutdown(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def joint_states_callback(self, msg):
        self.joint_states = msg

    def feedback_callback(self, msg):
        self.feedback_state = msg

    def _feedback_vector(self, field_name, expected_dim=None):
        if self.feedback_state is None:
            return None
        return _coerce_float32_list(getattr(self.feedback_state, field_name, None), expected_dim)

    def _joint_state_vector(self, field_name, expected_dim=None):
        if self.joint_states is None:
            return None
        return _coerce_float32_list(
            getattr(self.joint_states, field_name, None),
            expected_dim,
            allow_truncate=True,
        )

    def get_joint_states(self) -> JointState:
        return self.joint_states

    def get_gripper_feedback_pos(self, gripper_output_index=0):
        """
        Get gripper physical state from feedback ee_digital_output.

        Returns:
            float: 1.0 = open, -1.0 = closed, or None if unavailable.
        """
        gripper_digital = read_gripper_digital(self.feedback_state, gripper_output_index)
        if gripper_digital is None:
            return None
        return digital_to_state(gripper_digital)

    def get_gripper_digital_input(self) -> list[int] | None:
        """Return ee_digital_input as a list of ints, or None if unavailable."""
        if self.feedback_state is None:
            return None
        raw = getattr(self.feedback_state, 'ee_digital_input', None)
        if raw is None or len(raw) == 0:
            return None
        return [int(v) for v in raw]

    def get_robot_feedback_obs(self, gripper_output_index=0, return_stamp=False):
        """
        Get low-dim observation from robot feedback:
        - eef_pos/eef_quat: FeedbackState.tool_pose
        - gripper_pos: ee_digital_output[gripper_output_index] mapped to state (1=open, -1=closed)

        Returns:
            tuple(eef_pos[3], eef_quat[4], gripper_pos[1]) or None if unavailable.
            When ``return_stamp`` is True, returns ``(obs, stamp_msg)`` where
            ``stamp_msg`` is copied from ``FeedbackState.header.stamp``.
        """
        if self.feedback_state is None:
            return None

        gripper_digital = read_gripper_digital(self.feedback_state, gripper_output_index)
        if gripper_digital is None:
            self.node.get_logger().warn(
                f'feedback ee_digital_output[{gripper_output_index}] unavailable, skip this sample.'
            )
            return None

        if len(self.feedback_state.tool_pose) < 6:
            self.node.get_logger().warn(
                'feedback tool_pose unavailable or incomplete, skip this sample.'
            )
            return None

        tool_pose = np.asarray(self.feedback_state.tool_pose[:6], dtype=float)
        eef_pos = tool_pose[:3].tolist()
        eef_quat = R.from_euler('xyz', tool_pose[3:6], degrees=False).as_quat().tolist()

        gripper_pos = [digital_to_state(gripper_digital)]

        feedback_obs = (eef_pos, eef_quat, gripper_pos)
        if not return_stamp:
            return feedback_obs

        feedback_stamp = self.feedback_state.header.stamp
        stamp_msg = type(feedback_stamp)()
        stamp_msg.sec = int(feedback_stamp.sec)
        stamp_msg.nanosec = int(feedback_stamp.nanosec)
        return feedback_obs, stamp_msg

    def pub_for_hdf5(
        self, eef_pos, eef_quat, actions, gripper_state,
        stamp=None, rotation_format="quaternion", eef_rot6d=None
    ):
        """
        actions:        7-element array (quaternion) or 10-element (rotation_6d)
        gripper_state:  current physical state of the gripper BEFORE this action takes effect
                        1.0 = open, -1.0 = closed
        stamp:          optional ROS time message for the observation timestamp.
                        When omitted, falls back to publish time.
        rotation_format: "quaternion" (default) or "rotation_6d"
        eef_rot6d:      6-element list [r1x,r1y,r1z,r2x,r2y,r2z] when rotation_format=="rotation_6d"
        """
        robot_state = RobotState()
        if stamp is None:
            robot_state.header.stamp = self.clock.now().to_msg()
        else:
            robot_state.header.stamp.sec = int(stamp.sec)
            robot_state.header.stamp.nanosec = int(stamp.nanosec)
        robot_state.actions = [float(a) for a in actions]
        robot_state.eef_pos.x = float(eef_pos[0])
        robot_state.eef_pos.y = float(eef_pos[1])
        robot_state.eef_pos.z = float(eef_pos[2])
        robot_state.eef_quat.x = float(eef_quat[0])
        robot_state.eef_quat.y = float(eef_quat[1])
        robot_state.eef_quat.z = float(eef_quat[2])
        robot_state.eef_quat.w = float(eef_quat[3])
        robot_state.eef_rot6d = [float(v) for v in eef_rot6d] if eef_rot6d is not None else []

        # Physical gripper state at this frame (observation), independent from action
        robot_state.gripper_pos = [float(gripper_state)]

        # # Prefer FeedbackState so joint/tcp/torque share the same robot timestamp.
        # joint_pos = self._feedback_vector('joint_pos', EXPECTED_JOINT_DIM)
        # if joint_pos is None:
        #     joint_pos = self._joint_state_vector('position', EXPECTED_JOINT_DIM)
        # robot_state.joint_pos = joint_pos or []

        # joint_vel = self._feedback_vector('joint_vel', EXPECTED_JOINT_DIM)
        # if joint_vel is None:
        #     joint_vel = self._joint_state_vector('velocity', EXPECTED_JOINT_DIM)
        # robot_state.joint_vel = joint_vel or []

        # joint_torque = self._feedback_vector('joint_tor', EXPECTED_JOINT_DIM)
        # if joint_torque is None:
        #     joint_torque = self._joint_state_vector('effort', EXPECTED_JOINT_DIM)
        # robot_state.joint_torque = joint_torque or []

        # robot_state.tcp_speed = self._feedback_vector('tcp_speed', EXPECTED_TCP_SPEED_DIM) or []
        # robot_state.tcp_force = self._feedback_vector('tcp_force', EXPECTED_TCP_FORCE_DIM) or []

        # print(
        #     f'Publishing RobotState for HDF5: eef_pos={eef_pos}, eef_quat={eef_quat}, gripper_pos={gripper_state}, actions={actions}'
        # )
            
        self.hdf5_pub.publish(robot_state) 
