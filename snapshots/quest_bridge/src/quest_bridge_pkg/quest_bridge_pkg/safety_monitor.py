import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp


class SafetyMonitor:
    def __init__(self, max_speed=1.0, workspace_bounds=None, smoothing_tau=0.05):
        """
        Initializes the Safety Monitor.

        Args:
            max_speed (float): Maximum allowed speed in meters per second.
            workspace_bounds (dict, optional): Workspace limits.
            smoothing_tau (float): Time constant (seconds) for time-consistent EMA.
                                   alpha_dt = 1 - exp(-dt / tau)
                                   Smaller tau = faster response (less smoothing).
                                   Larger tau = more smoothing but more lag.
                                   e.g. tau=0.05 means ~50ms smoothing window.
        """
        self.max_speed = max_speed
        self.bounds = workspace_bounds
        self.tau = smoothing_tau
        self.last_pos = None
        self.last_time = None
        self.smoothed_pos = None
        self.smoothed_quat = None  # for quaternion SLERP smoothing

    def _clip_to_bounds(self, pos):
        clipped = np.array(pos, dtype=float, copy=True)
        if not self.bounds:
            return clipped

        clipped[0] = np.clip(clipped[0], self.bounds.get('x_min', -np.inf), self.bounds.get('x_max', np.inf))
        clipped[1] = np.clip(clipped[1], self.bounds.get('y_min', -np.inf), self.bounds.get('y_max', np.inf))
        clipped[2] = np.clip(clipped[2], self.bounds.get('z_min', -np.inf), self.bounds.get('z_max', np.inf))
        return clipped

    def process_pose(self, target_pos, current_time, target_quat=None):
        """
        Filters the target position (and optionally orientation) for safety and smoothness.

        Args:
            target_pos (array-like): Target position [x, y, z].
            current_time (float):   Current timestamp in seconds.
            target_quat (array-like, optional): Target quaternion [x, y, z, w].
                                                If provided, SLERP smoothing is applied.

        Returns:
            final_pos (np.ndarray): Filtered position.
            smoothed_quat (np.ndarray or None): Filtered quaternion [x,y,z,w], or None if not provided.
        """
        raw_target = self._clip_to_bounds(target_pos)

        if self.last_pos is None:
            self.last_pos = raw_target.copy()
            self.smoothed_pos = raw_target.copy()
            self.last_time = current_time
            if target_quat is not None:
                self.smoothed_quat = np.array(target_quat, dtype=float)
                return raw_target.copy(), self.smoothed_quat.copy()
            return raw_target.copy(), None

        dt = current_time - self.last_time
        if dt <= 0.0001:
            if target_quat is not None:
                return self._clip_to_bounds(self.smoothed_pos), self.smoothed_quat.copy() if self.smoothed_quat is not None else np.array(target_quat)
            return self._clip_to_bounds(self.smoothed_pos), None

        # 1. Time-Consistent Exponential Smoothing (LPF)
        # alpha_dt = 1 - exp(-dt / tau)
        # This ensures the smoothing effect is independent of the publish rate.
        if self.tau <= 1e-6:
            alpha_dt = 1.0
        else:
            alpha_dt = 1.0 - np.exp(-dt / self.tau)
        self.smoothed_pos = alpha_dt * raw_target + (1.0 - alpha_dt) * self.smoothed_pos
        self.smoothed_pos = self._clip_to_bounds(self.smoothed_pos)

        # 2. Velocity Limiting (based on smoothed position)
        displacement = self.smoothed_pos - self.last_pos
        distance = np.linalg.norm(displacement)

        final_pos = self.smoothed_pos.copy()
        if distance > 0:
            speed = distance / dt
            if speed > self.max_speed:
                max_step = self.max_speed * dt
                ratio = max_step / distance
                final_pos = self.last_pos + displacement * ratio

        # 3. Workspace Limiting
        final_pos = self._clip_to_bounds(final_pos)

        # Update position state
        self.last_pos = final_pos.copy()
        self.last_time = current_time

        # 4. Quaternion SLERP Smoothing
        smoothed_quat_out = None
        if target_quat is not None:
            raw_quat = np.array(target_quat, dtype=float)
            if self.smoothed_quat is None:
                self.smoothed_quat = raw_quat.copy()
            else:
                key_rots = R.from_quat([self.smoothed_quat, raw_quat])
                slerp = Slerp([0, 1], key_rots)
                self.smoothed_quat = slerp(alpha_dt).as_quat()
            smoothed_quat_out = self.smoothed_quat.copy()

        return final_pos, smoothed_quat_out

    def visualize_bounds(self, arm_joints=None):
        """Open a simple 3‑D window showing the workspace limits as a wireframe box.

        Optionally draw a crude robot arm skeleton defined by a sequence of 3‑D
        joint positions.  "arm_joints" should be an (N,3) array-like giving the
        coordinates of each joint (including base and end‑effector).  If not
        provided a default generic two‑link stick of length 0.5 m is shown for
        illustration purposes.

        Requires matplotlib; if it is not installed the method is a no‑op and prints
        a warning.  The plot is blocking so can be called from a script or
        interactive session, e.g.::

            safety = SafetyMonitor(...)
            safety.visualize_bounds()
            safety.visualize_bounds(arm_joints=[[0,0,0],[0,0,0.4],[0.2,0.4,0.4]])

        This is meant for debugging – the actual runtime graphics (XR/OpenGL)
        are handled elsewhere and not modified here.
        """
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D projection)
        except ImportError:
            print("matplotlib not available; cannot draw bounds")
            return

        if not self.bounds:
            print("no bounds defined")
            return

        # read extents (use default ±inf as zero-sized if missing)
        x_min = self.bounds.get('x_min', 0.0)
        x_max = self.bounds.get('x_max', 0.0)
        y_min = self.bounds.get('y_min', 0.0)
        y_max = self.bounds.get('y_max', 0.0)
        z_min = self.bounds.get('z_min', 0.0)
        z_max = self.bounds.get('z_max', 0.0)

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        # draw edges of the box
        xs = [x_min, x_max]
        ys = [y_min, y_max]
        zs = [z_min, z_max]

        for xi in xs:
            for yi in ys:
                ax.plot([xi, xi], [yi, yi], zs, color='r')
        for xi in xs:
            for zi in zs:
                ax.plot([xi, xi], ys, [zi, zi], color='r')
        for yi in ys:
            for zi in zs:
                ax.plot(xs, [yi, yi], [zi, zi], color='r')

        # draw simple arm if requested
        if arm_joints is None:
            # default stick: base at origin, two segments totaling 0.5m
            # oriented along +Y so the 'arm' points away from viewer in that direction
            arm_joints = np.array([[0.0, 0.0, 0.0],
                                    [0.0, 0.3, 0.0],
                                    [0.0, 0.5, 0.0]])
        else:
            arm_joints = np.asarray(arm_joints, dtype=float)
        if arm_joints.ndim == 2 and arm_joints.shape[1] == 3 and arm_joints.shape[0] >= 2:
            ax.plot(arm_joints[:,0], arm_joints[:,1], arm_joints[:,2],
                    color='b', linewidth=2, marker='o', label='arm')
            ax.legend()

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Workspace bounds')
        # set limits to the bounds for better view
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_zlim(z_min, z_max)
        plt.show()

    def reset(self):
        """Resets the safety monitor state."""
        self.last_pos = None
        self.last_time = None
        self.smoothed_pos = None
        self.smoothed_quat = None
