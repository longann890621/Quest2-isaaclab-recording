import numpy as np
from scipy.spatial.transform import Rotation as R

# -------------------------------------------------
# Config
# -------------------------------------------------
MOVEMENT_SCALE = 1.0

# VR → Sim fixed axis mapping (Quest2 → your sim)
# Adjust ONLY if your sim axis differs from OpenXR
R_vr_to_sim = R.identity()

# -------------------------------------------------
# Internal calibration state
# -------------------------------------------------
_vr_rot_ref = R.identity()
_vr_pos_ref = np.zeros(3)

# -------------------------------------------------
# Calibration
# -------------------------------------------------
def update_calibration(vr_rot_ref, vr_pos_ref=None):
    """
    Store VR reference pose at anchor time.
    vr_rot_ref: scipy Rotation
    vr_pos_ref: np.array(3,) or None
    """
    global _vr_rot_ref, _vr_pos_ref
    _vr_rot_ref = vr_rot_ref
    if vr_pos_ref is not None:
        _vr_pos_ref = vr_pos_ref.copy()

# -------------------------------------------------
# Position transform
# -------------------------------------------------
def transform_position(pos_vr_world, scale=MOVEMENT_SCALE):
    """
    Convert VR world position into Sim relative position.
    This correctly removes reference rotation.
    """
    # world delta
    delta_world = pos_vr_world - _vr_pos_ref

    # remove reference rotation (world → hand frame)
    delta_local = _vr_rot_ref.inv().apply(delta_world)

    # map VR axis to Sim axis
    delta_sim = R_vr_to_sim.apply(delta_local)

    return delta_sim * scale

# -------------------------------------------------
# Rotation transform
# -------------------------------------------------
def transform_rotation(rot_vr):
    """
    Convert VR rotation into Sim relative rotation.
    """
    r_now = rot_vr if isinstance(rot_vr, R) else R.from_quat(rot_vr)

    # relative rotation in hand frame
    r_relative = _vr_rot_ref.inv() * r_now

    # map VR axis to Sim axis
    r_sim = R_vr_to_sim * r_relative

    return r_sim
