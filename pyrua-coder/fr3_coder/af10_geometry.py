"""AF10 mapping from the existing web scene to the AgenticRobot Duo base.

Translations in metres. Matrices are parent_T_child, with points as columns.
The AF10 AgenticRobot model supplies the right base transform and flange
offset. These values describe the station geometry in the Duo base.
"""
from __future__ import annotations

import numpy as np

from .frames import CV_TO_GL

DUO_T_LINK0 = np.array([
    [0.8809678140979391, -0.4012022843492418, 0.25086338424817717, 0.058867],
    [0.44015064707000257, 0.5002366388995447, -0.7456746696692492, -0.050180],
    [0.173675324693396, 0.7673330646697273, 0.6172818233653141, 0.213887],
    [0., 0., 0., 1.],
])
FLANGE_T_PINCH = np.eye(4)
FLANGE_T_PINCH[2, 3] = 0.1558
# From hardware.franka_duo.robotiq, AF10 operator empty-close and RoboDojo.
OPEN_RAW, EMPTY_RAW, STROKE_M, HOLD_MIN_OPENING = 3, 255, 0.085, 0.01


def matrix(value):
    out = np.asarray(value)
    if (out.shape != (4, 4) or out.dtype.kind not in 'fiu' or not np.isfinite(out).all()
            or not np.allclose(out[3], [0., 0., 0., 1.], atol=1e-8, rtol=0)):
        raise ValueError('Expected a finite homogeneous 4x4 matrix in metres')
    rot = out[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-3, rtol=0) or np.linalg.det(rot) <= 0:
        raise ValueError('Expected a proper rotation')
    return np.asarray(out, dtype=float)


def world_from_duo(frame):
    return matrix(frame.canon_t_base['right']) @ np.linalg.inv(DUO_T_LINK0)


def duo_from_camera(frame, web_camera_gl):
    # The webcam in scene.capture() uses graphics axes. Convert once, after
    # the station has applied its own (per capture) hand-eye calibration.
    return np.linalg.inv(world_from_duo(frame)) @ matrix(web_camera_gl) @ CV_TO_GL


def to_web_tcp(frame, base_pinch):
    # Bring the measured pad centre back to the physical flange. Retain the
    # station's actual TCP offset and its per-episode choice of roll sign.
    return (world_from_duo(frame) @ matrix(base_pinch) @ np.linalg.inv(FLANGE_T_PINCH)
            @ matrix(frame.flange_t_tcp) @ matrix(frame.flip['right']))


def from_web_tcp(frame, canon_tcp):
    return (np.linalg.inv(world_from_duo(frame)) @ matrix(canon_tcp)
            @ np.linalg.inv(matrix(frame.flip['right'])) @ np.linalg.inv(matrix(frame.flange_t_tcp))
            @ FLANGE_T_PINCH)


def encoder_status(gripper):
    # Both station drivers treat 0x09 as a historical idle watchdog on a read.
    # Preserve the raw fault field. Motion eligibility stays with the adapter.
    if (gripper.get('unavailable') or gripper.get('fault') not in (0, 9)
            or gripper.get('activation_status') != 3 or not gripper.get('activated')):
        raise ValueError('No healthy gripper feedback')
    req, pos = gripper.get('position_requested'), gripper.get('position')
    if any(type(v) is not int or not 0 <= v <= 255 for v in (req, pos)):
        raise ValueError('Missing or invalid raw gripper registers')
    span = EMPTY_RAW - OPEN_RAW
    gap = max(0, max(OPEN_RAW, req) - max(OPEN_RAW, pos))
    fraction = (EMPTY_RAW - max(OPEN_RAW, pos)) / span
    # Do not interpret an in-flight finger position as a settled grasp.
    return dict(measured_position=pos, position_requested=req, closure_shortfall_raw=gap,
                holding=(gap / span > HOLD_MIN_OPENING) if gripper.get('obj_status') in (1, 2, 3) else None,
                opening=fraction, width_m=fraction * STROKE_M)


def read_state(scene, arm='right'):
    if arm != 'right':
        raise ValueError('This AF10 extension is calibrated for the right arm')
    snap = scene.snapshot(fresh=True)
    state = snap['arms'][arm]
    flange = DUO_T_LINK0 @ matrix(scene.frame.flange_base(state))
    result = dict(arm=arm, base_pinch=(flange @ FLANGE_T_PINCH).tolist(), base_flange=flange.tolist(),
                  base_link0=DUO_T_LINK0.tolist(), world_from_base=world_from_duo(scene.frame).tolist(),
                  robot_mode=state.get('robot_mode'), current_errors=state.get('current_errors'),
                  q_rad=state['q'], dq_rad_s=state.get('dq'), gripper=snap['gripper'],
                  **encoder_status(snap['gripper']))
    if 'O_F_ext_hat_K' in state:
        result['wrench_link0_N_Nm'] = state['O_F_ext_hat_K']
    return result
