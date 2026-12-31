"""F10 copy only. Public calls go through the normal PyRUA ledger and backend."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np

from . import af10_geometry as geo
from .af10_metric import Metric6D, REQUIRED_USE, TOOL_HELP, RETRY_HELP
from .bridge import Refused

SOCKET = '/run/rua/af10/metric6d.sock'
CONTACT_CONTRACT = 'af10.power.insert.v1'


def no_contact():
    return dict(status='unavailable', reason='console_or_adapter_contact_not_available',
                dispatched=False, steps_used=0, stop_confirmed=None, holding=None, insertion_passed=None)


READS = ('af10_state', 'af10_capture', 'af10_capabilities', 'metric6d_assets', 'mask_gripper', 'metric6d')
WRITES = ('af10_move_pose', 'insert_cable')
HELP = """In a Python cell use a = robo.agentic and print(a.capabilities()).
a.read_state("right") returns measured_position, position_requested, holding, base_pinch,
base_flange and world_from_base. Holding uses the right encoder; None means unresolved.
a.capture("cam_right_wrist") refreshes via the station and returns RGB. It does not move the arm.
a.move_pose(base_pinch, arm="right", path="line") takes a 4x4 right pad pose in the Duo base, metres.
The pad frame points along +Z. The world_from_base matrix maps the Duo base to web Coder world.
A motion_session only indicates a Console session. It does not confirm an accepted motion.
The web planner plans a line, the station executes joint targets. Check reached, blocked, actual pose.
Use robo.move_to with web world coordinates only. Never pass a Duo-base position directly to it.
If the requested tool is missing, unavailable, interrupted, or motion is unconfirmed, report its
actual result. Do not claim success, emulate contact by pushing with goto, or resend an unknown motion."""
CONTACT_HELP = """a.insert_cable(axis_base, front_gap_m, depth_m, arm="right") accepts an already aligned
stationary right grip of a disconnected AF10 power connector. Pass a unit axis into the inlet in
the Duo base, the current positive face-to-mouth axial gap, and desired depth beyond the mouth,
both in metres. The station owns contact control. It returns holding without opening or withdrawing.
Print reason, stage, entry, stop_confirmed, holding, advanced_m, depth_estimate_m and insertion_passed.
An estimated depth or a stop is not proof of seating. A stalled or uncertain outcome is unconfirmed."""


class AgenticTools:
    def __init__(self, robot):
        self._robot = robot

    def capabilities(self):
        return self._robot._readonly('af10_capabilities', {})

    def read_state(self, arm='right'):
        return self._robot._readonly('af10_state', {'arm': arm})

    def capture(self, camera='cam_right_wrist'):
        self._robot._readonly('af10_capture', {'camera': camera})
        return self._robot.image(camera)

    def metric6d_assets(self, q='', page=1, page_size=48):
        return self._robot._readonly('metric6d_assets', dict(q=q, page=page, page_size=page_size))

    def mask_gripper(self, camera='cam_right_wrist'):
        return self._robot._readonly('mask_gripper', {'camera': camera})

    def metric6d(self, asset_id, camera='cam_right_wrist', *, preprocess=None, mesh_sha256=None,
                 prompts=None, sam3_threshold=None, pose_threshold=None):
        return self._robot._readonly('metric6d', dict(
            asset_id=asset_id, camera=camera, preprocess=preprocess, mesh_sha256=mesh_sha256,
            prompts=prompts, sam3_threshold=sam3_threshold, pose_threshold=pose_threshold))

    def move_pose(self, base_pinch, arm='right', path='line'):
        return self._robot._stateful('af10_move_pose', dict(
            arm=arm, base_pinch=np.asarray(base_pinch).tolist(), path=path), dict)

    def insert_cable(self, axis_base, front_gap_m, depth_m, arm='right'):
        # Don't label a missing service as a motion in the original Coder ledger.
        if not self.capabilities()['insert_cable']:
            return no_contact()
        return self._robot._stateful('insert_cable', dict(
            arm=arm, axis_base=np.asarray(axis_base).tolist(),
            front_gap_m=np.asarray(front_gap_m).tolist(), depth_m=np.asarray(depth_m).tolist()), dict)


class StationTools:
    """All agent calls, including contact, stay within the active Console job."""
    def __init__(self, toolkit, folder):
        self.tk = toolkit
        self.scene = toolkit.scene
        self.folder = Path(folder)
        self.frame = geo.world_from_duo(self.scene.frame)
        self.metric = Metric6D(self.folder, os.environ.get('F10_METRIC6D_SOCKET', SOCKET))
        self.images = {}
        self._index = None

    @property
    def steps(self):
        return self.tk.state.index(-1)

    def capabilities(self):
        socket = self.metric.socket_path
        flags = getattr(self.scene, 'af10_features', {})
        if not isinstance(flags, dict):
            flags = {}
        try:
            present = bool(socket and Path(socket).is_socket())
        except (OSError, ValueError):
            present = False
        # Observation and execution are different services. Do not infer contact
        # availability from a read-only snapshot or a working goto.
        return dict(metric6d_socket=present,
                    motion_session=self.scene.console is not None,
                    insert_cable=(self.scene.console is not None
                                  and flags.get('insert_cable') == CONTACT_CONTRACT),
                    frame='AF10 Duo base', arm='right')

    def help(self):
        flags = self.capabilities()
        parts = [HELP]
        if flags['metric6d_socket']:
            parts.extend(['metric6d_socket indicates an endpoint file. Check availability with the catalog.',
                          REQUIRED_USE, TOOL_HELP, RETRY_HELP])
        else:
            parts.append('Metric6D is not connected in this host. Report this when the task needs it.')
        if flags['insert_cable']:
            parts.append(CONTACT_HELP)
        else:
            parts.append('Station force insertion is unavailable. Do not substitute a position move for it.')
        return '\n'.join(parts)

    def _link(self, camera):
        # Always reuse the PNG seen by the model. No camera opens and no streaming threads.
        step = self.steps
        if self._index != step:
            self._index = step
            self.images.clear()
        key = step, camera
        if key in self.images:
            return self.images[key]
        cameras = self.tk.state.records[step]['cameras']
        if camera not in cameras or camera not in ('cam_right_wrist', 'cam_left_wrist', 'cam_head'):
            raise ValueError('Camera is not present on this observation')
        meta = cameras[camera]
        if meta.get('intrinsic_matrix') is None or meta.get('extrinsic_matrix') is None:
            raise ValueError('No calibrated image on this step')
        item = dict(frame=f'{camera}_{step:06d}', shape=meta['shape'], K=meta['intrinsic_matrix'],
                    base_cam=geo.duo_from_camera(self.scene.frame, meta['extrinsic_matrix']),
                    png_path=self.tk.state.artifact_path(camera + '.png', step=step))
        self.images[key] = item
        return item

    def capture(self, camera):
        from .tools import observation
        if camera not in self.tk.state.records[-1]['cameras']:
            raise ValueError('Camera not available')
        self.scene.invalidate()
        self.tk.session._views = {}
        # Record a new observation without incrementing native actions.
        self.tk.state.record(observation(self.tk.session), self.tk._status())
        frame = self._link(camera)
        return dict(camera=camera, frame_id=frame['frame'], shape=frame['shape'])

    def invoke(self, name, **args):
        begin = time.monotonic()
        try:
            if name == 'af10_state':
                return geo.read_state(self.scene, **args)
            if name == 'af10_capture':
                return self.capture(**args)
            if name == 'af10_capabilities':
                return self.capabilities()
            if name == 'metric6d_assets':
                return self.metric.assets(**args)
            if name in ('metric6d', 'mask_gripper'):
                self._link(args.get('camera', 'cam_right_wrist'))
                fn = self.metric.estimate if name == 'metric6d' else self.metric.mask_gripper
                return fn(self, **args)
            if name == 'af10_move_pose':
                return self.move_pose(**args)
            if name == 'insert_cable':
                return self.insert(**args)
            raise KeyError(name)
        finally:
            if name in ('metric6d_assets', 'metric6d', 'mask_gripper'):
                self.scene.log(dict(kind='timing', component='perception', tool=name,
                                    camera=args.get('camera'), duration_s=round(time.monotonic()-begin, 4)))

    def move_pose(self, base_pinch, arm='right', path='line'):
        from .tools import rl, rk, ARRIVE_M, ARRIVE_DEG, BLOCKED_M
        if arm != 'right' or path not in ('line', 'auto', 'joint'):
            raise ValueError('Expected the right arm and an existing web planner path')
        goal = geo.matrix(base_pinch)
        target = geo.to_web_tcp(self.scene.frame, goal)
        session = self.tk.arms[arm]
        session.check_cancelled()
        start = session.scene.joints()
        ways, taken, why, note = rl._plan(session, start, target, path)
        if why or not ways:
            return dict(reached=False, blocked=True, steps_used=0, ik_error=why or 'no plan')
        planned = session.scene.kin.fk(np.asarray(ways[-1], float))
        session.check_cancelled()
        try:
            result = self.scene.goto(arm, planned, None, dict(
                path=taken, planned_q=np.asarray(ways[-1]).tolist(), waypoints=len(ways)), len(ways))
        except Refused as exc:
            return dict(reached=False, blocked=True, steps_used=0, reason=str(exc))
        now = geo.read_state(self.scene, arm)
        actual = geo.matrix(now['base_pinch'])
        distance = float(np.linalg.norm(goal[:3, 3]-actual[:3, 3]))
        rotation = float(rk.rotation_error(actual[:3,:3], goal[:3,:3]))
        lag = np.linalg.norm(geo.to_web_tcp(self.scene.frame, actual)[:3,3]-planned[:3,3])
        blocked = bool(result['error'] or result['status'] != 'succeeded' or lag > BLOCKED_M)
        return dict(status=result['status'], reason=result.get('error'), note=note,
                    reached=bool(not blocked and distance <= ARRIVE_M and rotation <= ARRIVE_DEG),
                    blocked=blocked, base_pinch=now['base_pinch'], measured_position=now['measured_position'],
                    holding=now['holding'], error_mm=1000*distance, angle_error_deg=rotation,
                    path=taken, steps_used=len(ways))

    def insert(self, axis_base, front_gap_m, depth_m, arm='right'):
        if arm != 'right':
            raise ValueError('AF10 contact profile applies to the right arm')
        if not self.capabilities()['insert_cable']:
            return self._receipt(no_contact())
        axis = np.asarray(axis_base)
        if (axis.shape != (3,) or axis.dtype.kind not in 'fiu' or not np.isfinite(axis).all()
                or not np.isclose(np.linalg.norm(axis), 1., rtol=0., atol=1e-8)):
            raise ValueError('axis_base must be a unit vector into the inlet in the Duo base')
        if not all(type(d) in (int, float) and np.isfinite(d) and d > 0 for d in (front_gap_m, depth_m)):
            raise ValueError('The measured gap and intended depth are separate positive metre distances')
        args = dict(axis_base=axis.tolist(), front_gap_m=front_gap_m, depth_m=depth_m)
        self.tk.session.check_cancelled()
        try:
            record = self.scene.execute(arm, 'insert_cable', args, dict(
                contract=CONTACT_CONTRACT, axis_frame='duo_base', length_unit='m'), 1)
        except Refused as exc:
            return self._receipt(dict(status='refused', reason=str(exc), dispatched=None, steps_used=0))
        except Exception as exc:
            # No replay. Preserve the failed action's evidence if following observations also fail.
            self._receipt(dict(status='unknown', reason=type(exc).__name__, dispatched=None))
            raise
        payload = record.get('contact')
        status = record['status']
        outcome = dict(payload if isinstance(payload, dict) else {}, status=status,
                       console_status=status, plan_id=record.get('plan_id'), steps_used=1,
                       execution_error=record.get('error'))
        if not isinstance(payload, dict) or not payload:
            outcome.update(status='unknown', reason=record.get('error') or 'missing_contact_receipt')
        elif not payload.get('reason') or payload.get('stop_confirmed') is not True:
            outcome.update(status='unknown', reason=payload.get('reason') or 'incomplete_contact_receipt')
        return self._receipt(outcome)

    def _receipt(self, outcome):
        # Never turn a force/stall/position event into a physical judgement.
        outcome.setdefault('stop_confirmed', None)
        outcome.setdefault('holding', None)
        outcome['insertion_passed'] = None
        self.scene.log(dict(outcome, kind='af10_insert_receipt'))
        with (self.folder/'af10_contact.jsonl').open('a', encoding='utf8') as fp:
            print(json.dumps(outcome, ensure_ascii=False, allow_nan=False), file=fp)
        return outcome
