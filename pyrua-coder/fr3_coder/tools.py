"""RoboLab's tools on the station's two FR3 arms: what is behind the robot ``fr3_duo_real``.

A port of :mod:`pyrualean.hosts.robolab_tools`, function by function, as that module ports RoboDojo's, for two
arms (the coder API's ``"left"`` and ``"right"``; every motion names one arm and the other holds its joints).
The planning, refusals, near-miss rule, half-turn rule, results and perception are RoboLab's own, called
unchanged on one arm at a time (:class:`ArmSession` presents one arm as RoboLab's single-arm scene); what
differs is how a plan is driven:

* **move_pose**: RoboLab's ``_plan`` (host IK, the straight line every 2 cm / 8 degrees, the joint swing when
  ``auto`` needs it, the table check) decides whether and how the arm can go.  The plan's final pose is then
  sent as ONE motion to the station (console -> myfranka execution service), which checks it again (including
  the gap to the other arm along the path) and runs it as one joint motion along the line's IK; ``steps_used``
  is the plan's native actions.  ``blocked``: the robot stopped the motion (its collision reflex) or the grasp
  point ended more than 5 mm short of the plan.  The station's checks refusing a motion is an ``ik_error``
  (nothing moved).
* **grip**: one gripper command: closed, fully open, or (RoboLab's) open part way to ``opening`` (the Robotiq's
  position target for that reading).  ``holding``: the fingers stopped on something.
* **home**: RoboLab's lift (a grasp point lower than 0.235 m above the table first goes straight up by up to
  6 cm), then the arm back to the joints it started the episode with; ``"both"``: the left arm, then the right.
* **Perception**: RoboLab's ``segment`` / ``back_project`` / ``locate`` on the three cameras.  The head camera
  has no depth on this station: measuring with it says so (use a wrist camera).
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from pyrualean.harness import CANONICAL_TABLE_Z
from pyrualean.hosts import robodojo_kinematics as rk
from pyrualean.hosts import robolab_tools as rl
from pyrualean.hosts import robotwin_sight as sight
from pyrualean.hosts.libero_scene import world_map
from pyrualean.hosts.robodojo_native import Steps

from .bridge import Refused
from .scene import ARMS, CAMERAS, ArmView, Fr3Scene, Observation

GRIPPER_KIND = "Robotiq 2F-85 parallel two-finger"
GRIP_ZERO_M = 0.0
GRIP_SPAN_M = 0.085
GRIP_MAX_M = GRIP_ZERO_M + GRIP_SPAN_M
#: A move counts as reached / blocked as in RoboLab.
ARRIVE_M, ARRIVE_DEG, BLOCKED_M = rl.ARRIVE_M, rl.ARRIVE_DEG, rl.BLOCKED_M


class Session(rl.Session):
    """RoboLab's session on the real scene's three cameras; a camera without depth has an all-NaN world map."""

    def views(self) -> dict[str, dict[str, Any]]:
        if self._views_at != self.scene.steps or not self._views:
            self._views = {camera: self.scene.view(camera) for camera in CAMERAS}
            self._views_at = self.scene.steps
        return self._views

    def world(self, camera: str) -> np.ndarray:
        view = self.views()[camera]
        if "world" not in view:
            if "depth" in view:
                view["world"] = world_map(view)
            else:
                rows, cols = view["shape"][:2]
                view["world"] = np.full((rows, cols, 3), np.nan)
        return view["world"]


class ArmSession(rl.Session):
    """One arm as RoboLab's single-arm session: its scene is the arm's view, ``grip_command`` its own last
    gripper command; cancelling the episode cancels every arm."""

    def __init__(self, view: ArmView, main: Session) -> None:
        super().__init__(view, None)
        self.cancelled = main.cancelled


def _arm_error(arm: Any) -> str | None:
    if arm in ARMS:
        return None
    return f"arm must be one of {ARMS}, got {arm!r}"


def _refused(result: dict[str, Any], view: ArmView, why: str, xyz: Sequence[float], target: np.ndarray) -> dict[str, Any]:
    start = view.kin.fk(view.joints())
    now = rl._summary(start)
    result.update(
        final_xyz=now["xyz"],
        final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
        dist_to_target_m=round(float(np.linalg.norm(start[:3, 3] - np.asarray(xyz))), 4),
        orientation_error_deg=round(rk.rotation_error(start[:3, :3], target[:3, :3]), 1),
        reached=False,
        steps_used=0,
        ik_error=why,
    )
    return result


def move_pose(
    arms: dict[str, ArmSession],
    xyz: Sequence[float],
    arm: str = "right",
    gripper: float = 0,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    path: str = "auto",
) -> dict[str, Any]:
    """Move ``arm``'s grasp point to ``xyz`` with an orientation (degrees; None keeps the angle): the tool behind
    ``move_to`` (RoboLab's ``move_pose`` on that arm; the plan is driven as one station motion)."""

    error = _arm_error(arm)
    if error:
        return {"error": error}
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    try:
        xyz = [float(v) for v in xyz]
    except (TypeError, ValueError):
        return {"error": "xyz must be three numbers"}
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        return {"error": "xyz must be three finite numbers"}
    session = arms[arm]
    view: ArmView = session.scene
    kin = view.kin
    grip = rl._grip_value(gripper)
    q = view.joints()
    start = kin.fk(q)
    cur = rk.angles(start[:3, :3])
    want = tuple(float(v) if v is not None else c for v, c in zip((pitch, yaw, roll), cur, strict=True))
    target = rl._pose(xyz, want)
    flipped = rl._pose(xyz, (want[0], want[1], want[2] + 180.0))
    empty = rl._opening(session) >= rl.OPEN_FOR_HALF_TURN and grip != 1.0 and not (grip is None and session.grip_command > 0)
    options = []
    first_why: str | None = None
    for t in (target, flipped) if empty else (target,):
        ways, taken, why, note = rl._plan(session, q, t, path)
        if why is None:
            travel = float(np.sum(np.abs(np.asarray(ways[-1]) - q)))
            options.append((note is not None, travel, ways, taken, t, note))
        elif first_why is None or first_why.startswith("out of reach"):
            first_why = why
    result: dict[str, Any] = {
        "arm": arm,
        "target_xyz": [round(v, 4) for v in xyz],
        "target_angles": {"pitch": round(want[0], 1), "yaw": round(want[1], 1), "roll": round(want[2], 1)},
        "start_xyz": [round(float(v), 4) for v in start[:3, 3]],
        "steps_used": 0,
        "path": None,
    }
    if not options:
        if first_why and first_why.startswith("out of reach"):
            alts = rl._alternatives(session, q, xyz, want)
            first_why += (
                "; reachable instead: " + ", or ".join(alts)
                if alts
                else "; nothing close is reachable either: move the object or come from another side"
            )
        return _refused(result, view, first_why or "no plan", xyz, target)
    _near, _travel, ways, taken, goal, note = min(options, key=lambda o: (o[0], o[1]))
    result["path"] = taken
    if goal is flipped:
        half = (
            "took the pose turned half a turn about the pointing direction (the empty "
            "fingers are interchangeable): yaw / roll read 180 off"
        )
        note = f"{note}; {half}" if note else half
    if note:
        result["note"] = note
    planned = kin.fk(np.asarray(ways[-1], float))
    session.check_cancelled()
    rl._finger_target(session, grip)  # this arm's last gripper command (the half-turn rule reads it)
    try:
        done = view.scene.goto(arm, planned, grip, {"path": taken, "planned_q": [round(float(v), 5) for v in ways[-1]], "waypoints": len(ways)}, len(ways))
    except Refused as exc:
        return _refused(result, view, f"the station refused the motion, nothing moved: {exc}", xyz, target)
    q_now = view.joints()
    now_pose = kin.fk(q_now)
    now = rl._summary(now_pose)
    dist = float(np.linalg.norm(now_pose[:3, 3] - np.asarray(xyz)))
    turn = rk.rotation_error(now_pose[:3, :3], goal[:3, :3])
    result.update(
        final_xyz=now["xyz"],
        final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
        dist_to_target_m=round(dist, 4),
        orientation_error_deg=round(turn, 1),
        reached=bool(dist <= ARRIVE_M and turn <= ARRIVE_DEG),
        steps_used=len(ways),
        ik_error=None,
    )
    lag_m = float(np.linalg.norm(now_pose[:3, 3] - planned[:3, 3]))
    if done["error"] or lag_m > BLOCKED_M:
        result["blocked"] = "the arm stopped short of the planned pose: something is in the way"
    return result


def grip(arms: dict[str, ArmSession], arm: str = "right", gripper: float = 1, opening: float | None = None) -> dict[str, Any]:
    """Close (1) or open (-1) ``arm``'s gripper until the fingers stop; ``opening`` (0..1, with an open) opens
    part way (RoboLab's ``grip``)."""

    error = _arm_error(arm)
    if error:
        return {"error": error}
    command = rl._grip_value(gripper)
    if command is None:
        return {"error": "gripper must be 1 (close) or -1 (open)"}
    if opening is not None:
        try:
            opening = float(opening)
        except (TypeError, ValueError):
            return {"error": "opening must be a number between 0 and 1"}
        if command > 0 or not 0.0 < opening <= 1.0:
            return {"error": "opening is for an open command, between 0 (excluded) and 1"}
    session = arms[arm]
    view: ArmView = session.scene
    before = rl._opening(session)
    rl._finger_target(session, command)
    closing = command > 0
    session.check_cancelled()
    try:
        done = view.scene.grip(arm, closing, 1.0 if opening is None else opening)
    except Refused as exc:
        return {"error": f"the station refused the gripper command, nothing moved: {exc}"}
    measured = rl._opening(session)
    holding = bool(closing and (view.scene.object_held(arm) or measured > rl.HOLD_MIN_OPENING))
    width = GRIP_ZERO_M + GRIP_SPAN_M * measured if holding else 0.0
    status = view.scene.status()
    out: dict[str, Any] = {
        "arm": arm,
        "gripper": "closed" if closing else "open",
        "opening": round(measured, 3),
        "opening_before": round(before, 3),
        "holding": holding,
        "width_m": round(width, 4) if closing else None,
        "steps_used": 2,
        "status": {k: status[k] for k in ("step", "step_limit") if k in status},
    }
    if done["error"]:
        out["note"] = "the gripper command did not complete: " + done["error"]
    return out


def _home_one(session: ArmSession, arm: str) -> dict[str, Any]:
    view: ArmView = session.scene
    kin = view.kin
    q0 = np.asarray(view.start_joints, float)

    def error_of() -> float:
        return float(np.max(np.abs(view.joints() - q0)))

    steps = 0
    lifted: float | None = None
    note = None
    if error_of() > rl.HOME_TOL_RAD:
        q = view.joints()
        pose = kin.fk(q)
        if pose[2, 3] < CANONICAL_TABLE_Z + rl.HOME_LIFT_BELOW_TABLE:
            for dz in (rl.HOME_LIFT_M, rl.HOME_LIFT_M * 2 / 3, rl.HOME_LIFT_M / 3):
                up = pose.copy()
                up[2, 3] += dz
                ways, why = rl.line_path(session, q, up)
                if why is None:
                    session.check_cancelled()
                    view.scene.goto(arm, up, None, {"home_lift_m": dz}, len(ways))
                    steps += len(ways)
                    lifted = round(dz, 3)
                    break
        session.check_cancelled()
        done = view.scene.home(arm)
        steps += max(1, math.ceil(float(np.max(np.abs(view.joints() - q))) / rl.JOINT_STEP_RAD))
        if done["error"]:
            note = "the home motion did not complete: " + done["error"]
    return {"error": error_of(), "steps": steps, "lifted": lifted, "note": note}


def home(arms: dict[str, ArmSession], arm: str = "both") -> dict[str, Any]:
    """Back to the joints the episode started with: RoboLab's lift, then the station's home motion of each named
    arm (``"both"``: the left arm, then the right; the arm that is not moving holds its joints)."""

    if arm not in (*ARMS, "both"):
        return {"error": f"arm must be one of {(*ARMS, 'both')}, got {arm!r}"}
    which = ARMS if arm == "both" else (arm,)
    results = {}
    try:
        for name in which:
            results[name] = _home_one(arms[name], name)
    except Refused as exc:
        return {"error": f"the station refused the home motion: {exc}"}
    error = max(r["error"] for r in results.values())
    out: dict[str, Any] = {
        "arm": arm,
        "reached": error <= rl.HOME_TOL_RAD,
        "max_joint_error_rad": round(error, 4),
        "steps_used": sum(r["steps"] for r in results.values()),
    }
    lifted = {name: r["lifted"] for name, r in results.items() if r["lifted"]}
    if lifted:
        out["lifted_m"] = lifted
    notes = [f"{name}: {r['note']}" for name, r in results.items() if r["note"]]
    if notes:
        out["note"] = "; ".join(notes)
    return out


# -- perception: RoboLab's functions on the station's three cameras --------------------------------------


def _camera_error(camera: Any) -> str | None:
    if camera in CAMERAS:
        return None
    return f"camera must be one of {tuple(CAMERAS)}, got {camera!r}"


def _no_depth(session: Session, camera: str) -> bool:
    return camera in CAMERAS and "depth" not in session.views()[camera]


def _segmented(session: Session, text_prompt: Any, camera: str, min_score: float):
    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return None, {"error": "text_prompt must be a non-empty string"}
    error = _camera_error(camera)
    if error:
        return None, {"error": error}
    if session.sam3_client is None:
        return None, {"error": "sam3_client not configured"}
    color = session.views()[camera]["color"]
    return session.sam3_client.segment(color, text_prompt=text_prompt, min_score=float(min_score)), None


def segment(session: Session, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2) -> dict[str, Any]:
    """Segment an object by text in the current image of ``camera`` (SAM3): RoboLab's ``segment``."""

    res, error = _segmented(session, text_prompt, camera, min_score)
    if error is not None:
        return error
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    count = int(rows.size)
    return {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3) if res.score is not None else None,
        "box_px": [float(v) for v in res.box] if getattr(res, "box", None) is not None else None,
        "mask_shape": list(mask.shape),
        "mask_moments": [count, int(rows.sum()), int(cols.sum())],
        "centroid_rc": [int(rows.sum()) // count, int(cols.sum()) // count] if count else None,
    }


def back_project(session: Session, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows, through the depth image: RoboLab's ``back_project``."""

    error = _camera_error(camera)
    if error:
        return {"error": error}
    if _no_depth(session, camera):
        return {"error": f"{camera} has no depth image on this station: use a wrist camera"}
    view = session.views()[camera]
    depth = np.asarray(view["depth"])
    h, w = int(depth.shape[0]), int(depth.shape[1])
    row, col = int(row), int(col)
    if not (0 <= row < h and 0 <= col < w):
        return {"error": f"pixel out of range: row 0..{h - 1}, col 0..{w - 1}"}
    d = float(depth[row, col])
    if not math.isfinite(d) or d <= 0:
        return {"error": f"invalid depth at pixel: {d}"}
    xyz = session.world(camera)[row, col]
    return {"camera": camera, "pixel": [row, col], "depth_m": round(d, 4), "world_xyz": [round(float(v), 4) for v in xyz]}


def locate(session: Session, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2) -> dict[str, Any]:
    """Segment an object by text and measure it in 3D from the camera's depth: RoboLab's ``locate``."""

    res, error = _segmented(session, text_prompt, camera, min_score)
    if error is not None:
        return error
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    summary = sight.mask_summary(mask)
    out: dict[str, Any] = {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3),
        "area_px": summary["area_px"],
        "centroid_rc": summary["centroid_rc"],
    }
    if _no_depth(session, camera):
        out["geometry_error"] = f"{camera} has no depth image on this station: measure with a wrist camera ('cam_left_wrist' or 'cam_right_wrist')"
        return out
    view = session.views()[camera]
    eye = np.asarray(view["extrinsic_matrix"], dtype=float)[:3, 3]
    geo, info = sight.measure(mask, session.world(camera), CANONICAL_TABLE_Z, drop=session.robot_pixels(camera), eye=eye)
    if info.get("robot_px_fraction"):
        out["robot_px_fraction"] = round(float(info["robot_px_fraction"]), 3)
    if geo is None:
        out["geometry_error"] = info.get("error") or "too few points above the table (flat, far or hidden)"
        return out
    out.update(geo)
    if info.get("note"):
        out["measure_note"] = info["note"]
    return out


segment._readonly = True  # type: ignore[attr-defined]
back_project._readonly = True  # type: ignore[attr-defined]
locate._readonly = True  # type: ignore[attr-defined]


def raw_state(scene: Fr3Scene) -> dict[str, Any]:
    """Both arms' state under RoboDojo's names (RoboLab's ``raw_state`` per arm): the hand's pose (flange
    position, gripper-frame orientation, [x, y, z, w, x, y, z]), the grasp point, the opening, the joints."""

    out: dict[str, Any] = {}
    for arm in ARMS:
        kin, q = scene.kin[arm], scene.joints(arm)
        flange, tcp = kin.hand_pose(q), kin.fk(q)
        out[f"{arm}_ee_pose"] = [float(v) for v in flange[:3, 3]] + list(rk.quat_wxyz(flange[:3, :3]))
        out[f"{arm}_tcp_pos"] = [float(v) for v in tcp[:3, 3]]
        out[f"{arm}_ee_joint_state"] = [round(scene.opening(arm), 4)]
        out[f"{arm}_arm_joint_state"] = [float(v) for v in q]
    return out


def observation(session: Session) -> dict[str, Any]:
    return {"vision": session.views(), "state": raw_state(session.scene), "instruction": session.scene.task_language}


class Fr3Toolkit(rl.RobolabToolkit):
    """RoboLab's toolkit (step recording, envelopes, backend contract) over :class:`Fr3Scene`'s two arms."""

    PERCEPTION = ("locate", "segment", "back_project")

    def __init__(self, scene: Fr3Scene, sam3_client: Any, out_dir: Path) -> None:
        self.scene = scene
        self.session = Session(scene, sam3_client)
        self.arms = {arm: ArmSession(scene.views_arm[arm], self.session) for arm in ARMS}
        self.state = Steps(out_dir)
        self._lock = threading.Lock()
        self._actions_path = Path(out_dir) / self.ACTIONS_FILE
        self._logged = 0
        self._log_actions()
        self._tools: dict[str, Callable[..., dict[str, Any]]] = {
            "move_pose": partial(move_pose, self.arms),
            "grip": partial(grip, self.arms),
            "home": partial(home, self.arms),
            "locate": partial(locate, self.session),
            "back_project": partial(back_project, self.session),
            "segment": partial(segment, self.session),
        }
        self.state.record(observation(self.session), self._status())
        from .af10_tools import READS, WRITES, StationTools
        self.af10 = StationTools(self, out_dir)
        for name in (*READS, *WRITES):
            if name in self._tools:
                raise RuntimeError(f"Duplicate station tool {name!r}")
            self._tools[name] = partial(self.af10.invoke, name)
        self._af10_writes = WRITES

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        try:
            if name in rl.STATEFUL or name in self._af10_writes:  # RoboLab's execute_tool records the step with its single-arm observation
                return self._stateful(name, input_dict)
            return super().execute_tool(name, input_dict)
        except Observation as exc:
            return {"error": f"the station could not be read: {exc}"}
        finally:
            if name in self.PERCEPTION:  # the console's stage timing: perception (SAM3 + depth)
                prompt = (input_dict or {}).get("text_prompt")
                self.scene.log(dict(kind="timing", component="perception", tool=name, text_prompt=prompt if isinstance(prompt, str) else None, camera=(input_dict or {}).get("camera", "cam_head"), duration_s=round(time.monotonic() - t0, 4)))

    def _stateful(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        """RoboLab's stateful path, recording the step with both arms' observation."""

        kwargs = dict(input_dict or {})
        with self._lock:
            try:
                payload = self._tools[name](**kwargs)
            except rl.Cancelled:
                payload = {"interrupted": True, "code": "tool_cancelled"}
            except TypeError as exc:
                return {"error": f"{name}: {exc}"}
            self._log_actions()
            step = self.state.record(observation(self.session), self._status())
            return self._envelope(step, name, payload)


class Fr3Backend(rl.RobolabBackend):
    pass


__all__ = ["ARMS", "ArmSession", "Fr3Backend", "Fr3Toolkit", "GRIPPER_KIND", "GRIP_MAX_M", "GRIP_SPAN_M", "GRIP_ZERO_M", "Session", "grip", "home", "move_pose"]
