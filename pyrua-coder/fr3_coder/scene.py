"""The station's two FR3 arms as a PyRUA scene: what :mod:`pyrualean.hosts.robolab_tools` reads from
``RobolabScene`` (joints, opening, kinematics, camera views, the robot's pixels, the step count), per arm,
from the station's live services instead of a simulator.

State and pictures come from the read-only bridge on myfranka (head, right wrist and left wrist cameras; both
arms; the right gripper as ``gripper``, the left one as ``grippers.left``); a motion is one proposal to the
console's autonomous endpoint, which has the myfranka execution service check and run it (the same path,
limits and operator heartbeat as a Fast-RUA autonomous job; left-arm motions are PyRUA-Coder's only).  A run
without that endpoint (the console's observation mode) never moves: every motion is refused.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from pyrualean.hosts.robolab_scene import ARM_RADIUS_M, GRIPPER_RADIUS_M, _segment_distance

from .bridge import Bridge, Console, Refused, proposal
from .frames import ARMS, CV_TO_GL, Fr3Frame, rigid

CAMERAS = {"cam_head": "head", "cam_left_wrist": "left_wrist", "cam_right_wrist": "right_wrist"}
#: Robotiq 2F-85 position registers of the station (task-commissioning.json ``gripper``).
GRIP_OPEN_REGISTER = 3
GRIP_CLOSED_REGISTER = 228
#: Robotiq object status 2: the fingers stopped on an object while closing.
OBJECT_STOPPED_CLOSING = 2
#: The right gripper's RS-485 link goes silent for 10-30 s after its motor starts: wait it out.
GRIPPER_LINK_WAIT_S = 45.0
#: How far the robot side pulls a closing target back (task-commissioning.json tcp.pad_advance_m).
PAD_ADVANCE_M = 0.0136
#: D405 depth: the nearest distance it measures (Intel's minimum Z at 640 x 360).
WRIST_DEPTH_NEAR_M = 0.07
#: The left arm's measured base and wrist camera (a copy of myfranka's config/left-arm-calibration.json; the
#: robot side refuses a left motion planned with a different file).
LEFT_CALIBRATION = Path(os.environ.get("FR3_LEFT_CALIBRATION", str(Path(__file__).resolve().parents[1] / "left-arm-calibration.json")))


class Observation(RuntimeError):
    """A read of the station failed (bridge, cameras, robot state)."""


class ArmView:
    """One arm of the scene, as RobolabScene presents its single arm to RoboLab's planning helpers."""

    def __init__(self, scene: Fr3Scene, arm: str) -> None:
        self.scene, self.arm = scene, arm

    @property
    def kin(self) -> Any:
        return self.scene.kin[self.arm]

    @property
    def start_joints(self) -> np.ndarray:
        return self.scene.start_joints[self.arm]

    @property
    def frame(self) -> Any:  # compute_reach reads frame.base_c
        class _F:
            base_c = self.scene.frame.base_c[self.arm]

        return _F

    def joints(self) -> np.ndarray:
        return self.scene.joints(self.arm)

    def opening(self) -> float:
        return self.scene.opening(self.arm)

    def over(self) -> bool:
        return self.scene.over()


class Fr3Scene:
    """One live episode on both arms (module docstring)."""

    def __init__(self, bridge: Bridge, instruction: str, *, limit: int, console: Console | None, log: Callable[[dict[str, Any]], None]) -> None:
        self.bridge = bridge
        self.console = console
        self.log = log
        self.task_language = instruction
        status, _ = bridge.call("status")
        self.task = status["task"]
        self.af10_features = status.get("af10_features") or {}
        self.hashes = (status["profile_sha256"], status["task_config_sha256"])
        raw = LEFT_CALIBRATION.read_bytes()
        calibration = json.loads(raw)
        self.left_calibration_sha256 = hashlib.sha256(raw).hexdigest()
        self.left_flange_t_camera = rigid(calibration["T_leftflange_leftwristcamera"])
        self.frame = Fr3Frame(self.task, calibration["T_rightbase_leftbase"])
        self.limit = int(limit)
        self.steps = 0
        self.actions: list[list[float]] = []
        self.solved = False
        self.first_solved_step: int | None = None
        self.concluded = False
        self.motions = 0
        self._snap: tuple[float, dict[str, Any]] | None = None
        self._views: dict[str, dict[str, Any]] | None = None
        self.kin: dict[str, Any] = {}
        self.start_joints: dict[str, np.ndarray] = {}
        for arm in ARMS:
            q0 = self.joints(arm)
            self.frame.choose_flip(arm, q0)
            self.kin[arm] = self.frame.kinematics(arm)
            self.start_joints[arm] = q0.copy()
        self.views_arm = {arm: ArmView(self, arm) for arm in ARMS}
        self.open_gap = 0.085  # 2F-85 nominal stroke (unmeasured on this station)

    # -- the robot's state -------------------------------------------------------------------------

    def snapshot(self, *, fresh: bool = False) -> dict[str, Any]:
        """The bridge's state; reads within 0.3 s share one round trip, a motion invalidates it."""

        if not fresh and self._snap and time.monotonic() - self._snap[0] < 0.3:
            return self._snap[1]
        t0 = time.monotonic()
        while True:
            t1 = time.monotonic()
            try:
                r, _ = self.bridge.call("snapshot")
            except Exception as exc:
                raise Observation(f"robot state unavailable: {exc}") from exc
            finally:  # the console's stage timing: communication (Fast-RUA adapter's component names)
                self.log(dict(kind="timing", component="live_state_rpc", duration_s=round(time.monotonic() - t1, 4)))
            if not r["gripper"].get("unavailable") or time.monotonic() - t0 > GRIPPER_LINK_WAIT_S:
                break
            time.sleep(0.5)
        for arm in ARMS:
            state = r["arms"][arm]
            if state["current_errors"] != "[]":
                raise Observation(f"the {arm} arm reports errors: {state['current_errors']}")
        self._snap = (time.monotonic(), r)
        return r

    def invalidate(self) -> None:
        self._snap = None
        self._views = None

    def joints(self, arm: str) -> np.ndarray:
        return np.asarray(self.snapshot()["arms"][arm]["q"], dtype=float)

    def gripper(self, arm: str) -> dict[str, Any]:
        snap = self.snapshot()
        g = snap["gripper"] if arm == "right" else (snap.get("grippers") or {}).get("left") or {"unavailable": True, "error": "no left gripper state"}
        if g.get("unavailable"):
            raise Observation(f"the {arm} gripper is not responding ({g.get('error')})")
        return g

    def opening(self, arm: str) -> float:
        """1.0 fully open, 0.0 closed on nothing (from the Robotiq position register)."""

        pos = float(self.gripper(arm)["position"])
        span = GRIP_CLOSED_REGISTER - GRIP_OPEN_REGISTER
        return float(min(1.0, max(0.0, (GRIP_CLOSED_REGISTER - pos) / span)))

    def object_held(self, arm: str) -> bool:
        return int(self.gripper(arm).get("obj_status", 0)) == OBJECT_STOPPED_CLOSING

    def offsets(self) -> tuple[float, float]:
        tcp = float(np.linalg.norm(self.frame.flange_t_tcp[:3, 3]))
        return tcp, tcp + 0.02

    def status(self) -> dict[str, Any]:
        return {"step": self.steps, "step_limit": self.limit, "over": self.over()}

    def over(self) -> bool:
        return self.concluded or self.steps >= self.limit

    def conclude(self) -> bool:
        # no evaluator on the real station: the operator judges the scene; nothing is solved here
        self.concluded = True
        return self.solved

    def close(self) -> None:
        self.concluded = True

    # -- the cameras --------------------------------------------------------------------------------

    def capture(self) -> dict[str, dict[str, Any]]:
        """The three cameras now (canonical poses); cached until the next motion."""

        if self._views is not None:
            return self._views
        t0 = time.monotonic()
        try:
            # native frames, as PyRUA's Franka + Robotiq station (RoboLab) has them: head 1280 x 720; the wrists' D405
            # streams are 640 x 480 (the 640 x 360 the station's other users get is resized and squeezed)
            r, arrays = self.bridge.capture(roles=list(CAMERAS.values()), native=True)
        except Exception as exc:
            raise Observation(f"cameras unavailable: {exc}") from exc
        finally:
            self.log(dict(kind="timing", component="live_camera_rpc", duration_s=round(time.monotonic() - t0, 4)))
        arms = self.snapshot(fresh=True)["arms"]
        views: dict[str, dict[str, Any]] = {}
        for camera, role in CAMERAS.items():
            meta = next(f for f in r["manifest"]["cameras"] if f["role"] == role)
            rgb = arrays[role + "_rgb"]
            rows, cols = rgb.shape[:2]
            depth_key = role + "_depth"
            has_depth = depth_key in arrays and bool(r["task"]["gates"].get("wrist_depth" if role != "head" else "head_depth"))
            depth = arrays[depth_key].astype(np.float64) if has_depth else np.full((rows, cols), np.nan)
            if role == "head":
                pose = self.frame.head_pose(meta["selected_extrinsic"]["T_parent_camera"])
            elif role == "left_wrist":
                # the left hand-eye measured on 2026-12-14 (the bridge's preview uses the older one)
                o_t_f = self.frame.flange_base(arms["left"])
                pose = self.frame.wrist_pose("left", o_t_f @ self.left_flange_t_camera)
            else:
                preview = meta.get("wrist_pose_preview") or {}
                if preview.get("available"):
                    pose = self.frame.canon_t_base["right"] @ rigid(preview["T_base_camera"]) @ CV_TO_GL
                else:
                    o_t_f = self.frame.flange_base(arms["right"])
                    pose = self.frame.wrist_pose("right", o_t_f @ rigid(meta["selected_extrinsic"]["T_parent_camera"]))
            views[camera] = {
                "color": np.ascontiguousarray(rgb),
                "depth": np.ascontiguousarray(depth),
                "has_depth": has_depth,
                "intrinsic_matrix": np.asarray(arrays[role + "_K"], dtype=float).tolist(),
                "extrinsic_matrix": pose.tolist(),
                "shape": [int(rows), int(cols), 3],
                "serial": meta.get("serial"),
                "timestamp_ns": meta.get("timestamp_ns"),
            }
        self.log(dict(kind="coder_capture", source_run=r.get("source_run"), bridge_elapsed_s=r.get("bridge_elapsed_s")))
        self._views = views
        return views

    def view(self, camera: str) -> dict[str, Any]:
        view = dict(self.capture()[camera])
        if not view.pop("has_depth"):
            view.pop("depth")
        view.pop("serial", None)
        view.pop("timestamp_ns", None)
        return view

    def robot_pixels(self, camera: str, world: np.ndarray) -> np.ndarray:
        """Pixels whose world point lies on either arm or gripper (RobolabScene's rule, for both arms)."""

        del camera
        flat = world.reshape(-1, 3)
        ok = np.all(np.isfinite(flat), axis=1)
        hit = np.zeros(len(flat), dtype=bool)
        pts = flat[ok]
        near = np.zeros(len(pts), dtype=bool)
        for arm in ARMS:
            kin, q = self.kin[arm], self.joints(arm)
            links = [kin.base[:3, 3]] + [t[:3, 3] for t in kin.frames(q)]
            tcp = kin.fk(q)
            hand = kin.hand_pose(q)[:3, 3]
            pads = [tcp[:3, 3] + s * tcp[:3, 1] * 0.0425 for s in (1.0, -1.0)]
            for a, b in zip(links[:-1], links[1:], strict=True):
                near |= _segment_distance(pts, a, b) < ARM_RADIUS_M
            near |= _segment_distance(pts, links[-1], hand) < ARM_RADIUS_M
            near |= _segment_distance(pts, hand, (pads[0] + pads[1]) / 2.0) < GRIPPER_RADIUS_M
            for pad in pads:
                near |= _segment_distance(pts, hand, pad) < GRIPPER_RADIUS_M
        hit[ok] = near
        return hit.reshape(world.shape[:2])

    # -- motions ------------------------------------------------------------------------------------

    def tcp_task_now(self, arm: str) -> np.ndarray:
        return self.frame.tcp_task_from_flange(arm, self.frame.flange_base(self.snapshot()["arms"][arm]))

    def execute(self, arm: str, action: str, arguments: dict[str, Any], plan: dict[str, Any], native_actions: int) -> dict[str, Any]:
        """Run one motion of ``arm`` through the console; returns ``{"status", "error"}``.

        Raises :class:`Refused` when nothing moved (observation mode, a console limit, the robot side's
        checks).  ``native_actions`` is what the plan spends of the native-action budget."""

        if self.console is None:
            raise Refused("this run is observation-only: the operator has not enabled motion, nothing moved")
        if self.over():
            raise Refused("the native-action budget is spent")
        snap = self.snapshot(fresh=True)
        state = snap["arms"][arm]
        prop = proposal(
            action,
            dict(arguments, arm=arm),
            start_q=state["q"],
            start_tcp=self.tcp_task_now(arm),
            hashes=self.hashes,
            plan=dict(plan, native_actions=int(native_actions)),
            extra={"left_calibration_sha256": self.left_calibration_sha256} if arm == "left" else None,
        )
        self.invalidate()
        try:
            record = self.console.execute(prop, self.log)
        finally:
            self.invalidate()
        status = record.get("status")
        if status == "blocked":
            raise Refused(str(record.get("error") or "the robot side's checks refused the motion"))
        if status == "rejected":
            raise Refused("the operator rejected the motion")
        self.motions += 1
        self.steps = min(self.limit, self.steps + max(1, int(native_actions)))
        self.actions.append([float(v) for v in state["q"]])
        summary = (record.get("execution") or {}).get("summary") or {}
        error = None if status == "succeeded" else f"{status}: {summary.get('error') or record.get('reason') or 'unknown'}"
        for attempt in range(10):  # the arm may need a moment to read Idle after an aborted motion
            try:
                self.snapshot(fresh=True)
                break
            except Observation:
                if attempt == 9:
                    raise
                time.sleep(0.5)
        if action == "insert_cable":
            return {"status": status, "error": error, "plan_id": record.get("plan_id"),
                    "contact": summary.get("contact")}
        return {"status": status, "error": error, "plan_id": record.get("plan_id")}

    def _closure_compensated(self, arm: str, pose_task: np.ndarray, closing: bool) -> np.ndarray:
        """The robot side pulls a target that closes the gripper back by the pad advance along the pointing
        axis (Fast-RUA's closure compensation; the left arm's plans follow the same rule), so the hand rises
        before it grasps.  PyRUA's grasp point is where the model wants the pads to close: send the target that
        much further along the pointing axis, so the pull-back lands exactly on it.  The robot side applies it
        only when the close is a change."""

        if not closing:
            return pose_task
        requested_open = 1 - float(self.gripper(arm)["position_requested"]) / 255
        if requested_open <= 0.02:  # already commanded closed: no compensation on the robot side
            return pose_task
        out = np.array(pose_task, dtype=float)
        out[:3, 3] += PAD_ADVANCE_M * out[:3, 0]
        return out

    def goto(self, arm: str, grasp_canon: np.ndarray, grip: float | None, plan: dict[str, Any], native_actions: int) -> dict[str, Any]:
        """``arm``'s grasp point to a canonical pose (PyRUA's gripper frame) in one checked motion; ``grip``
        1 closes, -1 opens on the way (None: unchanged)."""

        closing = grip is not None and grip > 0
        args: dict[str, Any] = {"pose": self._closure_compensated(arm, self.frame.tcp_task(arm, grasp_canon), closing), "grip": None, "speed": None}
        if grip is not None:
            args["grip"] = 0 if closing else 1  # the robot side: opening 1 open, 0 closed
        return self.execute(arm, "goto", args, plan, native_actions)

    def grip(self, arm: str, close: bool, opening: float = 1.0) -> dict[str, Any]:
        if close:  # close in place: a zero-length goto whose target cancels the robot side's pull-back
            pose = self._closure_compensated(arm, self.tcp_task_now(arm), True)
            return self.execute(arm, "goto", {"pose": pose, "grip": 0, "speed": None}, {"gripper": "close", "in_place": True}, 2)
        if opening < 1.0:  # part way: the robot side sets the Robotiq's position target for that reading
            return self.execute(arm, "gripper", {"opening": round(float(opening), 4)}, {"gripper": "open", "opening": opening}, 2)
        return self.execute(arm, "gripper", {"opening": 1}, {"gripper": "open"}, 2)

    def home(self, arm: str) -> dict[str, Any]:
        """``arm`` back to the episode's start joints: the station's joint-space home motion when the episode
        started there, else one checked motion to the start pose."""

        home_q = configured_home(arm)
        if home_q is not None and float(np.max(np.abs(np.asarray(self.start_joints[arm]) - home_q))) <= 0.01:
            return self.execute(arm, "home", {"target": "home_joints", "source": "robot config/platform.json"}, {"home": "home_joints"}, 1)
        start = self.kin[arm].fk(self.start_joints[arm])
        return self.goto(arm, start, None, {"home": "start_pose"}, 1)


def configured_home(arm: str) -> np.ndarray | None:
    """The station's home joints (platform.json next to this package, or $FR3_PLATFORM_JSON)."""

    path = Path(os.environ.get("FR3_PLATFORM_JSON", str(Path(__file__).resolve().parents[1] / "platform.json")))
    try:
        return np.asarray(json.loads(path.read_text())["arms"][arm]["home_joints"], dtype=float)
    except (OSError, ValueError, KeyError):
        return None


__all__ = ["ARMS", "ArmView", "CAMERAS", "Fr3Scene", "Observation", "Refused", "WRIST_DEPTH_NEAR_M"]
