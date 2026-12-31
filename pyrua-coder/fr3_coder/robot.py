"""The station's two real FR3 arms with the coder API: the robot ``fr3_duo_real``.

RoboTwin's pattern (:class:`pyrualean.robotwin_xpl.RobotwinXplRobot`): the coder API itself
(:class:`pyrualean.robodojo.RobodojoRobot`), field for field, both arms ``"left"`` and ``"right"``, the cameras
``cam_head``, ``cam_left_wrist`` and ``cam_right_wrist``.  The prompt is every station's up to the task card;
the host is :mod:`fr3_coder.host`.  Each arm's grasp point is the host's own ``<arm>_tcp_pos`` (as LIBERO's and
RoboLab's single-arm class read it), not RoboDojo's ARX offset applied to the hand.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pyrualean import robodojo as _dojo
from pyrualean.robodojo import ArmState, RobodojoRobot, _arm_state, _scalar, _sequence
from pyrualean.robots import RobotAdapter

NAME = "fr3_duo_real"


def _arm(raw: dict[str, Any], name: str) -> ArmState:
    base = _arm_state(raw, name)
    tcp = _sequence(raw.get(f"{name}_tcp_pos"))
    return ArmState(
        tcp_pos=tcp if len(tcp) == 3 else base.tcp_pos,  # type: ignore[arg-type]
        pitch=base.pitch,
        yaw=base.yaw,
        roll=base.roll,
        eef_pos=base.eef_pos,
        eef_quat=base.eef_quat,
        gripper=_scalar(raw.get(f"{name}_ee_joint_state")),
        joints=base.joints,
    )


class Fr3DuoRobot(RobodojoRobot):
    __doc__ = RobodojoRobot.__doc__

    NAME: ClassVar[str] = NAME

    def __init__(self, backend, *, ledger=None):
        from .af10_tools import AgenticTools
        super().__init__(backend, ledger=ledger)
        self.agentic = AgenticTools(self)

    @property
    def done(self) -> bool:
        """Absent (not in the API reference): there is no success flag to read."""
        raise AttributeError(
            "there is no robo.done: the operator judges the scene when you call finish; until then judge "
            "progress from the images and the robot state"
        )

    def _reported_success(self) -> bool:
        # host-facing only (the verdict of play.py, the runtime): no result carries it
        return bool(self._backend.solved())

    def _state_from_envelope(self, envelope: dict[str, Any]) -> _dojo.State:
        summary = envelope.get("state") or {}
        raw = summary.get("state") or {}
        return _dojo.State(
            step=int(envelope.get("step", -1)),
            task=str(envelope.get("task_language") or summary.get("instruction") or ""),
            left=_arm(raw, "left"),
            right=_arm(raw, "right"),
            truncated=bool(envelope.get("truncated") or envelope.get("terminated")),
        )


ADAPTER = RobotAdapter(name=NAME, robot_cls=Fr3DuoRobot, host="fr3_coder.host")


def register() -> None:
    """Make ``fr3_duo_real`` one of :data:`pyrualean.robots.ROBOTS` (``get_adapter`` imports
    ``pyrualean.<name>``), without changing the library's files."""

    import sys

    import pyrualean.robots as robots

    sys.modules.setdefault(f"pyrualean.{NAME}", sys.modules[__name__])
    if NAME not in robots.ROBOTS:
        robots.ROBOTS = (*robots.ROBOTS, NAME)


__all__ = ["ADAPTER", "Fr3DuoRobot", "NAME", "register"]
