"""The host of the robot ``fr3_duo_real``: one live episode on the station's two FR3 arms.

The host interface of ``pyrualean.hosts.common`` (``Cell``, ``boot``, ``make_backend``, ``dump_card``), shaped as
RoboLab's (:mod:`pyrualean.hosts.robolab_dojo`) for two arms: the scene is the live station
(:mod:`fr3_coder.scene`), the tools RoboLab's driven through it per arm (:mod:`fr3_coder.tools`), SAM3 this
library's service (``--sam3-endpoint``).  The task card carries each arm's initial grasp point, angles and
opening, the native-action budget, the head camera's viewpoint, and the station (body, both bases, grippers,
three cameras, reach) in the canonical frame.

The episode starts wherever the arms are; ``home()`` returns to those poses.  An observation run never moves.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pyrualean.prompt import TaskCard

ROBOT = "fr3_duo_real"
SUITE = "fr3_live"
TIP_KEEP_M = 0.002
JOINT_KEEP_M = 0.015
#: A native action turns a joint by at most about this much: RoboLab's joint step (the station
#: drives a plan as one motion, at its own speed limit).
ACTION_STEP_RAD = 0.15
#: The episode's native-action budget (a motion call spends one per planned waypoint).
DEFAULT_NATIVE_BUDGET = 600
BODY = "two real Franka Research 3 arms (Franka Robotics), each with a Robotiq 2F-85 gripper, at a table"


@dataclass(frozen=True)
class Cell:
    """One live task: the operator's instruction."""

    task: str
    seed: int = 0
    max_episode_steps: int | None = None
    suite: str = SUITE
    instruction: str = ""
    cuda_device: int | None = field(default=None, compare=False)

    @property
    def tag(self) -> str:
        return self.task


def add_cell_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", default="live", help="a name for the task")
    parser.add_argument("--instruction", required=True, help="the task instruction")


def add_boot_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sam3-endpoint", default=os.environ.get("PYRUALEAN_SAM3_ENDPOINT", "127.0.0.1:8455"))
    parser.add_argument("--bridge-url", default=os.environ.get("FR3_BRIDGE_URL"))
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--cert-file", type=Path, required=True)


def cell_from_args(args: argparse.Namespace) -> Cell:
    steps = getattr(args, "max_episode_steps", None)
    return Cell(task=str(args.task), instruction=str(args.instruction), max_episode_steps=None if steps is None else int(steps))


def boot_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "sam3_endpoint": args.sam3_endpoint,
        "bridge_url": args.bridge_url,
        "token_file": str(args.token_file),
        "cert_file": str(args.cert_file),
    }


def boot(
    cell: Cell,
    out_dir: Path,
    *,
    sam3_endpoint: str | None = None,
    bridge_url: str | None = None,
    token_file: str,
    cert_file: str,
    **ignored: Any,
) -> tuple[Any, list[Any]]:
    """The live scene and the toolkit; returns ``(toolkit, daemons)`` (no daemons)."""

    del ignored
    # The active station owns its address. The Console launcher passes it in boot_options.
    bridge_url = bridge_url or os.environ.get("FR3_BRIDGE_URL")
    if not bridge_url:
        raise ValueError("Provide the station bridge via --bridge-url or FR3_BRIDGE_URL")
    from pyrualean.hosts.libero_dojo import sam3_client

    from .bridge import Bridge, Console
    from .scene import Fr3Scene
    from .tools import Fr3Toolkit

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events = out_dir / "station_events.jsonl"

    def log(entry: dict[str, Any]) -> None:
        with events.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(entry, t=time.time()), default=str) + "\n")

    bridge = Bridge(bridge_url, Path(token_file), Path(cert_file))
    console = Console() if Console.enabled() else None
    scene = Fr3Scene(bridge, cell.instruction, limit=cell.max_episode_steps or DEFAULT_NATIVE_BUDGET, console=console, log=log)
    toolkit = Fr3Toolkit(scene, sam3_client(sam3_endpoint, None), out_dir)
    return toolkit, []


def make_backend(toolkit: Any) -> Any:
    from .tools import Fr3Backend

    return Fr3Backend(toolkit)


# -- the station: the embodiment block's numbers ------------------------------------------------


def station_of(toolkit: Any) -> Any:
    """The station of this scene (:class:`pyrualean.harness.Station`), canonical frame."""

    from pyrualean.harness import CANONICAL_TABLE_Z, Camera, Station, field_of_view, left_on_left
    from pyrualean.hosts.libero_dojo import compute_reach

    from . import tools
    from .scene import ARMS, CAMERAS, WRIST_DEPTH_NEAR_M

    scene = toolkit.scene
    record = toolkit.state.records[0]
    cameras = []
    for name in CAMERAS:
        meta = (record.get("cameras") or {}).get(name) or {}
        shape = meta.get("shape") or [0, 0, 3]
        rows, cols = int(shape[0]), int(shape[1])
        fixed = name == "cam_head"
        depth = bool(meta.get("has_depth", False))
        cameras.append(
            Camera(
                name,
                "fixed" if fixed else f"{name.split('_')[1]} wrist",
                rows,
                cols,
                field_of_view(meta.get("intrinsic_matrix"), rows, cols),
                depth,
                WRIST_DEPTH_NEAR_M if depth and not fixed else None,
                left_on_left(meta.get("extrinsic_matrix")) if fixed else None,
            )
        )
    tcp_offset, tip_offset = scene.offsets()
    return Station(
        body=BODY,
        arms=ARMS,
        joints=7,
        action_step_rad=ACTION_STEP_RAD,
        bases={arm: tuple(round(float(v), 4) for v in scene.frame.base_c[arm]) for arm in ARMS},  # type: ignore[misc]
        table_top_z=CANONICAL_TABLE_Z,
        gripper_kind=tools.GRIPPER_KIND,
        grip_zero_m=round(tools.GRIP_ZERO_M, 4),
        grip_span_m=round(tools.GRIP_SPAN_M, 4),
        grip_max_m=round(tools.GRIP_MAX_M, 4),
        cameras=tuple(cameras),
        tip_keep_m=TIP_KEEP_M,
        # the harness's reach table is the right arm's ("straight ahead of an arm's base")
        reach=compute_reach(scene.views_arm["right"]),
        joint_keep_m=JOINT_KEEP_M,
        # the operator judges the scene when the policy calls finish
        judging="sim",
        tcp_offset_m=round(tcp_offset, 4),
        tip_offset_m=round(tip_offset, 4),
        control=None,
    )


def _fmt(values: Any) -> str:
    return "[" + ", ".join(f"{float(v):.3f}" for v in values) + "]"


def dump_card(toolkit: Any, cell: Cell, out_dir: Path) -> TaskCard:
    """Write ``card.json`` plus the step-0 images and return the card (each arm's starting facts, the
    native-action budget, the station)."""

    from pyrualean.hosts.robolab_dojo import _head_viewpoint_fact
    from pyrualean.robodojo import _arm_state

    from .scene import ARMS, CAMERAS

    record = toolkit.state.records[0]
    raw = record["state"]
    card_dir = Path(out_dir) / "card"
    card_dir.mkdir(exist_ok=True)
    images: dict[str, str] = {}
    for camera in CAMERAS:
        source = toolkit.state.artifact_path(f"{camera}.png", step=0)
        if source.is_file():
            target = card_dir / f"{camera}.png"
            shutil.copyfile(source, target)
            images[camera] = str(target)
    facts: dict[str, Any] = {}
    for arm in ARMS:
        start = _arm_state(raw, arm)
        tcp = raw.get(f"{arm}_tcp_pos") or list(start.tcp_pos)
        opening = float((raw.get(f"{arm}_ee_joint_state") or [1.0])[0])
        facts[f"{arm} arm initial grasp point [x, y, z]"] = f"{_fmt(tcp)} m"
        facts[f"{arm} gripper initial pitch / yaw / roll"] = f"{round(start.pitch)} / {round(start.yaw)} / {round(start.roll)} deg"
        facts[f"{arm} gripper opening"] = f"{opening:.2f} (1 = open, 0 = closed)"
    head_meta = (record.get("cameras") or {}).get("cam_head") or {}
    viewpoint = _head_viewpoint_fact(head_meta.get("extrinsic_matrix"))
    if viewpoint:
        facts["head camera viewpoint"] = viewpoint
    budget = int(toolkit.scene.limit)
    facts["native action budget"] = f"{budget} (a motion call spends one or more)"
    if hasattr(toolkit, 'af10'):
        facts["F10 optional station tools"] = toolkit.af10.help()
    card = TaskCard(
        suite=cell.suite,
        task=cell.task,
        seed=cell.seed,
        task_language=record["instruction"],
        object_names=[],
        images=images,
        max_env_steps=budget,
        robot=ROBOT,
        facts=facts,
        station=station_of(toolkit).to_json(),
    )
    (Path(out_dir) / "card.json").write_text(card.to_json() + "\n", encoding="utf-8")
    return card


__all__ = [
    "BODY",
    "Cell",
    "ROBOT",
    "SUITE",
    "add_boot_args",
    "add_cell_args",
    "boot",
    "boot_options",
    "cell_from_args",
    "dump_card",
    "make_backend",
    "station_of",
]
