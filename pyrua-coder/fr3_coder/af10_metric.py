"""Stateless Metric6D inference for a single cached AF10 RGB frame. No device access."""

from __future__ import annotations

import hashlib
import io
import json
import uuid

import httpx
import numpy as np
from PIL import Image

ENDPOINT = "http://metric6d.local"  # exclusively over a Unix socket, never resolves DNS
TIMEOUT_S = 120.0
GRIPPER_KIND = "right_wrist_gripper_v1"
GRIPPER_BOX = (302, 342, 588, 480)  # half-open xyxy in the 848x480 right wrist RGB
REQUIRED_USE = """
Metric6D is enabled. In your first Python cell, set a = robo.agentic and call a.metric6d_assets()
to find matching task objects. Print the relevant names, exact IDs and item.get("asset_frame").
Read each model's own axis definitions before interpreting its pose. For each matching target,
you MUST call a.metric6d(asset_id, camera=camera) on a current view before choosing a grasp or alignment,
even if SAM3 already found it. Listing assets, masking and back-projection do not count as pose estimation.
Save the result as p. Print the asset ID, p["status"], p["pose_valid"] and p.get("asset_frame").
If there is no matching asset or the service is unavailable, report why and use other perception tools.
Never invent an ID or pose."""
TOOL_HELP = """

## Metric6D pose estimation (read-only)
robo.agentic.metric6d_assets(q='', page=1, page_size=48) returns a dict with items (id, name,
mesh_sha256, prompts, optional asset_frame) and total. Empty query lists ready models.
Optional extents_mm are dimensions in mm.
Use the matching item's exact id from a.metric6d_assets() as asset_id.
robo.agentic.metric6d(asset_id, camera='cam_right_wrist') estimates one asset on this step's
cached RGB image. The initial wrist frame is cached. robo.agentic.capture(camera) refreshes it,
including after motion. Result is a dict with status, pose_valid, frame_id and optional score, score_kind,
bbox_xyxy (pixels). When pose_valid is True, T_cam_asset, T_base_asset and T_world_asset are
4x4 lists mapping asset coordinates into OpenCV camera, Duo base and Coder world respectively.
Translations are metres. These describe the mesh origin and axes. No grasp point is implied.
When pose_valid is False the transforms are None and reason describes the outcome.
Optional per-call keywords are prompts (1-4 short object descriptions), sam3_threshold (default 0.18)
and pose_threshold (default 0.30). Omitted values use the first two asset prompts and the default
thresholds on every call. A supplied prompt list replaces the asset phrases for this call only.
For a retry use p = a.metric6d(asset_id, camera=camera, prompts=[short_visual_description]).
Check effective_options, failure_stage and any sam3_score, dinov3_score, proposal_score and score
(best_score on rejection). If proposals are missing, try a descriptive prompt. Do not lower a pose
threshold just to get a pass. Scores are not calibrated probabilities.
Choose the clearest available view. Use a pose only when p["status"] == "ok" and p["pose_valid"] is True.
An asset_frame describes a model even when its pose is rejected. It cannot establish a scene pose.
After the target moves, capture a new frame and estimate again for the next pose-dependent decision.
Discard invalid and stale transforms. If estimation fails, report the reason and use the retry guidance below.
For a valid pose p, use its rotation as well as its position. Set asset_frame = p.get("asset_frame").
If missing, use item.get("asset_frame") only for the same asset ID and mesh_sha256.
Its origin, handedness and x, y, z describe that model's local frame. The axes rotate with the object.
If no definition is available, use visible features and possible symmetries to infer directions.
Never borrow another model's axis meanings or reuse assumptions from an older mesh.
For robo.move_to, the columns of np.asarray(p["T_world_asset"])[:3, :3] give object +X, +Y, +Z
in Coder world, in that order. For a.move_pose use T_base_asset in the Duo base. T_cam_asset
uses the camera frame. Use these columns directly without reordering. For the opposite direction
negate the corresponding column. Derive gripper orientation separately from the asset orientation.
If asset_frame includes face_center_m, it is a point in local metres. With T = np.asarray(p["T_world_asset"]),
the world face centre is T[:3, :3] @ np.asarray(asset_frame["face_center_m"]) + T[:3, 3].
Neither this point nor the origin specifies a grasp.

For two mating objects, express both valid poses in the same reference frame. Check each object's
own asset_frame against its current asset ID and mesh_sha256. Apply the following convention only
when BOTH sets of axis definitions support it: +X points toward the moving part's mating face and
into the receiver from its mouth, +Y is left looking along insertion, and +Z points toward the key.
Then all three axes point the same way at alignment: R_receiver.T @ R_part = I. Use R_receiver
as the target part rotation, without flipping or permuting axes. The inward axis is R_receiver[:, 0].
For each object with a defined local face_center_m compute p_face = t + R @ np.asarray(face_center_m).
With both centres, delta = R_receiver.T @ (p_part_face - p_receiver_mouth). In this convention,
delta[0] is negative outside, positive delta[1] is left and positive delta[2] is up, in metres.
Do not assume this convention if either definition is missing or differs. Alignment alone does not
prove insertion."""

RETRY_HELP = f"""

Another option is to retry Metric6D with a same-frame gripper mask. On a cached 848x480 right
wrist image, consider it when the closed jaws may distract SAM3 from a held object whose main
body lies outside the lower box [{",".join(map(str, GRIPPER_BOX))}) in half-open xyxy pixels.
Prefer the original image for table searches, open jaws or a target overlapping the box.

```python
a = robo.agentic
prep = a.mask_gripper(camera="cam_right_wrist")
if prep["status"] == "ok":
    p = a.metric6d(asset_id, camera="cam_right_wrist", preprocess=prep)
    if p["pose_valid"]:
        print(p["T_world_asset"])
```

Preparing the mask alone does not retry recognition, capture an image or change global settings.
To retry with the mask, pass the successful prep to metric6d on that same frame. Motion or a
new capture invalidates prep. Omit preprocess to use the original image. The mask affects only
Metric6D's internal SAM3 input. DINOv3 and 6D pose estimation use the original RGB.
robo.segment and robo.locate do not accept preprocess."""


def _matrix(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Expected a finite numeric {shape} matrix")
    return a.astype(float)


def _transform(value):
    t = _matrix(value, (4, 4))
    r = t[:3, :3]
    # Match the single-frame service's dimensionless rotation tolerance. Never adjust the pose.
    if not (
        np.allclose(t[3], [0, 0, 0, 1])
        and np.allclose(r.T @ r, np.eye(3), atol=1e-3, rtol=0)
        and np.linalg.det(r) > 0
    ):
        raise ValueError("Invalid rigid transform")
    return t


class ServiceError(ValueError):
    def __init__(self, data):
        super().__init__(data["reason"])
        self.status = data.get("status", "unavailable")


def _failure(exc):
    if isinstance(exc, ServiceError):
        return dict(status=exc.status, reason=str(exc))
    if isinstance(exc, httpx.TimeoutException):
        return dict(status="timeout", reason="Metric6D request timed out")
    if isinstance(exc, (httpx.HTTPError, OSError)):
        return dict(status="unavailable", reason=f"Metric6D {type(exc).__name__}: {exc}")
    return dict(status="invalid_response", reason=str(exc))


def _overrides(prompts, sam3_threshold, pose_threshold):
    """Normalize only explicit overrides. The server owns defaults."""
    out = {}
    if prompts is not None:
        if isinstance(prompts, str):
            prompts = [prompts]
        if not (isinstance(prompts, (list, tuple)) and 1 <= len(prompts) <= 4 and all(
            isinstance(p, str) and p.isprintable() and 1 <= len(p.strip()) <= 128 for p in prompts
        )):
            raise ValueError("invalid_prompts")
        out["prompts"] = [p.strip() for p in prompts]
    for key, value in (("sam3_threshold", sam3_threshold), ("pose_threshold", pose_threshold)):
        if value is not None:
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError("invalid_" + key)
            out[key] = float(value)
    return out


def _receipt_matches(options, overrides):
    if options is None:
        return not overrides  # Legacy 1.0 is usable only for default requests.
    if not isinstance(options, dict) or set(options) != {"prompts", "sam3_threshold", "pose_threshold"}:
        return False
    try:
        return _overrides(**options) == options and all(options[k] == v for k, v in overrides.items())
    except ValueError:
        return False


def _copy_asset_frame(source, target):
    """Copy the current mesh's optional geometry only, never a prior lookup or a tool instruction."""
    frame = source.get("asset_frame")
    if not isinstance(frame, dict):
        return
    labels = ("origin", "x", "y", "z", "handedness")
    if not all(isinstance(frame.get(k), str) and frame[k].strip() for k in labels):
        return
    metadata = {k: frame[k] for k in labels}
    if frame.get("face_center_m") is not None:
        try:
            metadata["face_center_m"] = _matrix(frame["face_center_m"], (3,)).tolist()
        except (TypeError, ValueError, OverflowError):
            pass  # An unusable optional landmark does not change the pose or the axis definitions.
    target["asset_frame"] = metadata


class Metric6D:
    def __init__(self, folder, socket_path):
        self.folder = folder
        self.socket_path = socket_path
        self.run_id = "f10_" + uuid.uuid4().hex
        self.meshes = {}

    def _request(self, method, path, **kwargs):
        if not self.socket_path:
            raise ServiceError(dict(status="unavailable",reason="Metric6D station socket is not configured"))
        connection = httpx.HTTPTransport(uds=str(self.socket_path), retries=0, trust_env=False)
        with httpx.Client(transport=connection, trust_env=False, timeout=TIMEOUT_S) as client:
            reply = client.request(method, ENDPOINT + path, **kwargs)
            if not reply.is_success:
                # Typed server failures (e.g. invalid_query) carry an actionable diagnostic.
                if reply.headers.get("content-type", "").startswith("application/json"):
                    data = reply.json()
                    if isinstance(data, dict) and data.get("reason"):
                        raise ServiceError(data)
                reply.raise_for_status()
            data = reply.json()
        if not isinstance(data, dict):
            raise ValueError("Expected a Metric6D object")
        json.dumps(data, allow_nan=False)
        return data

    def _record(self, tool, result, **context):
        with (self.folder / "metric6d.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(dict(tool=tool, **context, result=result), ensure_ascii=False), file=stream)
        return result

    def assets(self, q="", page=1, page_size=48):
        params = dict(q=q, page=page, page_size=page_size, ready_only="true")
        try:
            data = self._request("GET", "/api/assets", params=params)
            items = []
            for entry in data["items"]:
                item = {key: entry[key] for key in ("id", "name", "mesh_sha256")}
                if not all(isinstance(x, str) and x for x in item.values()):
                    raise ValueError("Missing asset identity")
                for key in ("name_zh", "category", "extents_mm", "diameter_mm", "symmetry_axis", "prompts"):
                    if entry.get(key) is not None:
                        item[key] = entry[key]
                _copy_asset_frame(entry, item)
                items.append(item)
            result = dict(status="ok", items=items, total=int(data["total"]), page=page, page_size=page_size)
            result["catalog_revision"] = data.get("catalog_revision")
            self.meshes.update((x["id"], x["mesh_sha256"]) for x in items)
        except (OSError, httpx.HTTPError, ValueError, TypeError, KeyError, OverflowError) as exc:
            result = dict(items=[], total=0, **_failure(exc))
        return self._record("metric6d_assets", result, query=params)

    def _gripper_plan(self, step, camera, obs):
        """Describe the suppression on cached pixels only. No camera, RPC or session flag."""
        ids = dict(run_id=self.run_id, step=step, camera=camera, frame_id=obs.get("frame") if obs else None)
        if camera != "cam_right_wrist":
            return dict(ids, status="unsupported_camera", reason="Requires cam_right_wrist"), None
        if not obs:
            return dict(ids, status="no_frame", reason="No cached right wrist frame at this step"), None
        try:
            png = (obs["png_path"]).read_bytes()
            with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
                w, h = image.size
                image.verify()
            if tuple(obs["shape"][:2]) != (h, w):
                raise ValueError("Frame size disagrees with observation")
        except (KeyError, TypeError, ValueError, OSError, SyntaxError) as exc:
            return dict(ids, status="invalid_frame", reason=str(exc)), None
        if (w, h) != (848, 480):
            return dict(ids, status="unsupported_resolution", reason="Requires 848x480 right wrist RGB"), None
        return dict(
            ids, status="ok", kind=GRIPPER_KIND, box_xyxy=list(GRIPPER_BOX),
            image_sha256=hashlib.sha256(png).hexdigest(),
        ), png

    def mask_gripper(self, bridge, camera="cam_right_wrist"):
        step = bridge.steps
        obs = bridge.images.get((step, camera))
        plan, _ = self._gripper_plan(step, camera, obs)
        if bridge.steps != step or bridge.images.get((step, camera)) is not obs:
            plan = dict(status="stale", reason="Camera frame changed during preparation")
        return self._record("mask_gripper", plan, step=step)

    def estimate(
        self, bridge, asset_id, camera="cam_right_wrist", *, mesh_sha256=None, preprocess=None,
        prompts=None, sam3_threshold=None, pose_threshold=None,
    ):
        step = bridge.steps
        obs = bridge.images.get((step, camera))
        identity = dict(
            request_id=uuid.uuid4().hex,
            run_id=self.run_id,
            camera=camera,
            frame_id=obs["frame"] if obs else None,
            asset_id=asset_id,
            mesh_sha256=mesh_sha256,
        )

        def finish(**values):
            result = dict(identity, pose_valid=False, T_cam_asset=None, T_base_asset=None, T_world_asset=None)
            result.update(values)
            return self._record("metric6d", result, step=step)

        if not obs:
            return finish(
                status="no_frame", reason=f"No frame at step {step}. Use robo.agentic.capture('{camera}')"
            )
        try:
            overrides = _overrides(prompts, sam3_threshold, pose_threshold)
        except ValueError as exc:
            return finish(status="invalid_request", reason=str(exc))
        png = None
        spec = None
        if preprocess is not None:
            plan, png = self._gripper_plan(step, camera, obs)
            if plan["status"] != "ok":
                return finish(status=plan["status"], reason=plan["reason"])
            status = preprocess.get("status") if isinstance(preprocess, dict) else None
            if not isinstance(status, str) or status != "ok":
                return finish(status="invalid_preprocess", reason="Use a successful mask_gripper() result")
            try:
                matches = json.dumps(preprocess, sort_keys=True, allow_nan=False) == json.dumps(
                    plan, sort_keys=True
                )
            except (TypeError, ValueError, RecursionError):
                matches = False
            if not matches:
                return finish(status="stale", reason="Prepare a new mask_gripper() for this exact frame")
            spec = {key: plan[key] for key in ("kind", "box_xyxy", "image_sha256")}
        if not mesh_sha256 and asset_id not in self.meshes:
            catalog = self.assets(q=asset_id)
            if catalog["status"] != "ok":
                return finish(status=catalog["status"], reason=catalog["reason"])
        identity["mesh_sha256"] = mesh_sha256 or self.meshes.get(asset_id)
        if not identity["mesh_sha256"]:
            return finish(status="asset_mismatch", reason="See robo.agentic.metric6d_assets() for IDs")
        try:
            k = _matrix(obs["K"], (3, 3)).tolist()
            base_cam = _transform(obs["base_cam"])
            if png is None:
                png = (obs["png_path"]).read_bytes()
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            return finish(status="invalid_frame", reason=str(exc))
        meta = dict(identity, K=k, max_instances=1, **overrides)
        if spec is not None:
            if bridge.steps != step or bridge.images.get((step, camera)) is not obs:
                return finish(status="stale", reason="Camera frame changed before inference")
            meta["preprocess"] = spec
        try:
            data = self._request(
                "POST",
                "/api/v1/pose/estimate",
                data={"meta": json.dumps(meta)},
                files={"image": ("frame.png", png, "image/png")},
            )
            if bridge.steps != step or bridge.images.get((step, camera)) is not obs:
                return finish(status="stale", reason="Camera frame changed during inference")
            for key, value in identity.items():
                if data.get(key) != value:
                    return finish(status="identity_mismatch", reason=f"Metric6D response mismatch: {key}")
            # Asset lookup failures happen before PNG decoding, so no image or mask
            # receipt exists for them. Preserve the useful failure without accepting a pose.
            if data.get("pose_valid") is False and data.get("status") in (
                "asset_not_found", "asset_mismatch"
            ):
                return finish(status=data["status"], reason=data.get("reason") or data["status"])
            if data.get("preprocess") != spec or (
                spec is not None and data.get("image_sha256") != spec["image_sha256"]
            ):
                return finish(status="identity_mismatch", reason="Metric6D response mismatch: preprocess")
            options = data.get("effective_options")
            if not _receipt_matches(options, overrides):
                return finish(
                    status="identity_mismatch", reason="Metric6D response mismatch: effective_options"
                )
            fields = (
                "effective_options",
                "failure_stage",
                "sam3_count",
                "sam3_score",
                "dinov3_score",
                "proposal_score",
                "status",
                "reason",
                "score",
                "score_kind",
                "bbox_xyxy",
                "infer_ms",
                "unit",
                "image_sha256",
                "proposal_count",
                "accepted_count",
                "best_score",
                "catalog_revision",
                "preprocess",
            )
            details = {key: data[key] for key in fields if key in data}
            if not isinstance(data.get("status"), str):
                raise ValueError("Missing Metric6D status")
            # The response identity (including the requested mesh hash) has been matched above.
            _copy_asset_frame(data, details)
            if data["pose_valid"] is False:
                details["reason"] = data.get("reason") or data["status"]
                return finish(**details)
            if data["pose_valid"] is not True or data["status"] != "ok":
                raise ValueError("Inconsistent Metric6D pose status")
            if options is not None:
                score = data.get("score")
                if type(score) not in (int, float) or not options["pose_threshold"] <= score <= 1:
                    raise ValueError("Pose score outside the acknowledged threshold")
            geometry = dict(
                unit="m",
                convention="T_cam_asset",
                camera_axes="opencv",
                tracking=False,
                mode="single_frame",
                K=k,
                frame_h=obs["shape"][0],
                frame_w=obs["shape"][1],
                image_sha256=hashlib.sha256(png).hexdigest(),
            )
            for key, value in geometry.items():
                if data.get(key) != value:
                    return finish(status="identity_mismatch", reason=f"Metric6D response mismatch: {key}")
            cam_asset = _transform(data["T_cam_asset"])
            base_asset = base_cam @ cam_asset
            world_asset = bridge.frame @ base_asset
            return finish(
                **details,
                pose_valid=True,
                T_cam_asset=cam_asset.tolist(),
                T_base_asset=base_asset.tolist(),
                T_world_asset=world_asset.tolist(),
            )
        except (OSError, httpx.HTTPError, ValueError, TypeError, KeyError, OverflowError) as exc:
            return finish(**_failure(exc))
