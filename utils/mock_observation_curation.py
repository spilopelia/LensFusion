"""Reviewed observation-centre coordinates tied to one physical mock cohort.

Lens-row/family curation remains in mock_curation. These exceptions are keyed by
sample identity AND exact measurement/noise bytes; they never become a GT-based
runtime search fallback or transfer to another cohort/realization.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import math
import os
import uuid

from omegaconf import OmegaConf
import torch

from utils.mge_precompute import stable_json_sha256, tensor_content_sha256

CONFIG_KEY = "mock_observation_center_curation"
SCHEMA = "mock-observation-center-curation-v1"


def _plain(value):
    return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value


def validate_registry(registry):
    value = deepcopy(dict(_plain(registry)))
    if value.get("schema") != SCHEMA:
        raise ValueError(f"observation-centre registry schema must be {SCHEMA}")
    cohort = value.get("cohort", {})
    if int(cohort.get("sample_count", 0)) < 1 or int(cohort.get("base_seed", -1)) < 0:
        raise ValueError("observation-centre curation requires cohort sample_count and base_seed")
    seen = set()
    for entry in value.get("entries", []):
        sid = int(entry["sample_id"])
        if sid in seen or not 0 <= sid < int(cohort["sample_count"]):
            raise ValueError("duplicate or out-of-range observation-centre sample_id")
        seen.add(sid)
        if entry.get("status") != "approved" or entry.get("action") != "explicit_center":
            raise ValueError("runtime observation-centre curation requires approved explicit_center entries")
        centre = entry.get("center_yx", [])
        if len(centre) != 2 or any(not math.isfinite(float(x)) or float(x) != int(x) for x in centre):
            raise ValueError("reviewed observation centre must name two finite integer pixels [y,x]")
        if not str(entry.get("reason", "")).strip():
            raise ValueError("reviewed observation centre requires a reason")
        for key in ("measurement_sha256", "noise_sigma_sha256"):
            digest = str(entry.get(key, ""))
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"reviewed observation centre requires exact {key}")
        for key in ("kappa_stream_index", "lens_light_stream_index"):
            if int(entry.get(key, -1)) < 0:
                raise ValueError(f"reviewed observation centre requires {key}")
    return value


def load_registry(config, *, repo_root):
    cfg = dict(_plain(config) or {})
    if not cfg.get("enabled", False):
        return {"enabled": False, "registry": None, "registry_sha256": None}
    registry = cfg.get("registry")
    if registry is None:
        path = Path(str(cfg.get("registry_path") or "")).expanduser()
        if not path.is_absolute():
            path = Path(repo_root) / path
        if not path.is_file():
            raise FileNotFoundError(f"observation-centre curation registry missing: {path}")
        registry = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    registry = validate_registry(registry)
    digest = stable_json_sha256(registry)
    if cfg.get("registry_sha256") not in (None, digest):
        raise ValueError("observation-centre curation registry hash mismatch")
    return {"enabled": True, "registry": registry, "registry_sha256": digest}


def contract(config, *, repo_root):
    state = load_registry(config.get(CONFIG_KEY), repo_root=repo_root)
    return state if state["enabled"] else {"enabled": False}


def freeze_config(config, *, repo_root):
    out = deepcopy(dict(config))
    state = load_registry(out.get(CONFIG_KEY), repo_root=repo_root)
    if state["enabled"]:
        out[CONFIG_KEY] = {**dict(out[CONFIG_KEY]), "registry": state["registry"],
                           "registry_sha256": state["registry_sha256"]}
    return out


def persist_for_child(config, *, repo_root, target_path):
    state = load_registry(config.get(CONFIG_KEY), repo_root=repo_root)
    if not state["enabled"]:
        return None
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = validate_registry(OmegaConf.to_container(OmegaConf.load(path), resolve=True))
        if stable_json_sha256(existing) != state["registry_sha256"]:
            raise RuntimeError("immutable observation-centre registry collision")
        return path
    temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        OmegaConf.save(OmegaConf.create(state["registry"]), temp)
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()
    return path


def child_overrides(path):
    return [] if path is None else [f"++{CONFIG_KEY}.enabled=true", f"++{CONFIG_KEY}.registry_path={path}"]


def apply_reviewed_centres(state, *, centre_state, measurement, noise_sigma, valid, reviewed,
                          search, records, sample_count, base_seed):
    result = deepcopy(centre_state)
    if not state["enabled"]:
        return result
    registry = state["registry"]
    if len(records) != len(measurement) or len(result["center_yx"]) != len(measurement):
        raise ValueError("reviewed centre records/state must match the measurement batch")
    if (int(registry["cohort"]["sample_count"]), int(registry["cohort"]["base_seed"])) != (int(sample_count), int(base_seed)):
        raise ValueError("reviewed observation centres belong to a different cohort/seed")
    entries = {int(e["sample_id"]): e for e in registry["entries"]}
    applied = []
    for i, record in enumerate(records):
        sid = int(record["experiment_sample_id"])
        entry = entries.get(sid)
        if entry is None:
            continue
        for key in ("kappa_stream_index", "lens_light_stream_index"):
            if int(record[key]) != int(entry[key]):
                raise ValueError(f"sample {sid}: reviewed centre {key} identity changed")
        for key, tensor in (("measurement_sha256", measurement), ("noise_sigma_sha256", noise_sigma)):
            if tensor_content_sha256(tensor[i:i+1], dtype=torch.float32) != entry[key]:
                raise ValueError(f"sample {sid}: reviewed centre {key} identity changed; review required")
        y, x = map(int, entry["center_yx"])
        h, w = measurement.shape[-2:]
        if not (0 <= y < h and 0 <= x < w):
            raise ValueError(f"sample {sid}: reviewed centre outside image")
        if not bool(valid[i, 0, y, x]) or bool(reviewed[i, 0, y, x]) or not bool(search[i, 0, y, x]):
            raise ValueError(f"sample {sid}: reviewed centre is invalid, reviewed-excluded or outside search")
        if not bool(torch.isfinite(measurement[i, 0, y, x])) or not bool(torch.isfinite(noise_sigma[i, 0, y, x])) or noise_sigma[i,0,y,x] <= 0:
            raise ValueError(f"sample {sid}: reviewed centre is nonfinite or has invalid noise")
        initial = result["center_yx"][i].tolist()
        result["center_yx"][i] = torch.tensor([y, x], dtype=result["center_yx"].dtype)
        applied.append({"sample_id": sid, "initial_center_yx": initial,
                        "center_yx": [y,x], "reason": entry["reason"]})
    result["metadata"]["reviewed_campaign_centres"] = {
        "registry_sha256": state["registry_sha256"], "applied": applied,
    }
    result["metadata"]["center_yx_pixel"] = result["center_yx"].tolist()
    return result
