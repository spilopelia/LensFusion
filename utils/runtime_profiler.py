"""Low-overhead production runtime profiling for strong-lensing inference.

The profiler has two timing modes:

* coarse sections (outer prior/MCMC/amplitude blocks) are timed on every call;
* detailed operator sections (data VJP, shared regularizer VJP, individual
  regularizer forwards) are sampled every N gradient evaluations while their
  call counts are still recorded on every invocation;
* sparse individual-regularizer VJPs are already diagnostic probes, so every
  one of those existing sparse calls is timed instead of being sampled again.

CUDA timings use events and are synchronized only when a report is materialized.
The stage-level wall timer synchronizes only at the sampler batch boundary so
reported wall time is a real end-to-end production-path duration without adding
synchronization around each inner MCMC component.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path
import time
from typing import Any, Dict, Optional

import torch

from utils.postprocess_guard import run_nonfatal_postprocess


_MGE_TIMING_CONTEXT = ContextVar("mge_timing_context", default=None)


class MGEPreparationProfiler:
    """Observation-owned CPU wall timings, separate from sampler stage totals.

    Records are written after each operation, so a failed preparation retains
    timings of earlier fits. Nothing is attached to scientific cache products.
    """

    def __init__(self, directory):
        self.directory = Path(directory)
        self.records = []
        self._next_id = 0
        self._publish()

    def _publish(self):
        run_nonfatal_postprocess(
            self._save, root=self.directory.parent.parent,
            stage="mge_preparation_runtime",
        )

    def _save(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        records = sorted(self.records, key=lambda row: row["id"])
        report = {
            "schema": "mge-preparation-runtime-v1",
            "timing_backend": "perf_counter",
            "fit_calls": sum(row["kind"] == "fit" for row in records),
            "fit_seconds": sum(row["elapsed_seconds"] for row in records if row["kind"] == "fit"),
            "records": records,
            "notes": [
                "Current-process elapsed wall time; cached historical fit durations are not charged again.",
                "Preparation/group records include child operations and must not be summed with them.",
                "A cache lookup can miss, hit, or reload a fit just written by this invocation.",
                "Repeated preparation without a fit may reuse memory or supplied reference geometry.",
                "Fit records include failed attempts and retries; fit_seconds sums only leaf fit calls.",
                "status=ok means the operation returned; it is not a scientific convergence or fit-quality assessment.",
                "Separate from DAPS/PnP-DM stage wall totals; preparations inside a sampler stage may overlap its wall time.",
            ],
        }
        lines = ["Observation MGE preparation runtime", "=" * 72,
                 f"Actual fit calls (including failed attempts): {report['fit_calls']}",
                 f"Current-process fit wall time: {report['fit_seconds']:.3f} s",
                 "Nested records overlap. Cache reuse is not another fit.", ""]
        for row in records:
            extras = " ".join(f"{key}={row[key]}" for key in
                              ("sampler_stage", "run_id", "anchor", "fit_radius_pixels", "optimizer_maxiter", "cache_result", "fit_method", "optimizer_success", "optimizer_status", "error")
                              if key in row)
            lines.append(f"{row['id']:04d} parent={row['parent_id']} {row['phase']}/{row['label']} "
                         f"{row['kind']} {row['status']} {row['elapsed_seconds']:.3f}s {extras}".rstrip())
        # Atomic replacements prevent a reader seeing a partially written report.
        for suffix, content in (("json", json.dumps(report, indent=2, sort_keys=True) + "\n"),
                                ("txt", "\n".join(lines) + "\n")):
            path = self.directory / f"mge_preparation.{suffix}"
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(path)

    @contextmanager
    def operation(self, phase, kind, label, *, parent_id=None, **fields):
        record = dict(id=self._next_id, parent_id=parent_id, phase=phase,
                      kind=kind, label=label, status="ok", **fields)
        self._next_id += 1
        token = _MGE_TIMING_CONTEXT.set((self, phase, record["id"], fields.get("anchor")))
        started = time.perf_counter()
        try:
            yield record
        except BaseException as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            record["elapsed_seconds"] = time.perf_counter() - started
            _MGE_TIMING_CONTEXT.reset(token)
            # Hot-path cached amplitude preparation may have no MGE child work.
            # Do not append/log/republish thousands of empty preparation records.
            if kind == "preparation" and record["status"] == "ok" and not any(
                child["parent_id"] == record["id"] for child in self.records
            ):
                return
            self.records.append(record)
            print(f"[mge-runtime] phase={phase} kind={kind} label={label} "
                  f"status={record['status']} elapsed_s={record['elapsed_seconds']:.3f}", flush=True)
            self._publish()


def profile_mge_preparation(phase, *, owner_keyword=None):
    """Activate timing only for an observation operator configured by the driver."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            owner = kwargs[owner_keyword] if owner_keyword else args[0]
            profiler = getattr(owner, "mge_preparation_profiler", None)
            if profiler is None:
                return function(*args, **kwargs)
            sampler_profiler = getattr(owner, "runtime_profiler", None)
            fields = {}
            if sampler_profiler is not None:
                fields = dict(sampler_stage=sampler_profiler.stage, run_id=sampler_profiler.run_id)
            with profiler.operation(phase, "preparation", function.__name__, **fields):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def configure_observation_mge_profiling(config, *, operator, root, observation_mode):
    """Use the existing profiling switch independently of figure render policy."""
    enabled = bool(config.get("enabled", False) if hasattr(config, "get")
                   else getattr(config, "enabled", False))
    operator.mge_preparation_profiler = (
        MGEPreparationProfiler(Path(root) / "diagnostics" / "runtime")
        if observation_mode and enabled else None
    )


def profile_mge_operation(kind, label):
    """Record an actual fit/cache/geometry operation within its owning phase."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            context = _MGE_TIMING_CONTEXT.get()
            if context is None:
                return function(*args, **kwargs)
            profiler, phase, parent_id, anchor = context
            fields = {}
            anchor = kwargs.get("anchor_name", anchor)
            if anchor is not None:
                fields["anchor"] = anchor
            config = kwargs.get("mge_config")
            if config is not None:
                fields["fit_radius_pixels"] = float(config.fit_radius_pixels)
            # None delegates budget resolution to the numerical fitter.
            if kwargs.get("optimizer_maxiter") is not None:
                fields["optimizer_maxiter"] = int(kwargs["optimizer_maxiter"])
            with profiler.operation(phase, kind, label, parent_id=parent_id, **fields) as record:
                result = function(*args, **kwargs)
                if kind == "cache_lookup":
                    record["cache_result"] = "miss" if result is None else "hit"
                if isinstance(result, dict) and "fit_method" in result:
                    record["fit_method"] = str(result["fit_method"])
                if isinstance(result, dict) and "optimizer_status" in result:
                    record["optimizer_status"] = str(result["optimizer_status"])
                if isinstance(result, dict) and result.get("optimizer_maxiter") is not None:
                    record["optimizer_maxiter"] = int(result["optimizer_maxiter"])
                if isinstance(result, dict) and "optimizer_success" in result:
                    record["optimizer_success"] = bool(result["optimizer_success"])
                summary = result.get("summary", {}) if isinstance(result, dict) else {}
                if "optimizer_success" in summary:
                    record["optimizer_success"] = bool(summary["optimizer_success"])
                return result
        return wrapped
    return decorate


class RuntimeProfiler:
    def __init__(
        self,
        *,
        enabled: bool,
        stage: str,
        run_id: int,
        device,
        detail_sample_every: int = 100,
        regularizer_breakdown: bool = True,
        live_progress: bool = False,
    ):
        self.enabled = bool(enabled)
        self.stage = str(stage).lower()
        self.run_id = int(run_id)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.detail_sample_every = max(1, int(detail_sample_every))
        self.regularizer_breakdown = bool(regularizer_breakdown)
        self.live_progress = bool(live_progress)
        self._created_at = time.monotonic()
        self._last_checkpoint_at = self._created_at
        self._cuda_events = self.enabled and self.device.type == "cuda" and torch.cuda.is_available()
        self._stats: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {
                "calls": 0,
                "timed_calls": 0,
                "seconds": 0.0,
                "event_pairs": [],
            }
        )
        self._materialized = False

    @classmethod
    def from_config(cls, config, *, stage: str, run_id: int, device):
        def _get(name, default):
            if config is None:
                return default
            try:
                return config.get(name, default)
            except AttributeError:
                return getattr(config, name, default)

        return cls(
            enabled=bool(_get("enabled", False)),
            stage=stage,
            run_id=run_id,
            device=device,
            detail_sample_every=int(_get("detail_sample_every", 100)),
            regularizer_breakdown=bool(_get("regularizer_breakdown", True)),
            live_progress=bool(_get("live_progress", False)),
        )

    def checkpoint(self, label: str, **fields):
        """Emit a flushed live progress marker when explicitly enabled.

        Checkpoints are intentionally opt-in and sparse. They are for locating
        long production stalls without turning every profiler section into log
        noise or changing timing semantics.
        """
        if not self.enabled or not self.live_progress:
            return
        now = time.monotonic()
        elapsed = now - self._created_at
        delta = now - self._last_checkpoint_at
        self._last_checkpoint_at = now
        detail = " ".join(f"{key}={value}" for key, value in fields.items())
        suffix = f" {detail}" if detail else ""
        print(
            f"[runtime-progress] stage={self.stage} run={self.run_id} "
            f"label={label} elapsed_s={elapsed:.3f} delta_s={delta:.3f}{suffix}",
            flush=True,
        )

    @property
    def timing_backend(self) -> str:
        return "cuda_events" if self._cuda_events else "perf_counter"

    @contextmanager
    def section(self, name: str, *, detail: bool = False, count: bool = True):
        """Time a section; detailed sections are timed only on sampled calls.

        ``calls`` is incremented even when a detailed call is not timed.  This
        lets the report estimate aggregate detailed cost from the sampled mean.
        """
        if not self.enabled:
            yield
            return

        name = str(name)
        stat = self._stats[name]
        call_index = int(stat["calls"])
        if count:
            stat["calls"] += 1

        active = (not detail) or ((call_index % self.detail_sample_every) == 0)
        if not active:
            yield
            return

        stat["timed_calls"] += 1
        if self._cuda_events:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                yield
            finally:
                end.record()
                stat["event_pairs"].append((start, end))
                self._materialized = False
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                stat["seconds"] += time.perf_counter() - t0

    @contextmanager
    def stage_wall_section(self, name: str = "stage_wall_total"):
        """Accurate end-to-end wall timer with synchronization only per batch."""
        if not self.enabled:
            yield
            return
        stat = self._stats[str(name)]
        stat["calls"] += 1
        stat["timed_calls"] += 1
        if self._cuda_events:
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self._cuda_events:
                torch.cuda.synchronize(self.device)
            stat["seconds"] += time.perf_counter() - t0

    def _materialize(self):
        if not self.enabled or self._materialized:
            return
        if self._cuda_events:
            torch.cuda.synchronize(self.device)
            for stat in self._stats.values():
                pairs = stat.get("event_pairs", [])
                if pairs:
                    stat["seconds"] += sum(float(start.elapsed_time(end)) for start, end in pairs) / 1000.0
                    stat["event_pairs"] = []
        self._materialized = True

    def report(self) -> Dict[str, Any]:
        self._materialize()
        stage_wall = float(self._stats.get("stage_wall_total", {}).get("seconds", 0.0) or 0.0)
        sections = {}
        for name in sorted(self._stats):
            stat = self._stats[name]
            calls = int(stat["calls"])
            timed_calls = int(stat["timed_calls"])
            seconds = float(stat["seconds"])
            mean_ms = 1000.0 * seconds / timed_calls if timed_calls else None
            estimated = seconds
            basis = "measured"
            if timed_calls and timed_calls < calls:
                estimated = seconds * calls / timed_calls
                basis = "sample_estimate"
            sections[name] = {
                "calls": calls,
                "timed_calls": timed_calls,
                "timed_seconds": seconds,
                "mean_timed_ms": mean_ms,
                "estimated_total_seconds": estimated if timed_calls else None,
                "estimate_basis": basis if timed_calls else "not_timed",
                "estimated_percent_of_stage_wall": (
                    100.0 * estimated / stage_wall if timed_calls and stage_wall > 0 else None
                ),
            }
        return {
            "enabled": self.enabled,
            "stage": self.stage,
            "run_id": self.run_id,
            "device": str(self.device),
            "timing_backend": self.timing_backend,
            "detail_sample_every": self.detail_sample_every,
            "regularizer_breakdown": self.regularizer_breakdown,
            "live_progress": self.live_progress,
            "sections": sections,
            "notes": [
                "stage_wall_total is synchronized wall time across sampler batches.",
                "CUDA component sections use asynchronous CUDA events and are synchronized only when the report is materialized.",
                "Detailed operator timings are sampled independently per section; estimated_total_seconds = sampled mean × production call count.",
                "operator/sparse_individual_vjp/* is already a sparse diagnostic path and is timed on every probe rather than sampled again.",
                "Sparse individual VJP timings are isolated gradient probes; production regularizers share one combined VJP, so probe costs are not additive marginal wall-time attribution.",
                "Nested sections overlap by design and must not be summed as disjoint percentages.",
                "regularizer_forward/* measures each regularizer function call; shared masks/forward-model work remains in operator/loss_forward.",
            ],
        }

    def save_json(self, path) -> Optional[Path]:
        if not self.enabled:
            return None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.report(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    @staticmethod
    def _format_duration(seconds: Optional[float]) -> str:
        if seconds is None:
            return "-"
        seconds = float(seconds)
        if seconds < 60.0:
            return f"{seconds:.3f}s"
        minutes, sec = divmod(seconds, 60.0)
        if minutes < 60.0:
            return f"{int(minutes)}m {sec:04.1f}s"
        hours, minute = divmod(int(minutes), 60)
        return f"{hours}h {minute:02d}m {sec:04.1f}s"

    @staticmethod
    def _human_section_name(name: str) -> str:
        return str(name).replace("image_plane_", "").replace("_", " ")

    def render_text(self) -> str:
        """Return a compact human-readable companion to the canonical JSON."""
        report = self.report()
        sections = report["sections"]
        wall = sections.get("stage_wall_total", {}).get("timed_seconds", None)
        lines = [
            f"Runtime profile — {self.stage.upper()} / run{self.run_id:04d}",
            "=" * 72,
            f"Device:          {report['device']}",
            f"Backend:         {report['timing_backend']}",
            f"Detail sampling: every {report['detail_sample_every']} calls",
            f"Stage wall:      {self._format_duration(wall)}",
            "",
            "IMPORTANT",
            "  Nested timing sections overlap and percentages must not be summed.",
            "  sampled rows use sampled mean × production calls.",
            "  individual backward/VJP rows are sparse isolated probes; production",
            "  regularizers use one shared backward pass and these probe times are not additive wall-time attribution.",
            "",
        ]

        def add_table(title, names):
            rows = [(name, sections[name]) for name in names if name in sections]
            if not rows:
                return
            lines.extend([title, "-" * len(title)])
            section_width = max(
                44,
                len("section"),
                *(len(self._human_section_name(name)) for name, _ in rows),
            )
            lines.append(
                f"{'section':{section_width}s} {'calls':>9s} {'timed':>9s} {'mean ms':>10s} "
                f"{'time':>13s} {'wall%':>8s} {'basis':>14s}"
            )
            for name, stat in rows:
                pct = stat.get("estimated_percent_of_stage_wall")
                pct_text = "-" if pct is None else f"{pct:.2f}%"
                mean_ms = stat.get("mean_timed_ms")
                mean_text = "-" if mean_ms is None else f"{float(mean_ms):.3f}"
                lines.append(
                    f"{self._human_section_name(name):{section_width}s} "
                    f"{int(stat.get('calls', 0)):9d} {int(stat.get('timed_calls', 0)):9d} "
                    f"{mean_text:>10s} "
                    f"{self._format_duration(stat.get('estimated_total_seconds')):>13s} "
                    f"{pct_text:>8s} {str(stat.get('estimate_basis', '-')):>14s}"
                )
            lines.append("")

        stage_names = [
            name for name in sections
            if name in {
                "mcmc_total", "prior_denoise", "prior_polish", "diagnostic_forward",
                "diagnostic_forward_components", "regularizer_preparation", "amplitude_forward",
                "regularizer_reference_prior_denoise",
            }
        ]
        add_table("STAGE", sorted(stage_names))

        operator_names = [
            name for name in sections
            if name.startswith("mcmc/operator_gradient")
            or name in {"operator/loss_forward", "operator/data_vjp", "operator/regularizer_shared_vjp", "operator/total_vjp"}
        ]
        add_table("MCMC / OPERATOR", sorted(operator_names))

        reg_forward = sorted(
            (name for name in sections if name.startswith("regularizer_forward/")),
            key=lambda name: sections[name].get("estimated_total_seconds") or 0.0,
            reverse=True,
        )
        add_table("REGULARIZER FORWARD", reg_forward)

        reg_vjp = sorted(
            (name for name in sections if name.startswith("operator/sparse_individual_vjp/")),
            key=lambda name: sections[name].get("estimated_total_seconds") or 0.0,
            reverse=True,
        )
        add_table("ISOLATED REGULARIZER BACKWARD / VJP PROBES", reg_vjp)
        return "\n".join(lines).rstrip() + "\n"

    def save_text(self, path) -> Optional[Path]:
        if not self.enabled:
            return None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render_text(), encoding="utf-8")
        return path


def runtime_section(owner, name: str, *, detail: bool = False, count: bool = True):
    """Return a profiler section or a no-op context manager for an owner object."""
    profiler = getattr(owner, "runtime_profiler", None)
    if profiler is None or not getattr(profiler, "enabled", False):
        return nullcontext()
    return profiler.section(name, detail=detail, count=count)


def profiled_call(owner, name: str, func, *args, detail: bool = False, **kwargs):
    """Call ``func`` inside a runtime section without changing its API."""
    with runtime_section(owner, name, detail=detail):
        return func(*args, **kwargs)


def runtime_wall_section(owner, name: str):
    """Return a synchronized coarse wall section or a no-op context manager."""
    profiler = getattr(owner, "runtime_profiler", None)
    if profiler is None or not getattr(profiler, "enabled", False):
        return nullcontext()
    return profiler.stage_wall_section(name)


def runtime_checkpoint(owner, label: str, **fields):
    """Emit one explicit live checkpoint for an owner with a profiler."""
    profiler = getattr(owner, "runtime_profiler", None)
    if profiler is None:
        return
    checkpoint = getattr(profiler, "checkpoint", None)
    if callable(checkpoint):
        checkpoint(label, **fields)
