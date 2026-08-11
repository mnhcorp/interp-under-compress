"""Shared helpers for interpretability-under-compression runs.

These utilities cover run-directory setup, file manifests, JSON/CSV writing,
git state, and resource telemetry. Experiment-specific scripts should keep the
scientific logic local and import this module for provenance boilerplate.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "interp_under_compress/configs/spider_colorectal_uni_example.yaml"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_cmd(args: list[str], check: bool = False) -> tuple[int, str, str]:
    proc = subprocess.run(args, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(args)}\n{proc.stderr}")
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_entry(name: str, path: Path, kind: str, notes: str = "", hash_file: bool = True) -> dict[str, Any]:
    return {
        "name": name,
        "path": path.as_posix(),
        "kind": kind,
        "exists": path.exists(),
        "sha256": sha256_file(path) if path.exists() and path.is_file() and hash_file else None,
        "size_bytes": path.stat().st_size if path.exists() and path.is_file() else None,
        "notes": notes,
    }


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def create_run_dir(config: dict[str, Any], slug: str) -> tuple[str, Path]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}_{slug}"
    run_root = REPO_ROOT / config["outputs"]["root"] / run_id
    for subdir in ["inputs", "compression", "auc_recovery", "sae_preservation", "figures", "tables", "logs"]:
        (run_root / subdir).mkdir(parents=True, exist_ok=True)
    return run_id, run_root


def git_info() -> dict[str, str]:
    _, commit, _ = run_cmd(["git", "rev-parse", "HEAD"])
    _, branch, _ = run_cmd(["git", "branch", "--show-current"])
    _, status, _ = run_cmd(["git", "status", "--short"])
    return {"commit": commit, "branch": branch, "status": status}


def query_gpus() -> tuple[list[dict[str, Any]], str | None]:
    code, out, err = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if code != 0 or not out:
        return [], err.splitlines()[0] if err else f"nvidia-smi exited {code}"
    rows = []
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        rows.append(
            {
                "gpu_index": int(parts[0]),
                "gpu_name": parts[1],
                "gpu_util_percent": float(parts[2]),
                "gpu_mem_used_bytes": int(float(parts[3]) * 1024 * 1024),
                "gpu_mem_total_bytes": int(float(parts[4]) * 1024 * 1024),
            }
        )
    return rows, None


def resource_sample(start: float) -> list[dict[str, Any]]:
    proc = psutil.Process(os.getpid())
    mem = proc.memory_info()
    system_mem = psutil.virtual_memory()
    base = {
        "timestamp_utc": utc_now(),
        "elapsed_sec": round(time.perf_counter() - start, 3),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "rss_bytes": mem.rss,
        "vms_bytes": mem.vms,
        "system_mem_used_bytes": system_mem.used,
        "system_mem_percent": system_mem.percent,
    }
    gpus, gpu_error = query_gpus()
    base["gpu_query_status"] = "ok" if gpus else ("error" if gpu_error else "empty")
    base["gpu_query_error"] = gpu_error or ""
    if not gpus:
        row = dict(base)
        row.update(
            {
                "gpu_index": "",
                "gpu_name": "",
                "gpu_util_percent": "",
                "gpu_mem_used_bytes": "",
                "gpu_mem_total_bytes": "",
            }
        )
        return [row]
    rows = []
    for gpu in gpus:
        row = dict(base)
        row.update(gpu)
        rows.append(row)
    return rows


def summarize_resources(rows: list[dict[str, Any]], wall_time_sec: float) -> dict[str, Any]:
    cpu_vals = [float(r["cpu_percent"]) for r in rows if r.get("cpu_percent") != ""]
    rss_vals = [int(r["rss_bytes"]) for r in rows if r.get("rss_bytes") != ""]
    sys_mem_vals = [float(r["system_mem_percent"]) for r in rows if r.get("system_mem_percent") != ""]
    gpu_mem_vals = [int(r["gpu_mem_used_bytes"]) for r in rows if r.get("gpu_mem_used_bytes") != ""]
    gpu_util_vals = [float(r["gpu_util_percent"]) for r in rows if r.get("gpu_util_percent") != ""]
    gpu_indices = sorted({r["gpu_index"] for r in rows if r.get("gpu_index") != ""})
    gpu_errors = sorted({r["gpu_query_error"] for r in rows if r.get("gpu_query_error")})
    return {
        "wall_time_sec": wall_time_sec,
        "cpu_percent_mean": sum(cpu_vals) / len(cpu_vals) if cpu_vals else None,
        "cpu_percent_max": max(cpu_vals) if cpu_vals else None,
        "rss_bytes_peak": max(rss_vals) if rss_vals else None,
        "system_mem_percent_peak": max(sys_mem_vals) if sys_mem_vals else None,
        "gpu_mem_used_bytes_peak": max(gpu_mem_vals) if gpu_mem_vals else None,
        "gpu_util_percent_mean": sum(gpu_util_vals) / len(gpu_util_vals) if gpu_util_vals else None,
        "gpu_util_percent_max": max(gpu_util_vals) if gpu_util_vals else None,
        "gpu_count": len(gpu_indices),
        "gpu_query_errors": gpu_errors,
    }


def environment_payload() -> dict[str, Any]:
    gpus, gpu_error = query_gpus()
    payload: dict[str, Any] = {
        "created_at_utc": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "cpu_count_logical": psutil.cpu_count(),
        "memory_total_bytes": psutil.virtual_memory().total,
        "gpus": gpus,
        "gpu_query_error": gpu_error,
    }
    for module_name in ["torch", "numpy", "sklearn", "yaml", "psutil"]:
        try:
            module = __import__(module_name)
            payload[f"{module_name}_version"] = getattr(module, "__version__", "unknown")
        except Exception:
            payload[f"{module_name}_version"] = None
    return payload
