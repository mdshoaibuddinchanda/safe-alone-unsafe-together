"""Best-effort Windows-safe system and process-tree telemetry."""

from __future__ import annotations

import os
import math
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from typing import Any

import psutil


def _proc_snapshot(process: psutil.Process) -> dict[str, Any]:
    out: dict[str, Any] = {"pid": process.pid}
    try:
        out["create_time"] = process.create_time()
        out["name"] = process.name()
        out["cpu_user_s"] = process.cpu_times().user
        out["cpu_system_s"] = process.cpu_times().system
        mem = process.memory_info()
        out["rss_bytes"] = mem.rss
        out["vms_bytes"] = mem.vms
        try:
            out["uss_bytes"] = process.memory_full_info().uss
        except (psutil.AccessDenied, psutil.NoSuchProcess, AttributeError):
            out["uss_bytes"] = None
        out["threads"] = process.num_threads()
        try:
            io = process.io_counters()
            out["read_bytes"] = io.read_bytes
            out["write_bytes"] = io.write_bytes
        except (psutil.AccessDenied, psutil.NoSuchProcess, AttributeError):
            out["read_bytes"] = out["write_bytes"] = None
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        out["unavailable_reason"] = "access_denied_or_process_exited"
    return out


def sample_process_tree(root_pid: int | None = None) -> dict[str, Any]:
    """Capture a point-in-time process tree; unavailable sensors are explicit nulls."""
    root = psutil.Process(root_pid or os.getpid())
    processes = [root]
    enumeration_complete = True
    try:
        processes.extend(root.children(recursive=True))
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        enumeration_complete = False
    items = [_proc_snapshot(p) for p in processes]
    def exact_sum(key: str):
        values = [item.get(key) for item in items]
        valid = all(
            isinstance(value, (int, float)) and math.isfinite(value)
            for value in values
        )
        return sum(values) if enumeration_complete and valid else None

    def exact_count(key: str):
        values = [item.get(key) for item in items]
        return sum(values) if enumeration_complete and all(isinstance(value, int) for value in values) else None

    return {
        "utc_epoch_s": time.time(),
        "utc": datetime.now(timezone.utc).isoformat(),
        "monotonic_s": time.perf_counter(),
        "pid_root": root.pid,
        "process_count": len(items) if enumeration_complete else None,
        "tree_enumeration_complete": enumeration_complete,
        "processes": items,
        "tree_process_identities": sorted(
            (item.get("pid"), item.get("create_time")) for item in items
        ),
        "tree_rss_bytes": exact_sum("rss_bytes"),
        "tree_uss_bytes": exact_sum("uss_bytes"),
        "tree_vms_bytes": exact_sum("vms_bytes"),
        "tree_cpu_user_s": exact_sum("cpu_user_s"),
        "tree_cpu_system_s": exact_sum("cpu_system_s"),
        "tree_threads": exact_count("threads"),
        "tree_read_bytes": exact_sum("read_bytes"),
        "tree_write_bytes": exact_sum("write_bytes"),
        "process_metric_complete": enumeration_complete and all(
            all(item.get(key) is not None for key in (
                "cpu_user_s", "cpu_system_s", "rss_bytes", "uss_bytes", "vms_bytes",
                "threads", "read_bytes", "write_bytes",
            ))
            for item in items
        ),
    }


def sample_host() -> dict[str, Any]:
    mem = psutil.virtual_memory()
    try:
        swap = psutil.swap_memory()
        swap_data = {"total_bytes": swap.total, "used_bytes": swap.used, "percent": swap.percent}
    except (OSError, AttributeError):
        swap_data = {"total_bytes": None, "used_bytes": None, "percent": None,
                     "unavailable_reason": "unsupported"}
    disk = psutil.disk_usage(_path_root())
    try:
        frequency = psutil.cpu_freq()
        frequency_mhz = float(frequency.current) if frequency and frequency.current > 0 else None
        frequency_reason = None if frequency_mhz is not None else "cpu_frequency_unavailable"
    except (OSError, AttributeError, NotImplementedError) as exc:
        frequency_mhz = None
        frequency_reason = type(exc).__name__
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "cpu_freq_mhz": frequency_mhz,
        "cpu_freq_unavailable_reason": frequency_reason,
        "ram_total_bytes": mem.total,
        "ram_available_bytes": mem.available,
        "ram_percent": mem.percent,
        "swap": swap_data,
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "cpu_temperature_c": None,
        "cpu_temperature_unavailable_reason": "not_exposed_by_supported_windows_sensor",
        "gpu": sample_gpu(),
    }


def _path_root() -> str:
    """Return the project drive root without assuming a particular drive letter."""
    return os.path.abspath(os.sep)


def sample_gpu() -> dict[str, Any]:
    """Best-effort whole-device telemetry; it does not attribute GPU use to this job."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"available": False, "unavailable_reason": "nvidia_smi_not_found"}
    query = "uuid,utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total"
    try:
        result = subprocess.run(
            [executable, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
        )
        devices = []
        for line in result.stdout.splitlines():
            columns = [part.strip() for part in line.split(",")]
            if len(columns) != 6:
                continue
            def number(value: str) -> float | None:
                try:
                    parsed = float(value)
                    return parsed if math.isfinite(parsed) and parsed >= 0 else None
                except ValueError:
                    return None
            devices.append({
                "uuid": columns[0], "utilization_pct": number(columns[1]),
                "temperature_c": number(columns[2]), "power_w": number(columns[3]),
                "memory_used_mib": number(columns[4]), "memory_total_mib": number(columns[5]),
            })
        return {"available": bool(devices), "scope": "whole_device", "devices": devices,
                "unavailable_reason": None if devices else "no_parseable_device_rows"}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "unavailable_reason": type(exc).__name__}
