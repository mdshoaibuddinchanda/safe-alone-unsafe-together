"""Convert sampled telemetry into explicit per-job system measurements."""

from __future__ import annotations

from typing import Any

import numpy as np


def summarize_resource_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize start, periodic and end samples without zero-filling sensors.

    GPU temperature, utilization, power and VRAM are whole-device observations;
    energy is a trapezoidal device-power estimate and is not job-attributed.
    Peak RSS is explicitly the maximum of sampled tree RSS values.
    """
    if not samples:
        raise ValueError("at least one resource sample is required")
    ordered = sorted(samples, key=lambda sample: sample["process_tree"]["monotonic_s"])
    first, last = ordered[0], ordered[-1]
    p0, p1 = first["process_tree"], last["process_tree"]
    h1 = last["host"]
    missing: dict[str, str] = {}
    elapsed = float(p1["monotonic_s"] - p0["monotonic_s"])
    if elapsed < 0:
        raise ValueError("resource samples are not monotonic")
    identity_samples = [sample["process_tree"].get("tree_process_identities") for sample in ordered]
    identities_stable = (
        bool(identity_samples)
        and identity_samples[0] is not None
        and all(identity == identity_samples[0] for identity in identity_samples)
        and all(sample["process_tree"].get("tree_enumeration_complete", True) for sample in ordered)
    )

    def delta(key: str, metric: str) -> float | int | None:
        if elapsed <= 0:
            missing[metric] = "positive elapsed time is required for a counter delta"
            return None
        if not identities_stable:
            missing[metric] = "process-tree membership or process identity changed during measurement"
            return None
        start, end = p0.get(key), p1.get(key)
        if start is None or end is None:
            missing[metric] = "process-tree counter unavailable at start or end sample"
            return None
        value = end - start
        if value < 0:
            missing[metric] = "process-tree counter reset or process identity changed during measurement"
            return None
        return value

    cpu_user = delta("tree_cpu_user_s", "cpu_user_s")
    cpu_system = delta("tree_cpu_system_s", "cpu_system_s")
    if cpu_user is None or cpu_system is None:
        tree_cpu = None
        tree_core_pct = None
        missing["tree_cpu_s"] = "process-tree CPU deltas are incomplete"
        missing["tree_core_pct"] = "process-tree CPU deltas or elapsed time are unavailable"
    else:
        tree_cpu = float(cpu_user + cpu_system)
        logical = h1.get("cpu_count_logical")
        if elapsed > 0 and isinstance(logical, int) and logical > 0:
            tree_core_pct = 100.0 * tree_cpu / elapsed / logical
        else:
            tree_core_pct = None
            missing["tree_core_pct"] = "positive elapsed time and logical CPU count are required"

    def host_value(key: str, field: str, reason_key: str | None = None):
        value = h1.get(key)
        if value is None:
            missing[field] = h1.get(reason_key) if reason_key else f"{key} unavailable in host snapshot"
        return value

    def process_value(key: str, field: str):
        value = p1.get(key)
        if value is None:
            missing[field] = f"{key} unavailable in process-tree snapshot"
        return value

    rss_values = [sample["process_tree"].get("tree_rss_bytes") for sample in ordered]
    rss_values = [int(value) for value in rss_values if isinstance(value, int)]
    if not rss_values:
        missing["peak_rss_bytes"] = "no valid sampled process-tree RSS values"
    elif len(rss_values) != len(ordered):
        missing["peak_rss_bytes"] = "some process-tree RSS samples were incomplete; retained maximum is a lower bound"
    peak_rss = max(rss_values) if rss_values else None

    gpu_devices = h1.get("gpu", {}).get("devices", []) if h1.get("gpu", {}).get("available") else []
    if not gpu_devices:
        gpu_reason = h1.get("gpu", {}).get("unavailable_reason", "GPU telemetry unavailable")
        for field in ("gpu_uuid", "gpu_util_pct", "gpu_temp_c", "gpu_power_w", "vram_device_bytes"):
            missing[field] = str(gpu_reason)
        gpu_uuid = gpu_util = gpu_temp = gpu_power = vram = None
    else:
        gpu_uuid = ",".join(sorted(str(device["uuid"]) for device in gpu_devices))
        valid_util = [device.get("utilization_pct") for device in gpu_devices]
        gpu_util = float(np.mean(valid_util)) if all(value is not None for value in valid_util) else None
        gpu_temp_values = [device.get("temperature_c") for device in gpu_devices]
        gpu_temp = float(max(gpu_temp_values)) if all(value is not None for value in gpu_temp_values) else None
        power_values = [device.get("power_w") for device in gpu_devices]
        gpu_power = float(sum(power_values)) if all(value is not None for value in power_values) else None
        memory_values = [device.get("memory_used_mib") for device in gpu_devices]
        vram = int(sum(memory_values) * 1024 * 1024) if all(value is not None for value in memory_values) else None
        for field, value in (("gpu_util_pct", gpu_util), ("gpu_temp_c", gpu_temp),
                             ("gpu_power_w", gpu_power), ("vram_device_bytes", vram)):
            if value is None:
                missing[field] = "one or more whole-device GPU sensor values are unavailable"

    power_points: list[tuple[float, float]] = []
    for sample in ordered:
        devices = sample["host"].get("gpu", {}).get("devices", [])
        powers = [device.get("power_w") for device in devices]
        if devices and all(value is not None for value in powers):
            power_points.append((float(sample["process_tree"]["monotonic_s"]), float(sum(powers))))
    if len(power_points) >= 2 and power_points[-1][0] > power_points[0][0]:
        device_energy_j = float(np.trapezoid(
            [point[1] for point in power_points], [point[0] for point in power_points]
        ))
        energy_source = "nvidia_smi_whole_device_power_trapezoid_not_job_attributed"
    else:
        device_energy_j = None
        energy_source = None
    energy_j = None
    missing["energy_j"] = (
        "whole-device power cannot be attributed to this job; no supported per-process energy sensor is available"
    )
    if energy_source is None:
        missing["energy_source"] = "whole-device power samples are insufficient to estimate device energy"

    result = {
        "utc": last["process_tree"].get("utc"),
        "elapsed_s": elapsed,
        "cpu_user_s": cpu_user,
        "cpu_system_s": cpu_system,
        "tree_cpu_s": tree_cpu,
        "tree_core_pct": tree_core_pct,
        "host_cpu_pct": host_value("cpu_percent", "host_cpu_pct"),
        "cpu_freq_mhz": host_value("cpu_freq_mhz", "cpu_freq_mhz", "cpu_freq_unavailable_reason"),
        "cpu_temperature_c": None,
        "cpu_temperature_missing_reason": h1.get(
            "cpu_temperature_unavailable_reason", "CPU temperature sensor unavailable"
        ),
        "rss_bytes": process_value("tree_rss_bytes", "rss_bytes"),
        "peak_rss_bytes": peak_rss,
        "uss_bytes": process_value("tree_uss_bytes", "uss_bytes"),
        "vms_bytes": process_value("tree_vms_bytes", "vms_bytes"),
        "available_ram_bytes": host_value("ram_available_bytes", "available_ram_bytes"),
        "swap_bytes": host_value("swap", "swap_bytes").get("used_bytes") if isinstance(h1.get("swap"), dict) else None,
        "threads": process_value("tree_threads", "threads"),
        "processes": process_value("process_count", "processes"),
        "read_bytes": delta("tree_read_bytes", "read_bytes"),
        "write_bytes": delta("tree_write_bytes", "write_bytes"),
        "disk_free_bytes": host_value("disk_free_bytes", "disk_free_bytes"),
        "disk_total_bytes": host_value("disk_total_bytes", "disk_total_bytes"),
        "gpu_uuid": gpu_uuid,
        "gpu_util_pct": gpu_util,
        "gpu_temp_c": gpu_temp,
        "gpu_power_w": gpu_power,
        "vram_device_bytes": vram,
        "energy_j": energy_j,
        "energy_source": energy_source,
        "device_energy_j_estimate": device_energy_j,
        "gpu_scope": "whole_device_not_job_attributed",
        "peak_rss_scope": "maximum_sampled_process_tree_rss",
        "missing_reason": missing,
    }
    if result["swap_bytes"] is None:
        missing["swap_bytes"] = h1.get("swap", {}).get("unavailable_reason", "swap usage unavailable")
    missing["cpu_temperature_c"] = result["cpu_temperature_missing_reason"]
    if result["utc"] is None:
        missing["utc"] = "UTC timestamp unavailable in process-tree snapshot"
    if not identities_stable:
        missing["cpu_user_s"] = "process-tree membership changed; cumulative deltas are not comparable"
        missing["cpu_system_s"] = "process-tree membership changed; cumulative deltas are not comparable"
        missing["tree_cpu_s"] = "process-tree membership changed; cumulative deltas are not comparable"
        missing["tree_core_pct"] = "process-tree membership changed; cumulative deltas are not comparable"
        missing["read_bytes"] = "process-tree membership changed; cumulative deltas are not comparable"
        missing["write_bytes"] = "process-tree membership changed; cumulative deltas are not comparable"
    return result
