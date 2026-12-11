from __future__ import annotations

from datetime import UTC, datetime

import psutil

from local_inference_platform.observability.models import SystemMetrics


def collect_system_metrics() -> SystemMetrics:
    timestamp = datetime.now(UTC).isoformat()
    try:
        memory = psutil.virtual_memory()
        return SystemMetrics(
            timestamp=timestamp,
            # interval>0 avoids the first-call 0.0 artifact from interval=None
            cpu_percent=float(psutil.cpu_percent(interval=0.1)),
            memory_percent=float(memory.percent),
            memory_used_bytes=int(memory.used),
            memory_total_bytes=int(memory.total),
        )
    except Exception as exc:  # noqa: BLE001 - metrics must degrade, not crash
        return SystemMetrics(timestamp=timestamp, error=str(exc))
