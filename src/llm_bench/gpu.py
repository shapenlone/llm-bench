"""Optional GPU memory sampling via nvidia-smi or rocm-smi (whichever is installed)."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from typing import Dict, List, Optional


def _run(cmd: List[str], timeout: float = 5.0) -> Optional[str]:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def parse_nvidia_smi(text: str) -> List[Dict[str, float]]:
    """Parse `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                gpus.append({"used_mib": float(parts[0]), "total_mib": float(parts[1])})
            except ValueError:
                continue
    return gpus


def parse_rocm_smi(text: str) -> List[Dict[str, float]]:
    """Parse `rocm-smi --showmeminfo vram --json`.

    Key names have varied between ROCm releases, so we match on substrings.
    Some rocm-smi builds print warning lines (e.g. about low-power state or
    permissions) before the JSON document, so we skip any leading text up to
    the first ``{``. Anything that is not a JSON object yields [].
    """
    start = text.find("{")
    if start < 0:
        return []
    try:
        data = json.loads(text[start:])
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    gpus = []
    for key in sorted(data):
        card = data[key]
        if not isinstance(card, dict):
            continue
        used = total = None
        for name, val in card.items():
            low = name.lower()
            if "vram" not in low:
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if "total used" in low or "used memory" in low:
                used = num
            elif "total memory" in low:
                total = num
        if used is not None and total is not None:
            gpus.append({"used_mib": used / 1048576.0, "total_mib": total / 1048576.0})
    return gpus


def detect_backend() -> Optional[str]:
    if shutil.which("nvidia-smi"):
        return "nvidia-smi"
    if shutil.which("rocm-smi"):
        return "rocm-smi"
    return None


def read_memory(backend: Optional[str] = None) -> Optional[List[Dict[str, float]]]:
    backend = backend or detect_backend()
    if backend == "nvidia-smi":
        out = _run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"])
        return parse_nvidia_smi(out) if out else None
    if backend == "rocm-smi":
        out = _run(["rocm-smi", "--showmeminfo", "vram", "--json"])
        return parse_rocm_smi(out) if out else None
    return None


class MemorySampler:
    """Polls GPU memory in a background thread and records the peak used MiB (sum over GPUs)."""

    def __init__(self, interval: float = 0.5, backend: Optional[str] = None, reader=None):
        self.backend = backend or detect_backend()
        self.interval = interval
        self._reader = reader or (lambda: read_memory(self.backend))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.peak_used_mib: Optional[float] = None
        self.total_mib: Optional[float] = None

    @property
    def available(self) -> bool:
        return self.backend is not None

    def _sample(self) -> None:
        gpus = self._reader()
        if not gpus:
            return
        used = sum(g["used_mib"] for g in gpus)
        self.total_mib = sum(g["total_mib"] for g in gpus)
        if self.peak_used_mib is None or used > self.peak_used_mib:
            self.peak_used_mib = used

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def start(self) -> None:
        if not self.available:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Optional[float]]:
        if self._thread:
            self._stop.set()
            self._thread.join(timeout=2)
            self._sample()
        return {
            "backend": self.backend,
            "peak_used_mib": None if self.peak_used_mib is None else round(self.peak_used_mib, 1),
            "total_mib": None if self.total_mib is None else round(self.total_mib, 1),
        }
