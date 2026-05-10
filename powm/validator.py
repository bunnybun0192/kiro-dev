"""Model state satu validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from typing import Deque


@dataclass
class ValidatorMetrics:
    """Metrik yang diobservasi oleh peer untuk validator ini."""
    stake: float = 1000.0
    # Sliding window heartbeat — 1 = hadir, 0 = miss
    heartbeat_window: Deque[int] = field(default_factory=lambda: deque(maxlen=100))
    # Latensi RTT terakhir (ms)
    latency_samples: Deque[float] = field(default_factory=lambda: deque(maxlen=100))

    def record_heartbeat(self, present: bool) -> None:
        self.heartbeat_window.append(1 if present else 0)

    def record_latency(self, rtt_ms: float) -> None:
        self.latency_samples.append(float(rtt_ms))

    @property
    def uptime(self) -> float:
        if not self.heartbeat_window:
            return 1.0  # belum diobservasi: optimistic
        return sum(self.heartbeat_window) / len(self.heartbeat_window)

    @property
    def median_latency_ms(self) -> float:
        if not self.latency_samples:
            return 50.0  # default
        s = sorted(self.latency_samples)
        m = len(s) // 2
        return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


@dataclass
class Validator:
    vid: str
    metrics: ValidatorMetrics = field(default_factory=ValidatorMetrics)
    # Sifat "tersembunyi" untuk simulator (ground truth)
    true_uptime: float = 0.99
    true_latency_ms: float = 40.0
    byzantine: bool = False
