from __future__ import annotations

import math
import random
from typing import Dict, Iterator, List, Optional, Tuple

Sample = Tuple[str, Dict[str, str], int, float]


class Simulator:
    """Generates plausible server metrics for a fleet of hosts: CPU with a daily rhythm and spikes, memory that
    creeps up, a request counter that grows with load, and request latencies with a heavy tail."""

    def __init__(self, hosts: int = 10, seed: int = 1, start_ts: int = 1_767_268_800_000, interval_ms: int = 10_000) -> None:
        self.rand = random.Random(seed)
        self.interval = interval_ms
        self.ts = start_ts
        self.hosts = [f"web-{i + 1:02d}" for i in range(hosts)]
        self._phase = {h: self.rand.random() * 2 * math.pi for h in self.hosts}
        self._base = {h: 0.2 + self.rand.random() * 0.3 for h in self.hosts}
        self._mem = {h: 2.0 + self.rand.random() for h in self.hosts}
        self._reqs = {h: 0.0 for h in self.hosts}
        self._spike: Dict[str, int] = {}
        self.ticks = 0

    def cpu_at(self, host: str, ts: int) -> float:
        day = 86_400_000
        wave = 0.15 * math.sin(2 * math.pi * (ts % day) / day + self._phase[host])
        noise = self.rand.gauss(0, 0.03)
        spike = 0.45 if self._spike.get(host, 0) > 0 else 0.0
        return min(1.0, max(0.0, self._base[host] + wave + noise + spike))

    def tick(self) -> List[Sample]:
        self.ts += self.interval
        self.ticks += 1
        out: List[Sample] = []
        for h in self.hosts:
            if self._spike.get(h, 0) > 0:
                self._spike[h] -= 1
            elif self.rand.random() < 0.004:
                self._spike[h] = 6 + self.rand.randrange(12)
            cpu = self.cpu_at(h, self.ts)
            self._mem[h] += self.rand.random() * 0.002
            if self.rand.random() < 0.0005:
                self._mem[h] = 2.0  # a restart
            self._reqs[h] += max(0.0, cpu * 400 * self.interval / 1000.0 + self.rand.gauss(0, 5))
            latency = self.rand.lognormvariate(math.log(40 + 120 * cpu), 0.5)
            labels = {"host": h, "dc": "eu" if int(h[-2:]) % 2 else "us"}
            out.append(("cpu_usage", labels, self.ts, round(cpu, 4)))
            out.append(("memory_used_gb", labels, self.ts, round(self._mem[h], 4)))
            out.append(("requests_total", labels, self.ts, round(self._reqs[h], 2)))
            out.append(("latency_ms", labels, self.ts, round(latency, 3)))
        return out

    def run(self, ticks: int) -> Iterator[Sample]:
        for _ in range(ticks):
            yield from self.tick()
