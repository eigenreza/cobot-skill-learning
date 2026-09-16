"""Action chunks indexed by control time, with explicit inference delay."""

from dataclasses import dataclass
import math
import numpy as np


def prefix_weights(horizon, delay, overlap):
    indices = np.arange(horizon)
    overlap = min(horizon, max(delay, overlap))
    c = np.clip((overlap - indices) / max(1, overlap - delay + 1), 0, 1)
    soft = c * np.expm1(c) / math.expm1(1)
    return np.where(indices < delay, 1.0, np.where(indices < overlap, soft, 0.0))


@dataclass
class InferenceTicket:
    identifier: int
    start: int
    ready: int
    previous: np.ndarray
    weights: np.ndarray
    frozen: np.ndarray


class ActionScheduler:
    def __init__(self, scheme="rtc", horizon=8, execute=4):
        if scheme not in {"wait", "switch", "ensemble", "rtc"}:
            raise ValueError("Unknown execution scheme.")
        self.scheme, self.horizon, self.execute = scheme, horizon, execute
        self.chunks = []
        self.pending = None
        self.next_request = 0
        self.identifier = 0
        self.underflows = 0

    def flush(self, tick):
        """Discard stale chunks and invalidate any unfinished inference."""
        self.chunks = []
        self.pending = None
        self.next_request = tick

    def needs_request(self, tick):
        return self.pending is None and tick >= self.next_request

    def begin(self, tick, delay):
        if self.pending is not None or delay < 0:
            raise ValueError("Inference is pending or delay is invalid.")
        previous = np.stack([self._planned(tick + i) for i in range(self.horizon)])
        overlap = max([start + len(chunk) - tick for start, chunk in self.chunks] or [0])
        self.identifier += 1
        ticket = InferenceTicket(self.identifier, tick, tick + delay, previous,
                                 prefix_weights(self.horizon, delay, overlap)[:, None],
                                 (np.arange(self.horizon) < delay)[:, None])
        self.pending = (ticket, None)
        self.next_request = tick + (delay + self.execute if self.scheme == "wait"
                                    else max(delay, self.execute))
        return ticket

    def complete(self, ticket, actions):
        if self.pending is None or self.pending[0].identifier != ticket.identifier:
            return False
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.horizon, 3) or not np.isfinite(actions).all():
            raise ValueError("Action chunk has invalid shape or values.")
        self.pending = (ticket, actions.copy())
        return True

    def _planned(self, tick):
        values, weights = [], []
        for start, chunk in self.chunks:
            if 0 <= tick - start < len(chunk):
                values.append(chunk[tick - start])
                weights.append(math.exp(-0.01 * (tick - start)))
        if not values:
            return np.zeros(3, dtype=np.float32)
        if self.scheme == "ensemble":
            return np.average(values, axis=0, weights=weights)
        return values[-1].copy()

    def advance(self, tick):
        if self.pending is not None:
            ticket, result = self.pending
            if result is not None and tick >= ticket.ready:
                origin = ticket.ready if self.scheme == "wait" else ticket.start
                if self.scheme != "ensemble":
                    self.chunks = []
                self.chunks.append((origin, result))
                self.pending = None
        self.chunks = [(start, chunk) for start, chunk in self.chunks if start + len(chunk) > tick]
    def action(self, tick):
        self.advance(tick)
        if self.pending is not None and self.scheme == "wait":
            return np.zeros(3, dtype=np.float32)
        if not self.chunks:
            self.underflows += 1
        return self._planned(tick)
