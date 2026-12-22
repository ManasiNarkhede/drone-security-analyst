"""One run: frames go in one at a time; logs, alerts and index rows come out."""

import threading
from datetime import datetime

from .memory import EntityMemory
from .models import Detection, Frame
from .perception import detect
from .rules import RuleEngine
from .simulator import load_site, make_frame, next_time, scenario_frames
from .store import Store

PHRASES = {"present": "spotted", "prowling": "behaving suspiciously", "lying": "lying on the ground", "forcing": "forcing entry"}


class Run:
    def __init__(self, run_id: str, store: Store, scenario: str | None = None,
                 use_ai: bool = False):
        """`scenario=None` starts an empty site that only receives live frames."""
        self.run_id = run_id
        self.store = store
        self.use_ai = use_ai
        self.pending = scenario_frames(scenario) if scenario else []
        self.total = len(self.pending)
        self.processed = 0
        self.clock = datetime(2026, 12, 17)
        self.memory = EntityMemory()
        self.rules = RuleEngine(load_site(), self.memory)
        self.lock = threading.Lock()

    def step(self) -> dict | None:
        """Process the next scenario frame, or return None when there are none left."""
        with self.lock:
            if not self.pending:
                return None
            result = self._process(self.pending[0])
            self.pending.pop(0)
            return result

    def add_live(self, clock: str, zone: str, text: str, altitude: float, battery: float) -> dict:
        """Process a frame typed by a user, at the next occurrence of HH:MM."""
        with self.lock:
            if self.pending:
                raise ValueError("Play the scenario to the end before sending your own frames.")
            ts = next_time(clock, self.clock)
            return self._process(
                make_frame(self.processed + 1, ts, zone, altitude, battery, text))

    def _process(self, frame: Frame) -> dict:
        t = frame.telemetry
        detections, detector = detect(frame, self.use_ai)
        seen, rows = [], []
        for d in detections:
            entity, new_visit = (None, False) if d.category == "hazard" else self.memory.observe(
                d, t.ts, t.zone, frame.frame_id)
            seen.append((d, entity, new_visit))
            label = entity.label if entity else d.type.capitalize()
            rows.append({
                "entity_id": entity.entity_id if entity else None, "category": d.category,
                "type": d.type, "label": label, "action": d.action, "count": d.count,
                "log": self._log(d, entity, new_visit, label, t),
            })
        alerts = self.rules.evaluate(frame, seen)
        self.store.save(self.run_id, frame, detector, rows, alerts)
        self.processed += 1
        self.total = max(self.total, self.processed)
        self.clock = t.ts
        return {
            "frame": {"frame_id": frame.frame_id, "ts": t.ts.isoformat(), "zone": t.zone,
                      "x": t.x, "y": t.y, "altitude_m": t.altitude_m,
                      "battery_pct": t.battery_pct, "description": frame.description,
                      "image": frame.image,
                      "detector": detector, "detections": rows},
            "alerts": [a.model_dump(mode="json") for a in alerts],
        }

    @staticmethod
    def _log(d: Detection, entity, new_visit: bool, label: str, t) -> str:
        line = f"{label} {PHRASES.get(d.action, d.action)} at {t.zone}, {t.ts:%H:%M}"
        if d.category == "vehicle" and new_visit and entity.visits_on(t.ts) > 1:
            line += f" (visit {entity.visits_on(t.ts)} today)"
        return line + "."
