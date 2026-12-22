"""Entity memory: links detections across frames into people and vehicles with a history."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .models import Detection

SAME_STAY = timedelta(minutes=20)   # a longer gap restarts the time-in-zone clock
REENTRY = timedelta(minutes=5)      # a second "entering" sooner than this is the same visit


@dataclass
class Entity:
    entity_id: str
    category: str
    type: str
    role: str | None
    attrs: dict[str, str]
    first_seen: datetime
    last_seen: datetime
    zone: str
    zone_since: datetime
    visits: list[datetime]
    frames: list[int] = field(default_factory=list)
    count: int = 1
    gone: bool = False

    @property
    def label(self) -> str:
        if self.category == "person":
            noun = {"staff": "staff member", "courier": "courier"}.get(self.role or "", "person")
            if self.count > 1:
                noun = f"{self.count} " + ("people" if noun == "person" else noun + "s")
            worn = self.attrs.get("descriptor")
            text = f"{noun} in {worn}" if worn else noun
        else:
            make = self.attrs.get("make_model", "")
            noun = "" if " " in make else self.type
            text = " ".join(p for p in (self.attrs.get("color"), make, noun) if p)
        return text[0].upper() + text[1:]

    def dwell(self) -> timedelta:
        return self.last_seen - self.zone_since

    def visits_on(self, ts: datetime) -> int:
        return sum(v.date() == ts.date() for v in self.visits)

    def summary(self) -> dict:
        return {
            "entity_id": self.entity_id, "label": self.label, "category": self.category,
            "first_seen": self.first_seen.isoformat(), "last_seen": self.last_seen.isoformat(),
            "last_zone": self.zone, "visits": len(self.visits), "frames": self.frames,
        }


def _attrs(d: Detection) -> dict[str, str]:
    values = {"descriptor": d.descriptor} if d.category == "person" else {
        "color": d.color, "make_model": d.make_model, "plate": d.plate}
    return {k: v for k, v in values.items() if v}


def _agree(a: str, b: str) -> bool:
    a, b = a.lower(), b.lower()
    return a in b or b in a


class EntityMemory:
    def __init__(self) -> None:
        self.entities: list[Entity] = []

    def observe(self, d: Detection, ts: datetime, zone: str, frame_id: int) -> tuple[Entity, bool]:
        """Match or create the entity. Returns it and whether this sighting starts a visit."""
        attrs = _attrs(d)
        entity = self._match(d, attrs, ts, zone, frame_id)
        if entity is None:
            entity = Entity(
                entity_id=f"{d.category}-{len(self.entities) + 1}", category=d.category,
                type=d.type, role=d.role, attrs=attrs, first_seen=ts, last_seen=ts, zone=zone,
                zone_since=ts, visits=[ts], count=d.count)
            self.entities.append(entity)
            new_visit = True
        else:
            gap = ts - entity.last_seen
            new_visit = (entity.gone and d.action != "leaving") or (
                d.action == "entering" and gap >= REENTRY)
            if new_visit:
                entity.visits.append(ts)
            if new_visit or zone != entity.zone or gap > SAME_STAY:
                entity.zone_since = ts
            entity.attrs = {**attrs, **entity.attrs}
            entity.zone, entity.last_seen = zone, ts
        entity.gone = d.action == "leaving"
        entity.frames.append(frame_id)
        return entity, new_visit

    def _match(self, d: Detection, attrs: dict, ts: datetime, zone: str,
               frame_id: int) -> Entity | None:
        for e in sorted(self.entities, key=lambda e: e.last_seen, reverse=True):
            if (e.category, e.type, e.role) != (d.category, d.type, d.role):
                continue
            if frame_id in e.frames or (e.category == "person" and e.count != d.count):
                continue
            shared = attrs.keys() & e.attrs.keys()
            if "plate" in shared:
                if attrs["plate"] == e.attrs["plate"]:
                    return e
                continue
            if any(not _agree(attrs[k], e.attrs[k]) for k in shared):
                continue
            nearby = e.zone == zone and ts - e.last_seen <= SAME_STAY
            # Clothing only identifies a person within the same half day.
            recent = e.category != "person" or ts - e.last_seen <= timedelta(hours=12)
            if nearby or (shared and recent):
                return e
        return None
