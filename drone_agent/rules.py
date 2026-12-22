"""Alert rules. Deterministic on purpose: the same frames always give the same alerts."""

from collections.abc import Iterator
from datetime import datetime, time, timedelta

from .memory import Entity, EntityMemory
from .models import SEVERITY_RANK, Alert, Detection, Frame

COOLDOWN = timedelta(minutes=15)
LOITER_NIGHT = timedelta(minutes=3)
LOITER_DAY = timedelta(minutes=10)
REPEAT_VISITS = 3
SITE_WIDE = {"low_battery", "altitude_limit"}   # one alert, whatever the zone
PER_ZONE = {"violence"}                       # one alert, however many people
INCIDENTS = {"violence", "perimeter_breach", "weapon"}

# rule, severity, what happened, recommendation
Finding = tuple[str, str, str, str]


class RuleEngine:
    def __init__(self, site: dict, memory: EntityMemory):
        self.site = site
        self.memory = memory
        self._last: dict[tuple, tuple[datetime, int]] = {}
        self._at_incident: dict[str, tuple[str, datetime]] = {}   # vehicle -> zone, time

    def is_night(self, ts: datetime) -> bool:
        start = time.fromisoformat(self.site["after_hours"]["start"])
        end = time.fromisoformat(self.site["after_hours"]["end"])
        return ts.time() >= start or ts.time() < end

    def is_registered(self, e: Entity) -> bool:
        return e.label.lower() in self.site["registered_vehicles"]

    def evaluate(self, frame: Frame,
                 seen: list[tuple[Detection, Entity | None, bool]]) -> list[Alert]:
        t = frame.telemetry
        alerts = []
        for finding in self._telemetry(frame):
            self._add(alerts, frame, finding, None)
        for d, entity, new_visit in seen:
            if d.category == "hazard":
                findings = self._hazard(d)
            elif d.category == "person":
                findings = self._person(d, entity, t.ts, t.zone)
            elif d.category == "vehicle":
                findings = self._vehicle(d, entity, new_visit, t.ts, t.zone)
            else:
                findings = self._object(d, entity)
            # One object raises at most one alert per frame: the most severe.
            top = max(findings, key=lambda f: SEVERITY_RANK[f[1]], default=None)
            if top:
                self._add(alerts, frame, top, entity)
        if any(a.rule in INCIDENTS for a in alerts):
            for _, entity, _ in seen:
                if entity and entity.category == "vehicle":
                    self._at_incident[entity.entity_id] = (t.zone, t.ts)
        return alerts

    def _telemetry(self, frame: Frame) -> Iterator[Finding]:
        t = frame.telemetry
        if t.battery_pct < self.site["min_battery_pct"]:
            yield ("low_battery", "medium", f"Drone battery at {t.battery_pct:.0f}%",
                   "Return the drone to its dock and cover the area another way.")
        if t.altitude_m > self.site["max_altitude_m"]:
            yield ("altitude_limit", "medium", f"Drone at {t.altitude_m:.0f} m, above the limit",
                   "Bring the drone below the site altitude limit.")

    def _hazard(self, d: Detection) -> Iterator[Finding]:
        if d.type == "weapon":
            yield ("weapon", "critical", "Weapon visible",
                   "Call the police. Keep staff indoors and away from the area.")
        elif d.type == "fire":
            yield ("fire_or_smoke", "critical", "Fire",
                   "Call the fire service and evacuate the area.")
        else:
            yield ("fire_or_smoke", "high", "Smoke",
                   "Check from a safe distance and be ready to call the fire service.")

    def _person(self, d: Detection, e: Entity, ts: datetime, zone: str) -> Iterator[Finding]:
        night, visitor = self.is_night(ts), d.role is None
        if d.action == "lying":
            yield ("person_down", "critical", f"{e.label} on the ground",
                   "Call an ambulance and send the nearest first aider.")
        if d.action == "fighting":
            yield ("violence", "critical", f"{e.label} in a physical fight",
                   "Call the police and send security.")
        if d.action in ("climbing", "forcing") and (visitor or night):
            verb = "climbing a barrier" if d.action == "climbing" else "forcing entry"
            yield ("perimeter_breach", "critical", f"{e.label} {verb}",
                   "Send security now, call the police and keep the drone on them.")
        if not visitor:
            return
        if d.action == "prowling":
            yield ("suspicious_behaviour", "high" if night else "medium",
                   f"{e.label} behaving suspiciously around vehicles",
                   "Keep the drone on them and send someone to ask if they need help.")
        limit = LOITER_NIGHT if night else LOITER_DAY
        stayed = d.action in ("standing", "present") and e.dwell() >= limit
        if d.action == "loitering" or stayed:
            yield ("loitering", "high" if night else "medium", f"{e.label} loitering",
                   "Send security to speak to them and check the locks nearby." if night else
                   "Ask reception or security whether this person is expected.")
        restricted = self.site["zones"][zone]["restricted"]
        if night:
            yield ("after_hours_person", "high" if restricted else "medium",
                   f"{e.label} on site after hours",
                   "Send security to the area and keep the drone overhead." if restricted else
                   "Keep the drone on them and check whether anyone is expected.")
        elif restricted:
            yield ("restricted_zone", "medium", f"{e.label} in a restricted zone",
                   "Ask security to confirm whether they are authorised.")

    def _vehicle(self, d: Detection, e: Entity, new_visit: bool, ts: datetime,
                 zone: str) -> Iterator[Finding]:
        incident_zone, when = self._at_incident.get(e.entity_id, (zone, ts))
        if zone != incident_zone:
            yield ("incident_vehicle", "high",
                   f"{e.label}, seen at the {when:%H:%M} incident in the {incident_zone}, now",
                   "Note the plate and direction of travel and pass them to the police.")
        if self.is_registered(e):
            return
        visits = e.visits_on(ts)
        if new_visit and visits >= REPEAT_VISITS:
            yield ("repeat_unregistered_vehicle", "medium",
                   f"{e.label}, not registered, on visit {visits} today",
                   "Note the plate and ask staff whether they know the vehicle.")
        if self.is_night(ts):
            yield ("after_hours_vehicle", "medium", f"{e.label}, not registered, after hours",
                   "Read the plate and check whether a delivery is expected.")

    def _object(self, d: Detection, e: Entity) -> Iterator[Finding]:
        if d.category == "object" and (
                d.action == "unattended" or (d.type == "bag" and e.dwell() >= LOITER_DAY)):
            yield ("unattended_object", "medium", f"{e.label} left unattended",
                   "Keep people away and look for the owner before anyone touches it.")

    def _add(self, alerts: list[Alert], frame: Frame, finding: Finding, e: Entity | None) -> None:
        """Append the alert unless the same one was raised recently at this severity or higher."""
        rule, severity, what, recommendation = finding
        t = frame.telemetry
        key = (rule, None if rule in SITE_WIDE else t.zone,
               e.entity_id if e and rule not in PER_ZONE else None)
        rank = SEVERITY_RANK[severity]
        last = self._last.get(key)
        if last and t.ts - last[0] < COOLDOWN and rank <= last[1]:
            return
        self._last[key] = (t.ts, rank)
        context, evidence = self._context(frame, e)
        alerts.append(Alert(
            frame_id=frame.frame_id, ts=t.ts, rule=rule, severity=severity,
            title=f"{what} at {t.zone}, {t.ts:%H:%M}.", context=context,
            recommendation=recommendation, entity_id=e.entity_id if e else None,
            evidence=evidence))

    def _context(self, frame: Frame, e: Entity | None) -> tuple[str, list[int]]:
        """What memory knows about this alert, and the frames that back it up."""
        ts = frame.telemetry.ts
        if e is None:
            return "", [frame.frame_id]
        parts, evidence = [], list(e.frames)
        if len(e.frames) == 1:
            parts.append("First sighting.")
        elif e.category == "vehicle":
            times = ", ".join(f"{v:%H:%M}" for v in e.visits if v.date() == ts.date())
            parts.append(f"Arrived at {times} today.")
        else:
            parts.append(f"First seen {e.first_seen:%H:%M}, now in {len(e.frames)} frames.")
        if e.category == "person" and e.role is None and self.is_night(ts):
            for v in self.memory.entities:
                recent = [x for x in v.visits if ts - x <= timedelta(hours=24)]
                if v.category == "vehicle" and len(recent) >= 2 and not self.is_registered(v):
                    parts.append(f"Possibly related: {v.label.lower()}, not registered, made "
                                 f"{len(recent)} visits in the last 24 hours. Not confirmed.")
                    evidence += v.frames
        return " ".join(parts), sorted(set(evidence))
