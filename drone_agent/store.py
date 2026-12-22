"""Frame index: SQLite tables for time, object and zone, plus FTS5 for free text."""

import json
import re
import sqlite3
import threading

from .models import Alert, Frame

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
  run_id TEXT, frame_id INTEGER, ts TEXT, zone TEXT, x REAL, y REAL,
  altitude_m REAL, battery_pct REAL, description TEXT, detector TEXT, image TEXT,
  PRIMARY KEY (run_id, frame_id));
CREATE INDEX IF NOT EXISTS frames_by_time ON frames (run_id, ts);
CREATE TABLE IF NOT EXISTS detections (
  run_id TEXT, frame_id INTEGER, entity_id TEXT, category TEXT, type TEXT,
  label TEXT, action TEXT, count INTEGER, log TEXT);
CREATE INDEX IF NOT EXISTS detections_by_frame ON detections (run_id, frame_id);
CREATE INDEX IF NOT EXISTS detections_by_type ON detections (run_id, type);
CREATE TABLE IF NOT EXISTS alerts (
  alert_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, frame_id INTEGER, ts TEXT,
  rule TEXT, severity TEXT, title TEXT, context TEXT, recommendation TEXT,
  entity_id TEXT, evidence TEXT);
CREATE INDEX IF NOT EXISTS alerts_by_run ON alerts (run_id, frame_id);
CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
  description, run_id UNINDEXED, frame_id UNINDEXED, tokenize='porter');
"""
TABLES = ("frames", "detections", "alerts", "frames_fts")


class Store:
    def __init__(self, path: str = ":memory:"):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._db.executescript(SCHEMA)

    def _rows(self, sql: str, args: list | tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args)]

    def save(self, run_id: str, frame: Frame, detector: str, detections: list[dict],
             alerts: list[Alert]) -> None:
        """Write one processed frame atomically and set the ids of its alerts."""
        t = frame.telemetry
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, frame.frame_id, t.ts.isoformat(), t.zone, t.x, t.y, t.altitude_m,
                 t.battery_pct, frame.description, detector, frame.image))
            self._db.execute("INSERT INTO frames_fts VALUES (?,?,?)",
                             (frame.description, run_id, frame.frame_id))
            self._db.executemany(
                "INSERT INTO detections VALUES (:run_id,:frame_id,:entity_id,:category,:type,"
                ":label,:action,:count,:log)",
                [{**d, "run_id": run_id, "frame_id": frame.frame_id} for d in detections])
            for a in alerts:
                a.alert_id = self._db.execute(
                    "INSERT INTO alerts (run_id,frame_id,ts,rule,severity,title,context,"
                    "recommendation,entity_id,evidence) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (run_id, a.frame_id, a.ts.isoformat(), a.rule, a.severity, a.title, a.context,
                     a.recommendation, a.entity_id, json.dumps(a.evidence))).lastrowid

    def search(self, run_id: str, obj: str = "", zone: str = "", text: str = "",
               start: str = "", end: str = "", limit: int = 200) -> list[dict]:
        """Frames matching every filter given. `start` and `end` are HH:MM.

        If start is later than end, the range is read as crossing midnight.
        """
        where, args = ["f.run_id = ?"], [run_id]
        if obj:
            # Match "trucks" and "blue truck" against type, category and label.
            for word in re.findall(r"\w+", obj.lower()):
                stem = {"people": "person", "vans": "van"}.get(word, word)
                stem = stem[:-1] if len(stem) > 3 and stem.endswith("s") else stem
                where.append(
                    "EXISTS (SELECT 1 FROM detections d WHERE d.run_id = f.run_id AND "
                    "d.frame_id = f.frame_id AND "
                    "(' ' || d.type || ' ' || d.category || ' ' || lower(d.label)) LIKE ?)")
                args.append(f"% {stem}%")
        if zone:
            where.append("f.zone = ?")
            args.append(zone.lower())
        words = re.findall(r"\w+", text)
        if words:
            where.append("f.frame_id IN (SELECT frame_id FROM frames_fts WHERE "
                         "frames_fts MATCH ? AND run_id = ?)")
            args += [" ".join(f'"{w}"' for w in words), run_id]
        clock = "substr(f.ts, 12, 5)"
        if start and end and start > end:
            where.append(f"({clock} >= ? OR {clock} <= ?)")
            args += [start, end]
        else:
            if start:
                where.append(f"{clock} >= ?")
                args.append(start)
            if end:
                where.append(f"{clock} <= ?")
                args.append(end)
        frames = self._rows(
            f"SELECT * FROM frames f WHERE {' AND '.join(where)} ORDER BY f.frame_id LIMIT ?",
            [*args, limit])
        for f in frames:
            f["detections"] = self._rows(
                "SELECT entity_id, category, type, label, action, count, log FROM detections "
                "WHERE run_id = ? AND frame_id = ?", (run_id, f["frame_id"]))
        return frames

    def alerts(self, run_id: str) -> list[dict]:
        rows = self._rows("SELECT * FROM alerts WHERE run_id = ? ORDER BY alert_id", (run_id,))
        for r in rows:
            r["evidence"] = json.loads(r["evidence"])
        return rows

    def delete_run(self, run_id: str) -> None:
        with self._lock, self._db:
            for table in TABLES:
                self._db.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))
