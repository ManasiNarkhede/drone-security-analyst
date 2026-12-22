"""Turns scenario files into a time-ordered stream of telemetry and frames.

A scenario entry is either a simulated frame, [time, zone, altitude, battery, text], or a real
clip, {"clip": name, "at": time, "zone": ..., "altitude": ..., "battery": ...}. Telemetry is
always simulated.
"""

import json
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path

from .models import Detection, Frame, Telemetry

DATA = Path(__file__).parent / "data"
CLIP_FRAME_GAP = timedelta(seconds=2)


@cache
def load_site() -> dict:
    return json.loads((DATA / "site.json").read_text(encoding="utf-8"))


@cache
def load_scenarios() -> dict[str, dict]:
    files = sorted((DATA / "scenarios").glob("*.json"))
    return {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in files}


@cache
def load_footage() -> dict[str, dict]:
    """Real clips already read by Gemini. See footage.py."""
    path = DATA / "footage.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def next_time(clock: str, after: datetime) -> datetime:
    """First moment at or after `after` with this HH:MM, rolling over midnight."""
    hour, minute = map(int, clock.split(":"))
    ts = after.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return ts if ts >= after else ts + timedelta(days=1)


def make_frame(
    frame_id: int, ts: datetime, zone: str, altitude: float, battery: float, text: str
) -> Frame:
    area = load_site()["zones"][zone]
    return Frame(
        frame_id=frame_id,
        telemetry=Telemetry(
            ts=ts, zone=zone, altitude_m=altitude, battery_pct=battery,
            x=area["x"] + area["w"] / 2, y=area["y"] + area["h"] / 2,
        ),
        description=text,
    )


def scenario_frames(name: str) -> list[Frame]:
    scenario = load_scenarios()[name]
    ts = datetime.fromisoformat(scenario["date"])
    frames = []
    for entry in scenario["frames"]:
        if isinstance(entry, list):
            clock, zone, altitude, battery, text = entry
            ts = next_time(clock, ts)
            frames.append(make_frame(len(frames) + 1, ts, zone, altitude, battery, text))
            continue
        ts = next_time(entry["at"], ts)
        for shot in load_footage()[entry["clip"]]["frames"]:
            frame = make_frame(len(frames) + 1, ts, entry["zone"], entry["altitude"],
                               entry["battery"], shot["description"])
            frame.image = f"{entry['clip']}/{shot['image']}"
            frame.detections = [Detection(**d) for d in shot["detections"]]
            frames.append(frame)
            ts += CLIP_FRAME_GAP
    return frames
