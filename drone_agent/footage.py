"""Reads real drone frames with Gemini and saves the result, so patrols can replay them.

    python -m drone_agent.footage ../datasets            # all clips not read yet
    python -m drone_agent.footage ../datasets 16 40      # only these

Footage: EPFL Mini-drone video dataset, as sampled and labelled frames from the UTA/UNT Aerial
Dataset. Research use only. See the credits in README.md.
"""

import argparse
import io
import json
import logging
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import pairwise
from pathlib import Path

from google.genai import types
from PIL import Image, ImageChops, ImageStat
from pydantic import BaseModel, Field

from . import llm
from .models import Detection
from .simulator import DATA, load_footage, load_scenarios

RESULTS = DATA / "footage.json"
PREVIEWS = DATA / "previews"
PREVIEW_WIDTH = 400  # small enough that number plates cannot be read
VEHICLES = {"car", "truck", "bus"}
ROUNDS = 8           # passes over clips that failed because the free model was busy
PAUSE_S = 20
WORKERS = 2

PROMPT = """You are the perception stage of a drone security system. You receive frames from one \
drone clip of a car park, in time order, about two seconds apart. The drone may move or turn.

Return one entry per frame, in order.
- description: one or two plain sentences on what people and moving vehicles are doing in that \
frame, using the other frames to understand the action. Mention clothing and vehicle colours.
- people, vehicles, bicycles: how many you can see in that frame. Count parked and partly \
visible vehicles. Look carefully for people who are small, in shadow or between cars.
- detections: every person and bicycle, and any vehicle that is moving or that someone is \
interacting with. Leave out other parked vehicles. Describe the same person with the same \
descriptor in every frame.

For a person's action use "fighting" for a physical struggle, including pulling or pushing \
someone, "forcing" for breaking into or tampering with something, "prowling" only for clearly checking several cars, peering into them or \
hiding between them, and "lying" for a person on the ground. Someone walking to, entering, \
loading or repairing one car is ordinary: use "moving", "entering" or "standing". When unsure, \
choose the ordinary action. Do not guess who someone is."""


class FrameReading(BaseModel):
    description: str
    people: int
    vehicles: int
    bicycles: int
    detections: list[Detection]


class ClipReading(BaseModel):
    frames: list[FrameReading] = Field(description="One entry per frame, in the order given")


def _jpeg(path: Path, width: int) -> bytes:
    with Image.open(path) as im:
        im.thumbnail((width, width))
        out = io.BytesIO()
        im.convert("RGB").save(out, "JPEG", quality=85)
        return out.getvalue()


def in_time_order(images: list[Path]) -> list[Path]:
    """Undo the numbering fault in part of the dataset.

    Some clips were renumbered after sorting names as text (1, 10, 11, 2, 3...), which files the
    last frames second. Use the corrected order when neighbouring frames then look more alike.
    """
    as_text = sorted(range(len(images)), key=lambda i: str(i + 1))
    corrected = [images[as_text.index(i)] for i in range(len(images))]
    small = {}
    for path in images:
        with Image.open(path) as im:
            small[path] = im.convert("L").resize((160, 90))

    def jumps(order: list[Path]) -> float:
        return sum(ImageStat.Stat(ImageChops.difference(small[a], small[b])).mean[0]
                   for a, b in pairwise(order))

    return min(images, corrected, key=jumps)


def _labels(path: Path) -> dict[str, int]:
    names = Counter(o.findtext("name") for o in ET.parse(path).getroot().iter("object"))
    return {"people": names["person"], "bicycles": names["bicycle"],
            "vehicles": sum(names[v] for v in VEHICLES)}


def read_clip(dataset: Path, clip: str) -> dict:
    """Send the whole clip in one request, so actions can be judged across frames."""
    images = in_time_order(sorted((dataset / "Images" / clip).glob("*.jpg")))
    parts = []
    for i, path in enumerate(images, start=1):
        parts += [types.Part(text=f"Frame {i}"),
                  types.Part.from_bytes(data=_jpeg(path, 1280), mime_type="image/jpeg")]
    reply = llm.generate(parts, PROMPT, schema=ClipReading, timeout_s=150,
                         models=llm.MODELS[:1])
    if not isinstance(reply.parsed, ClipReading) or len(reply.parsed.frames) != len(images):
        raise llm.LLMUnavailable("reply did not cover every frame")
    return {
        "model": reply.model_version,
        "frames": [
            {"image": path.name, "labels": _labels(dataset / "Annotations" / clip
                                                   / f"{path.stem}.xml"),
             **frame.model_dump(exclude_defaults=True)}
            for path, frame in zip(images, reply.parsed.frames, strict=True)],
    }


def save_previews(dataset: Path) -> None:
    """Small copies of the clips that patrols use, for the dashboard."""
    clips = {e["clip"] for s in load_scenarios().values() for e in s["frames"]
             if isinstance(e, dict)}
    for clip in clips:
        (PREVIEWS / clip).mkdir(parents=True, exist_ok=True)
        for path in (dataset / "Images" / clip).glob("*.jpg"):
            (PREVIEWS / clip / path.name).write_bytes(_jpeg(path, PREVIEW_WIDTH))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("clips", nargs="*", type=int)
    args = parser.parse_args()
    logging.basicConfig(format="  %(message).200s")

    footage = load_footage()
    wanted = [f"uav_{n:06d}" for n in args.clips] or [
        c for c in sorted(p.name for p in (args.dataset / "Images").iterdir()) if c not in footage]
    used_up = False
    for attempt in range(ROUNDS):
        if used_up or not wanted:
            break
        if attempt:
            time.sleep(PAUSE_S)
        with ThreadPoolExecutor(WORKERS) as pool:
            jobs = {pool.submit(read_clip, args.dataset, clip): clip for clip in wanted}
            for job in as_completed(jobs):
                clip = jobs[job]
                try:
                    footage[clip] = job.result()
                except llm.LLMUnavailable as e:
                    used_up = used_up or "PerDay" in str(e)
                    continue
                wanted.remove(clip)
                RESULTS.write_text(
                    json.dumps(dict(sorted(footage.items())), indent=1), encoding="utf-8")
                print(f"{clip}: {len(footage[clip]['frames'])} frames", flush=True)
    if wanted:
        print("Not read, run again later:", ", ".join(wanted))
    save_previews(args.dataset)


if __name__ == "__main__":
    main()
