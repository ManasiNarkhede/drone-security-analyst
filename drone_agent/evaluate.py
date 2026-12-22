"""Accuracy on data the rules and parser were not built around.

    python -m drone_agent.evaluate                      # saved footage readings + offline parser
    python -m drone_agent.evaluate --detector gemini    # also reads the text frames with Gemini
"""

import argparse
import json
import time
from datetime import datetime

from .perception import detect
from .simulator import DATA, load_footage, make_frame

PAUSE_S = 15  # wait after hitting the free per-minute limit
TRIES = 8
# These clips were looked at while writing the prompt, so they are left out of the score.
TRIAL_CLIPS = {"uav_000016", "uav_000027", "uav_000040"}


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def score_footage(footage: dict[str, dict]) -> dict:
    """Compare Gemini's counts with the dataset's own object labels, frame by frame."""
    shots = [s for clip, c in footage.items() if clip not in TRIAL_CLIPS for s in c["frames"]]
    result = {"clips": len(footage.keys() - TRIAL_CLIPS), "frames": len(shots)}
    for kind in ("people", "bicycles"):
        seen = [s for s in shots if s[kind]]
        real = [s for s in shots if s["labels"][kind]]
        both = sum(bool(s["labels"][kind]) for s in seen)
        result[kind] = {"precision": _ratio(both, len(seen)), "recall": _ratio(both, len(real)),
                        "frames_with_label": len(real)}
    gaps = [abs(s["people"] - s["labels"]["people"]) for s in shots]
    result["people"]["exact_count"] = _ratio(gaps.count(0), len(shots))
    result["people"]["within_one"] = _ratio(sum(g <= 1 for g in gaps), len(shots))
    result["vehicles_counted_vs_labelled"] = _ratio(
        sum(s["vehicles"] for s in shots), sum(s["labels"]["vehicles"] for s in shots))
    return result


def score_text(use_ai: bool) -> dict:
    """Object precision and recall, and action accuracy, on reworded descriptions."""
    cases = json.loads((DATA / "eval_frames.json").read_text(encoding="utf-8"))

    def run(text: str) -> list:
        frame = make_frame(1, datetime(2026, 12, 14, 12), "main gate", 40, 90, text)
        for _ in range(TRIES):
            detections, reader = detect(frame, use_ai)
            if not use_ai or reader == "gemini":
                return detections
            time.sleep(PAUSE_S)
        raise SystemExit("Gemini stayed unavailable. Not reporting a score mixed with the parser.")

    results = [(case, run(case[0])) for case in cases]
    hits = found = expected = actions = actions_right = 0
    misses = []
    for (text, types, action), detections in results:
        got = {d.type for d in detections}
        hits += len(got & set(types))
        found += len(got)
        expected += len(types)
        action_ok = action is None or any(d.action == action for d in detections)
        actions += action is not None
        actions_right += action is not None and action_ok
        if got != set(types) or not action_ok:
            misses.append({"text": text, "expected": [types, action],
                           "got": [[d.type, d.action] for d in detections]})
    return {"read_by": "gemini" if use_ai else "offline", "frames": len(cases),
            "object_precision": _ratio(hits, found), "object_recall": _ratio(hits, expected),
            "action_accuracy": _ratio(actions_right, actions), "misses": misses}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--detector", choices=["offline", "gemini"], default="offline")
    args = parser.parse_args()
    report = {"footage": score_footage(load_footage()),
              "text": score_text(args.detector == "gemini")}
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
