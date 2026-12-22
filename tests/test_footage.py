import pytest
from PIL import Image

from drone_agent import simulator
from drone_agent.evaluate import score_footage
from drone_agent.footage import in_time_order
from drone_agent.pipeline import Run
from drone_agent.simulator import load_scenarios, load_site
from drone_agent.store import Store

THIEF = {"category": "person", "type": "person", "descriptor": "yellow shirt"}


@pytest.fixture
def clip_scenario(monkeypatch):
    shots = [{"image": f"{i}.jpg", "description": text, "detections": [{**THIEF, "action": action}]}
             for i, (text, action) in enumerate([
                 ("A man in a yellow shirt runs to a car.", "moving"),
                 ("He pulls the driver out.", "fighting"),
                 ("He pulls the driver out.", "fighting")])]
    clip = {"clip": "c", "at": "19:40", "zone": "parking lot", "altitude": 30, "battery": 80}
    monkeypatch.setattr(simulator, "load_footage", lambda: {"c": {"frames": shots}})
    monkeypatch.setattr(simulator, "load_scenarios", lambda: {"mix": {
        "date": "2026-12-18",
        "frames": [["19:30", "main gate", 40, 85, "Red van entering."], clip,
                   ["19:50", "main gate", 40, 75, "Red van leaving."]]}})


def test_real_and_simulated_frames_share_one_patrol(clip_scenario):
    run = Run("t", Store(), "mix")
    frames = []
    while r := run.step():
        frames.append(r["frame"])
    assert [f["detector"] for f in frames] == ["offline", "image", "image", "image", "offline"]
    assert [f["image"] for f in frames] == [None, "c/0.jpg", "c/1.jpg", "c/2.jpg", None]
    assert frames[2]["ts"] == "2026-12-18T19:40:02"
    [alert] = run.store.alerts("t")
    assert (alert["frame_id"], alert["rule"], alert["severity"]) == (3, "violence", "critical")


def test_misnumbered_clip_is_put_back_in_time_order(tmp_path):
    # Eleven steadily brighter frames, saved under names that were sorted as text.
    for position, original in enumerate(sorted(range(1, 12), key=str)):
        Image.new("L", (32, 18), original * 20).save(tmp_path / f"{position:06d}.jpg")
    files = sorted(tmp_path.glob("*.jpg"))
    levels = [Image.open(p).getpixel((5, 5)) for p in in_time_order(files)]
    assert levels == sorted(levels)


def test_correct_clip_is_left_alone(tmp_path):
    for i in range(12):
        Image.new("L", (32, 18), i * 20).save(tmp_path / f"{i:06d}.jpg")
    files = sorted(tmp_path.glob("*.jpg"))
    assert in_time_order(files) == files


def test_scoring_against_labels():
    def shot(people, labelled):
        return {"people": people, "bicycles": 0, "vehicles": 1,
                "labels": {"people": labelled, "bicycles": 0, "vehicles": 2}}
    s = score_footage({"x": {"frames": [shot(1, 1), shot(2, 1), shot(1, 0), shot(0, 1)]}})
    assert s["people"]["precision"] == pytest.approx(2 / 3)
    assert s["people"]["recall"] == pytest.approx(2 / 3)
    assert s["people"]["exact_count"] == 0.25 and s["vehicles_counted_vs_labelled"] == 0.5


def test_scenarios_use_known_zones_and_clips():
    for scenario in load_scenarios().values():
        for entry in scenario["frames"]:
            zone = entry["zone"] if isinstance(entry, dict) else entry[1]
            assert zone in load_site()["zones"]
            assert isinstance(entry, list) or entry["clip"] in simulator.load_footage()
