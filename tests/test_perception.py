from drone_agent import perception
from drone_agent.perception import detect, parse_frame
from drone_agent.simulator import scenario_frames


def test_truck_attributes():
    [d] = parse_frame("Blue Ford F150 entering through the main gate.")
    assert (d.category, d.type, d.color, d.make_model, d.action) == (
        "vehicle", "truck", "blue", "Ford F150", "entering")


def test_person_clothing_and_action():
    [d] = parse_frame("Person in a dark hoodie climbing the perimeter fence.")
    assert (d.type, d.descriptor, d.action) == ("person", "dark hoodie", "climbing")


def test_actions_belong_to_the_nearest_object():
    van, courier = parse_frame("White van parked at the dock with a courier walking away.")
    assert (van.action, courier.action, courier.role) == ("parked", "moving", "courier")


def test_negated_objects_are_ignored():
    assert parse_frame("No people, vehicles or smoke visible.") == []
    assert parse_frame("Gate closed. No people or vehicles visible.") == []


def test_hazards_and_lookalikes():
    assert [d.type for d in parse_frame("Fire near the garage, smoke rising.")] == ["fire", "smoke"]
    assert [d.type for d in parse_frame("Fire truck parked in the fire lane.")] == ["truck"]


def test_count():
    assert parse_frame("Two workers walking.")[0].count == 2


def test_falls_back_when_claude_is_unavailable():
    detections, source = detect(scenario_frames("quiet_day")[0], use_claude=True)
    assert source == "offline" and detections[0].type == "truck"


def test_uses_claude_output_when_available(monkeypatch):
    monkeypatch.setattr(perception, "claude_frame", lambda f: [])
    assert detect(scenario_frames("quiet_day")[0], use_claude=True) == ([], "claude")
