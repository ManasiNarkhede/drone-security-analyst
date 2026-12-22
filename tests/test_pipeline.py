import pytest

from drone_agent.pipeline import Run
from drone_agent.simulator import load_scenarios
from drone_agent.store import Store


def play(scenario):
    run = Run("t", Store(), scenario)
    results = []
    while r := run.step():
        results.append(r)
    return run, results


def live(*frames):
    """Send (time, zone, text) frames and return the alerts of each."""
    run = Run("t", Store())
    return run, [run.add_live(c, z, t, 40, 90)["alerts"] for c, z, t in frames]


def rules(alerts):
    return [a["rule"] for a in alerts]


@pytest.mark.parametrize("name", load_scenarios())
def test_scenario_raises_exactly_the_expected_alerts(name):
    run, _ = play(name)
    raised = [[a["frame_id"], a["rule"]] for a in run.store.alerts("t")]
    assert raised == load_scenarios()[name]["expected_alerts"]


def test_truck_logged_correctly():
    _, results = play("day_and_night")
    logs = [d["log"] for r in results for d in r["frame"]["detections"]]
    assert "Blue Ford F150 entering at main gate, 07:55." in logs
    assert "Blue Ford F150 entering at main gate, 12:00 (visit 2 today)." in logs


def test_truck_is_one_vehicle_with_two_visits():
    run, _ = play("day_and_night")
    [truck] = [e for e in run.memory.entities if e.label == "Blue Ford F150"]
    assert len(truck.visits) == 2 and len(truck.frames) == 6


def test_loitering_alert_at_midnight_links_earlier_vehicle():
    run, _ = play("day_and_night")
    [alert] = [a for a in run.store.alerts("t") if a["rule"] == "loitering"]
    assert alert["title"] == "Person in dark hoodie loitering at main gate, 00:01."
    assert "silver van" in alert["context"].lower() and "Not confirmed" in alert["context"]
    assert {4, 19, 20} <= set(alert["evidence"])


def test_same_behaviour_by_day_is_not_an_alert():
    _, alerts = live(("12:00", "main gate", "Person standing near the gate."),
                     ("12:03", "main gate", "Person standing near the gate."))
    assert alerts == [[], []]


def test_different_people_are_not_merged_into_a_loiterer():
    _, alerts = live(("23:00", "main gate", "Man in a red jacket standing at the gate."),
                     ("23:05", "main gate", "Man in a green jacket standing at the gate."))
    assert [rules(a) for a in alerts] == [["after_hours_person"], ["after_hours_person"]]


def test_repeat_alert_is_suppressed_until_severity_rises():
    _, alerts = live(("14:00", "garage", "Smoke rising."), ("14:02", "garage", "Smoke rising."),
                     ("14:03", "garage", "Fire spreading."))
    assert [[a["severity"] for a in x] for x in alerts] == [["high"], [], ["critical"]]


def test_uniform_does_not_excuse_a_night_time_climb():
    _, alerts = live(("02:00", "perimeter fence", "Worker climbing the fence."))
    assert rules(alerts[0]) == ["perimeter_breach"]


def test_parked_vehicle_seen_twice_is_one_visit():
    run, _ = live(("09:00", "garage", "Red van parked."), ("13:00", "garage", "Red van parked."))
    assert len(run.memory.entities[0].visits) == 1


def test_altitude_and_battery_alerts():
    run = Run("t", Store())
    result = run.add_live("10:00", "garage", "Garage closed.", 150, 10)
    assert rules(result["alerts"]) == ["low_battery", "altitude_limit"]


def test_live_frames_wait_for_the_scenario():
    with pytest.raises(ValueError):
        Run("t", Store(), "quiet_day").add_live("10:00", "garage", "Van.", 40, 90)


def test_vehicle_from_an_incident_is_flagged_elsewhere():
    _, alerts = live(("19:40", "parking lot", "Two men fighting. Silver Audi parked. Red van parked."),
                     ("19:42", "parking lot", "Silver Audi parked."),
                     ("19:44", "main gate", "Silver Audi leaving."),
                     ("19:45", "main gate", "White van leaving."))
    assert [rules(a) for a in alerts] == [["violence"], [], ["incident_vehicle"], []]


def test_one_fight_is_one_alert():
    _, alerts = live(("15:00", "garage", "Man in a red jacket fighting. Man in a blue coat fighting."))
    assert rules(alerts[0]) == ["violence"]
