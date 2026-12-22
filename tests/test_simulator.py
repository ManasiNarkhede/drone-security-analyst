from datetime import datetime

from drone_agent.simulator import load_scenarios, next_time, scenario_frames


def test_every_scenario_is_time_ordered():
    for name in load_scenarios():
        times = [f.telemetry.ts for f in scenario_frames(name)]
        assert times == sorted(times)


def test_time_rolls_over_midnight():
    after = datetime(2026, 12, 14, 23, 58)
    assert next_time("00:01", after) == datetime(2026, 12, 15, 0, 1)
