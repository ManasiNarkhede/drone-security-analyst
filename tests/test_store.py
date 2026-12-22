import pytest

from drone_agent.pipeline import Run
from drone_agent.store import Store


@pytest.fixture(scope="module")
def store():
    s = Store()
    for run_id, scenario in (("a", "day_and_night"), ("b", "emergency")):
        run = Run(run_id, s, scenario)
        while run.step():
            pass
    return s


def ids(frames):
    return [f["frame_id"] for f in frames]


def test_show_all_truck_events(store):
    assert ids(store.search("a", obj="trucks")) == [2, 3, 8, 9, 10, 16]
    assert ids(store.search("a", obj="blue truck")) == [2, 3, 8, 9, 10, 16]


def test_time_range_and_midnight_wrap(store):
    assert ids(store.search("a", start="12:00", end="13:45")) == [9, 10, 11]
    assert ids(store.search("a", start="23:30", end="00:05")) == [19, 20]


def test_zone_and_text(store):
    assert ids(store.search("a", zone="garage")) == [3, 10]
    assert ids(store.search("a", text="climb")) == [21]


def test_query_syntax_in_user_text_is_harmless(store):
    assert store.search("a", text='" OR * NEAR(') == []
    assert store.search("a", obj="'; DROP TABLE frames; --") == []
    assert len(store.search("a")) == 22


def test_runs_are_isolated_and_deletable(store):
    assert len(store.search("b", obj="van")) == 3
    store.delete_run("b")
    assert store.search("b") == [] and store.alerts("b") == [] and len(store.search("a")) == 22
