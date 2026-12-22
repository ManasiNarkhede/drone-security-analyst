import pytest
from fastapi.testclient import TestClient

from drone_agent import app as app_module

client = TestClient(app_module.app)


def start(scenario=None):
    return client.post("/api/runs", json={"scenario": scenario}).json()["run_id"]


def test_full_session():
    run = start("emergency")
    done = False
    while not done:
        done = client.post(f"/api/runs/{run}/step").json()["done"]
    assert len(client.get(f"/api/runs/{run}/frames", params={"obj": "van"}).json()) == 3
    assert "alerts across 8 frames" in client.post(f"/api/runs/{run}/summary").json()["text"]
    answer = client.post(f"/api/runs/{run}/ask", json={"question": "Any alerts?"}).json()
    assert 5 in answer["citations"]
    live = client.post(f"/api/runs/{run}/frames", json={
        "time": "14:30", "zone": "garage", "description": "Man with a knife near the garage."})
    assert live.status_code == 201
    assert live.json()["alerts"][0]["rule"] == "weapon"


@pytest.mark.parametrize("change", [{"time": "25:00"}, {"zone": "moon"}, {"description": ""}])
def test_invalid_live_frames_are_rejected(change):
    body = {"time": "10:00", "zone": "garage", "description": "Red van."} | change
    assert client.post(f"/api/runs/{start()}/frames", json=body).status_code == 422


def test_live_frame_during_playback_is_refused():
    body = {"time": "10:00", "zone": "garage", "description": "Red van."}
    assert client.post(f"/api/runs/{start('quiet_day')}/frames", json=body).status_code == 409


def test_unknown_run_and_scenario():
    assert client.post("/api/runs/nope/step").status_code == 404
    assert client.post("/api/runs", json={"scenario": "nope"}).status_code == 422


def test_old_runs_are_evicted(monkeypatch):
    monkeypatch.setattr(app_module, "MAX_RUNS", 1)
    old = start()
    start()
    assert client.post(f"/api/runs/{old}/step").status_code == 404


def test_skip_gives_the_same_alerts_as_stepping():
    run, results, done = start("real_footage"), [], False
    client.post(f"/api/runs/{run}/step")
    while not done:
        reply = client.post(f"/api/runs/{run}/skip").json()
        results += reply["results"]
        done = reply["done"]
    assert [r["frame"]["frame_id"] for r in results] == list(range(2, 63))
    assert [a["rule"] for r in results for a in r["alerts"]] == ["person_down", "violence"]


def test_skip_reports_back_when_time_is_up(monkeypatch):
    monkeypatch.setattr(app_module, "SKIP_SECONDS", 0)
    assert client.post(f"/api/runs/{start('quiet_day')}/skip").json() == {
        "results": [], "done": False}


def test_health_accepts_uptime_monitors():
    assert client.head("/api/health").status_code == client.get("/api/health").status_code == 200
