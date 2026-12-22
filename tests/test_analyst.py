import json

import httpx
import pytest
from google import genai
from google.genai import types

from drone_agent import analyst, llm
from drone_agent.perception import gemini_frame
from drone_agent.pipeline import Run
from drone_agent.simulator import scenario_frames
from drone_agent.store import Store


@pytest.fixture
def run():
    r = Run("t", Store(), "day_and_night")
    while r.step():
        pass
    return r


@pytest.fixture(scope="module")
def sdk():
    """One SDK client for the module, since building it takes seconds. Tests set the handler."""
    route = {}
    client = genai.Client(api_key="test", http_options=types.HttpOptions(
        httpx_client=httpx.Client(transport=httpx.MockTransport(lambda r: route["handler"](r))),
        retry_options=types.HttpRetryOptions(attempts=1)))
    return client, route


@pytest.fixture
def fake_gemini(sdk, monkeypatch):
    client, route = sdk
    monkeypatch.setattr(llm, "client", lambda: client)
    return lambda *replies: _serve(route, *replies)


def _serve(route, *replies):
    """Serve canned replies through the real SDK. Returns the requests it sent."""
    queue, sent = list(replies), []

    def handler(request):
        sent.append((str(request.url), json.loads(request.content)))
        part = queue.pop(0)
        if part is None:
            return httpx.Response(503, json={"error": {"code": 503, "message": "busy"}})
        return httpx.Response(200, json={"candidates": [
            {"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}]})

    route["handler"] = handler
    return sent


def test_offline_summary_leads_with_the_worst_alert(run):
    s = analyst.summarise(run)
    assert s["engine"] == "offline" and "climbing a barrier" in s["text"]


@pytest.mark.parametrize("question, expected", [
    ("What objects were in the video?", "blue ford f150"),
    ("How many times did the blue truck come in?", "2 visits"),
    ("Were there any alerts?", "loitering at main gate, 00:01"),
    ("What needs attention?", "Silver van"),
])
def test_offline_answers(run, question, expected):
    assert expected in analyst.ask(run, question, [])["text"]


def test_offline_answer_admits_no_match(run):
    assert "could not match" in analyst.ask(run, "Where is the giraffe?", [])["text"]


def test_gemini_answer_uses_the_index_and_drops_invented_citations(run, fake_gemini):
    sent = fake_gemini(
        {"functionCall": {"name": "search_frames", "args": {"obj": "truck"}}},
        {"text": "The Ford entered twice [F2, F9, F99]."})
    answer = analyst.ask(run, "How often did the truck enter?", [])
    assert answer == {"text": "The Ford entered twice [F2] [F9].", "engine": "gemini",
                      "citations": [2, 9]}
    assert "Blue Ford F150 entering" in json.dumps(sent[1][1]["contents"][-1])


def test_gemini_frame_analysis_is_parsed(fake_gemini):
    detection = {"category": "vehicle", "type": "truck", "color": "blue", "action": "entering"}
    sent = fake_gemini({"text": json.dumps({"detections": [detection]})})
    [d] = gemini_frame(scenario_frames("quiet_day")[0])
    assert (d.type, d.color) == ("truck", "blue")
    assert "<description>" in json.dumps(sent[0][1]["contents"])
    assert llm.MODELS[-1] in sent[0][0]


def test_busy_model_hands_over_to_the_next(run, fake_gemini):
    sent = fake_gemini(None, {"text": "All calm."})
    assert analyst.summarise(run) == {"text": "All calm.", "engine": "gemini"}
    assert [m in url for m, (url, _) in zip(llm.MODELS[:2], sent, strict=True)] == [True, True]


def test_offline_summary_when_every_model_is_busy(run, fake_gemini):
    fake_gemini(*[None] * len(llm.MODELS))
    assert analyst.summarise(run)["engine"] == "offline"


def test_daily_cap_stops_calls(run, fake_gemini, monkeypatch):
    sent = fake_gemini()
    monkeypatch.setattr(llm, "DAILY_CALL_LIMIT", 0)
    assert analyst.summarise(run)["engine"] == "offline" and sent == []


def test_identical_patrols_share_one_gemini_reply(run, fake_gemini):
    sent = fake_gemini({"text": "Two alerts."}, {"text": "A knife was seen."})
    assert [analyst.summarise(run)["text"] for _ in range(2)] == ["Two alerts."] * 2
    assert len(sent) == 1
    run.add_live("10:00", "garage", "Man with a knife.", 40, 90)
    assert analyst.summarise(run)["text"] == "A knife was seen."


def test_grouped_and_ranged_citations_are_checked_one_by_one(run, fake_gemini):
    fake_gemini({"text": "A van [F2, F4-F6] and a car [F7–99]."})
    answer = analyst.ask(run, "What was seen?", [])
    assert answer["text"] == "A van [F2] [F4] [F6] and a car [F7]."
    assert answer["citations"] == [2, 4, 6, 7]
