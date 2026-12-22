import json

import httpx2
import pytest
from anthropic import Anthropic, DefaultHttpxClient

from drone_agent import analyst, llm
from drone_agent.perception import claude_frame
from drone_agent.pipeline import Run
from drone_agent.simulator import scenario_frames
from drone_agent.store import Store


@pytest.fixture
def run():
    r = Run("t", Store(), "day_and_night")
    while r.step():
        pass
    return r


def fake_claude(monkeypatch, *contents):
    """Serve canned API replies through the real SDK. Returns the requests it sent."""
    replies, sent = list(contents), []

    def handler(request):
        sent.append(json.loads(request.content))
        content = replies.pop(0)
        stop = "tool_use" if content[-1]["type"] == "tool_use" else "end_turn"
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": llm.MODEL,
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}})

    client = Anthropic(api_key="test", http_client=DefaultHttpxClient(
        transport=httpx2.MockTransport(handler)))
    monkeypatch.setattr(llm, "client", lambda: client)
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


def test_claude_answer_uses_the_index_and_drops_invented_citations(run, monkeypatch):
    sent = fake_claude(
        monkeypatch,
        [{"type": "tool_use", "id": "tu_1", "name": "search_frames", "input": {"obj": "truck"}}],
        [{"type": "text", "text": "The Ford entered twice [F2] [F9] [F99]."}])
    answer = analyst.ask(run, "How often did the truck enter?", [])
    assert answer == {"text": "The Ford entered twice [F2] [F9].", "engine": "claude",
                      "citations": [2, 9]}
    assert "Blue Ford F150 entering" in json.dumps(sent[1]["messages"][-1])


def test_claude_frame_analysis_is_parsed(monkeypatch):
    detection = {"category": "vehicle", "type": "truck", "color": "blue", "action": "entering"}
    sent = fake_claude(
        monkeypatch, [{"type": "text", "text": json.dumps({"detections": [detection]})}])
    [d] = claude_frame(scenario_frames("quiet_day")[0])
    assert (d.type, d.color) == ("truck", "blue")
    assert "<description>" in sent[0]["messages"][0]["content"]
