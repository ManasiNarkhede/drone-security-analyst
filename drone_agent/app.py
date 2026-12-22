"""HTTP API and dashboard. Run as a single process: active runs are held in memory."""

import os
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import analyst, llm
from .pipeline import Run
from .simulator import DATA, load_scenarios, load_site
from .store import Store

MAX_RUNS = 200
SKIP_SECONDS = 3   # longest one skip request works before reporting back
CLOCK = r"^([01]\d|2[0-3]):[0-5]\d$"
OptionalClock = Annotated[str, Query(pattern=r"^$|" + CLOCK)]
Zone = Literal[tuple(load_site()["zones"])]

app = FastAPI(title="Drone Security Analyst")
app.mount("/previews", StaticFiles(directory=DATA / "previews", check_dir=False))
store = Store(os.getenv("DB_PATH", ":memory:"))
runs: OrderedDict[str, Run] = OrderedDict()
chats: dict[str, list[dict]] = {}
runs_lock = threading.Lock()


class NewRun(BaseModel):
    scenario: str | None = None
    use_ai: bool = False


class LiveFrame(BaseModel):
    time: str = Field(pattern=CLOCK)
    zone: Zone
    description: str = Field(min_length=3, max_length=300)
    altitude_m: float = Field(40, ge=0, le=500)
    battery_pct: float = Field(90, ge=0, le=100)


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=500)


def get_run(run_id: str) -> Run:
    with runs_lock:
        if run_id not in runs:
            raise HTTPException(404, "This session has expired. Start the patrol again.")
        runs.move_to_end(run_id)
        return runs[run_id]


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.api_route("/api/health", methods=["GET", "HEAD"])   # uptime monitors often send HEAD
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/config")
def config() -> dict:
    return {
        "site": load_site(), "ai": llm.enabled(),
        "scenarios": [{"id": k, "title": v["title"]} for k, v in load_scenarios().items()],
    }


@app.post("/api/runs", status_code=201)
def create_run(body: NewRun) -> dict:
    if body.scenario is not None and body.scenario not in load_scenarios():
        raise HTTPException(422, "Unknown scenario.")
    run = Run(uuid.uuid4().hex, store, body.scenario, body.use_ai and llm.enabled())
    with runs_lock:
        runs[run.run_id] = run
        chats[run.run_id] = []
        while len(runs) > MAX_RUNS:
            old, _ = runs.popitem(last=False)
            chats.pop(old, None)
            store.delete_run(old)
    return {"run_id": run.run_id, "total": run.total}


@app.post("/api/runs/{run_id}/step")
def step(run_id: str) -> dict:
    run = get_run(run_id)
    result = run.step()
    return {"result": result, "done": not run.pending}


@app.post("/api/runs/{run_id}/skip")
def skip(run_id: str) -> dict:
    """Process many frames in one request. Call again until `done`."""
    run = get_run(run_id)
    results, deadline = [], time.monotonic() + SKIP_SECONDS
    while time.monotonic() < deadline and (result := run.step()):
        results.append(result)
    return {"results": results, "done": not run.pending}


@app.post("/api/runs/{run_id}/frames", status_code=201)
def add_frame(run_id: str, body: LiveFrame) -> dict:
    try:
        return get_run(run_id).add_live(
            body.time, body.zone, body.description, body.altitude_m, body.battery_pct)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e


@app.get("/api/runs/{run_id}/frames")
def frames(run_id: str, obj: Annotated[str, Query(max_length=100)] = "",
           zone: Annotated[str, Query(max_length=50)] = "",
           text: Annotated[str, Query(max_length=100)] = "",
           start: OptionalClock = "", end: OptionalClock = "") -> list[dict]:
    return store.search(get_run(run_id).run_id, obj, zone, text, start, end)


@app.get("/api/runs/{run_id}/entities")
def entities(run_id: str) -> list[dict]:
    return [e.summary() for e in get_run(run_id).memory.entities]


@app.post("/api/runs/{run_id}/summary")
def summary(run_id: str) -> dict:
    return analyst.summarise(get_run(run_id))


@app.post("/api/runs/{run_id}/ask")
def ask(run_id: str, body: Question) -> dict:
    run = get_run(run_id)
    history = chats.get(run_id, [])
    answer = analyst.ask(run, body.question, history[-10:])
    history += [{"role": "user", "content": body.question},
                {"role": "assistant", "content": answer["text"]}]
    return answer
