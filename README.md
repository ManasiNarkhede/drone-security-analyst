# Drone Security Analyst

An agent that watches a property through a docked drone. It reads simulated telemetry and
video frames as they arrive, remembers people and vehicles across the whole video, raises
alerts with a recommended action, and answers questions about what it saw.

```
LOG    Blue Ford F150 entering at main gate, 12:00 (visit 2 today).
ALERT  [high] Person in dark hoodie loitering at main gate, 00:01.
       -> Send security to speak to them and check the locks nearby.
```

## How it works

1. **Perception** turns each frame into typed detections, using Gemini or an offline parser.
2. **Memory** links detections into people and vehicles with visits and time on site.
3. **Rules** decide alerts, so the same frames always give the same alerts.
4. **Index** stores every frame in SQLite, searchable by time, object, zone and text.
5. **Analyst** writes a one-sentence summary and answers questions, citing frames.

```mermaid
flowchart LR
    S[Simulator<br/>telemetry + frame text] --> P[Perception<br/>Gemini or offline parser]
    L[Frame typed in dashboard] --> P
    P -->|typed detections| M[Entity memory<br/>who, where, how long, how often]
    M --> R[Rule engine]
    S -->|battery, altitude| R
    M --> I[(SQLite index<br/>frames, detections, alerts, full text)]
    R --> I
    I --> D[Dashboard and CLI]
    I --> A[Analyst<br/>summary and Q&A]
    M --> A
    A --> D
```

## Run it

```bash
pip install -r requirements.txt
uvicorn drone_agent.app:app                              # dashboard at http://localhost:8000
python -m drone_agent.cli day_and_night --query truck    # same pipeline in the terminal
python -m pytest
```

Scenarios: `day_and_night`, `emergency`, `quiet_day`.

In the dashboard you can watch a patrol, search its frames, ask questions and send your own
frames through the same pipeline.

It runs without an API key. With `GOOGLE_API_KEY` in a `.env` file (a free-tier
[Gemini key](https://aistudio.google.com/apikey) is enough), Gemini writes the summary and answers; to have it read the frames too, tick the box in the dashboard or pass
`--detector gemini`. Optional settings: `GEMINI_MODELS` (tried in order, default
`gemini-4-hydrogen,gemini-3.5-flash-lite`) and
`DAILY_LLM_CALLS` (default 300).

## Limits

- Google may use what is sent to the free tier to improve its products, including frames and
  questions typed into a public demo.
- Run the server as one process: active patrols are held in memory.
- Frames are text descriptions, not real video.
- People and vehicles are matched on appearance, so lookalikes can be merged.
- The offline parser only knows the words in its vocabulary.

## Status

The pipeline, index, analyst, command line and dashboard are built. Evaluation and deployment
are next.
