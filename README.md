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

1. **Perception** turns each frame into typed detections, using Claude or an offline parser.
2. **Memory** links detections into people and vehicles with visits and time on site.
3. **Rules** decide alerts, so the same frames always give the same alerts.
4. **Index** stores every frame in SQLite, searchable by time, object, zone and text.
5. **Analyst** writes a one-sentence summary and answers questions, citing frames.

```mermaid
flowchart LR
    S[Simulator<br/>telemetry + frame text] --> P[Perception<br/>Claude or offline parser]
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
python -m drone_agent.cli day_and_night --query truck
python -m pytest
```

Scenarios: `day_and_night`, `emergency`, `quiet_day`.

It runs without an API key. To use Claude, set `ANTHROPIC_API_KEY` and add
`--detector claude`. Optional settings: `CLAUDE_MODEL` (default `claude-opus-5-6`) and
`DAILY_LLM_CALLS` (default 300).

## Limits

- Frames are text descriptions, not real video.
- People and vehicles are matched on appearance, so lookalikes can be merged.
- The offline parser only knows the words in its vocabulary.

## Status

The pipeline, index, command line and analyst are built. The dashboard, evaluation and
deployment are next.
