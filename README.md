# Drone Security Analyst

An agent that watches a property through a docked drone. It reads telemetry and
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
    S[Patrol<br/>simulated telemetry + frame text] --> P[Perception<br/>Gemini or offline parser]
    L[Frame typed in dashboard] --> P
    V[Real drone frames<br/>read once by Gemini, saved] --> M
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

| Patrol | Frames |
|---|---|
| `day_and_night`, `emergency`, `quiet_day` | Simulated text descriptions |
| `combined_day` | Real car park clips inside a simulated day |
| `real_footage` | Real clips only |

In the dashboard you can watch a patrol, search its frames, ask questions and send your own
frames through the same pipeline.

It runs without an API key. With `GOOGLE_API_KEY` in a `.env` file (a free-tier
[Gemini key](https://aistudio.google.com/apikey) is enough), Gemini writes the summary and
answers. To have it read the text frames too, tick the box in the dashboard or pass
`--detector gemini`. Optional settings: `GEMINI_MODELS` (tried in order, default
`gemini-helium,gemini-4-hydrogen,gemini-3.5-flash-lite`) and
`DAILY_LLM_CALLS` (default 300).

## Deploy

```bash
docker build -t drone-agent .
docker run -p 8000:8000 --env-file .env drone-agent
```

On a host such as Render, create a web service from this repository with the Docker runtime, set
`GOOGLE_API_KEY` as a secret and use `/api/health` as the health check. The container listens on
`PORT`. Run one instance. Patrols in progress are lost on a restart.

## Real footage

Gemini reads a whole clip in one request, so it can judge an action from the frames around it.
The saved readings are in `drone_agent/data/footage.json`, so replaying them needs no key. In one
clip the agent reports a car being forced open and a struggle with the driver. `combined_day` follows
that clip with a simulated gate frame, where the agent links the same car back to the incident.

Some dataset clips have their last frames numbered second. `footage.py` detects this from the
pictures and restores the order (13 of 37 clips).

To read more clips, place the dataset's `Images` and `Annotations` in a folder and run
`python -m drone_agent.footage <folder>`. It resumes where the free quota stopped it.

## Accuracy

Run `python -m drone_agent.evaluate` (add `--detector gemini` for the second Gemini column).
Measured in December 2026. AI behavior is not guaranteed and may vary.

**Real clips**, Gemini against the dataset's own labels: 11 clips, 116 frames. The three clips used
while writing the prompt are left out. 23 of the 37 clips have not been read yet.

| | Precision | Recall |
|---|---|---|
| Frame has a person | 85% | 100% |
| Frame has a bicycle | 91% | 40% |

The people count was exact in 60% of frames and within one in 91%. The labels are not perfect: in
one clip they leave out a driver who is visible in the car. They cover objects only, so alerts on
real clips were checked by eye.

**Reworded text**, 24 descriptions the parser was not written for:

| | Offline parser | Gemini (`gemini-3.5-flash-lite`) |
|---|---|---|
| Object precision | 89% | 84% |
| Object recall | 59% | 96% |
| Correct action | 19% | 88% |

## Limits

- Google may use what is sent to the free tier to improve its products, including frames and
  questions typed into a public demo.
- Run the server as one process: active patrols are held in memory.
- The real footage is sampled frames, about two seconds apart, not the original video. Anything
  that happens between two frames can be missed.
- Telemetry, times and zones are simulated for every patrol, including the real clips.
- People and vehicles are matched on appearance, so lookalikes can be merged.
- The offline parser only knows the words in its vocabulary.

## Dataset credit

Real frames come from the EPFL Mini-drone video dataset, taken from the sampled and labelled version
in the [UTA/UNT Aerial Dataset](https://utari.uta.edu/research/airborne-computing-networks/technical-documentation-and-tutorials/).
Small copies of the clips used in patrols are in `drone_agent/data/previews`.
[EPFL's terms](https://mmspg.epfl.ch/downloads/mini-drone) allow use and distribution "for research
purpose only"; the data "may not be commercially distributed".

> M. Bonetto, P. Korshunov, G. Ramponi, T. Ebrahimi, "Privacy in Mini-drone Based Video
> Surveillance", Workshop on De-identification for privacy protection in multimedia, Ljubljana, 2015.
