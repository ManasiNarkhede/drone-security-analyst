"""Terminal runner: python -m drone_agent.cli day_and_night --query truck"""

import argparse

from .pipeline import Run
from .simulator import load_scenarios
from .store import Store


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a drone patrol scenario.")
    parser.add_argument("scenario", choices=load_scenarios(), nargs="?", default="day_and_night")
    parser.add_argument("--detector", choices=["offline", "gemini"], default="offline")
    parser.add_argument("--db", default=":memory:", help="SQLite file to keep the index in")
    parser.add_argument("--query", help="afterwards, list frames containing this object")
    args = parser.parse_args()

    store = Store(args.db)
    store.delete_run(args.scenario)
    run = Run(args.scenario, store, args.scenario, args.detector == "gemini")
    while result := run.step():
        for d in result["frame"]["detections"]:
            print(f"LOG    {d['log']}")
        for a in result["alerts"]:
            print(f"ALERT  [{a['severity']}] {a['title']} {a['context']}")
            print(f"       -> {a['recommendation']}")
    if args.query:
        print(f"\nFrames with '{args.query}':")
        for f in store.search(run.run_id, obj=args.query):
            print(f"  F{f['frame_id']} {f['ts'][11:16]} {f['zone']}: {f['description']}")


if __name__ == "__main__":
    main()
