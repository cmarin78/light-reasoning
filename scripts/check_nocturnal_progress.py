"""Inspects and reports overnight cognitive progress, dream loop cycles, and distilled concepts."""

import json
import urllib.request


def check_progress():
    print("================================================================================")
    print("                    SYNAP NOCTURNAL COGNITIVE PROGRESS REPORT                   ")
    print("================================================================================")

    # 1. Dream Loop Status
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/dream/status", timeout=5) as resp:
            dream_data = json.loads(resp.read().decode())
            print(f"Autonomous Dream Loop:")
            print(f"  • Status:           {dream_data.get('status')}")
            print(f"  • Cycles Completed: {dream_data.get('cycles_completed')}")
            print(f"  • Idle Seconds:     {dream_data.get('idle_seconds')} s")
            print(f"  • Is Idle:          {dream_data.get('is_idle')}")
    except Exception as exc:
        print(f"  ✗ Failed to fetch dream status: {exc}")

    print("--------------------------------------------------------------------------------")

    # 2. Curiosity Cues State
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/curiosity/cues", timeout=5) as resp:
            cues_data = json.loads(resp.read().decode())
            cues = cues_data.get("cues", [])
            pending = [c for c in cues if c.get("state") == "PENDING"]
            exploring = [c for c in cues if c.get("state") == "EXPLORING"]
            resolved = [c for c in cues if c.get("state") == "RESOLVED"]

            print(f"Curiosity Cues Breakdown (Total: {len(cues)}):")
            print(f"  • Pending Cues:     {len(pending)}")
            print(f"  • Exploring:        {len(exploring)}")
            print(f"  • Resolved:         {len(resolved)}")

            if resolved:
                print("\n  Latest Resolved Frontiers:")
                for c in resolved[-5:]:
                    print(f"    ✓ [{c.get('domain')}] {c.get('topic')[:65]}")
    except Exception as exc:
        print(f"  ✗ Failed to fetch curiosity cues: {exc}")

    print("--------------------------------------------------------------------------------")

    # 3. KùzuDB Graph Memory Stats
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/graph/stats", timeout=5) as resp:
            stats = json.loads(resp.read().decode())
            print(f"KùzuDB Relational & Procedural Graph Nodes:")
            print(f"  • Concepts:             {stats.get('concepts_count')}")
            print(f"  • Procedural Heuristics:{stats.get('heuristics_count')}")
            print(f"  • Decisions:            {stats.get('decisions_count')}")
            print(f"  • Episodic Events:      {stats.get('events_count')}")
            print(f"  • Universes:            {stats.get('universes_count')}")
    except Exception as exc:
        print(f"  ✗ Failed to fetch graph stats: {exc}")

    print("================================================================================")


if __name__ == "__main__":
    check_progress()
