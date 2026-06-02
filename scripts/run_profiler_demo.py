#!/usr/bin/env python3
"""Run the workload characterization profiler on a sample agent trace."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from agentserve_profiler.profiler import ProfilerConfig, run_profiler_analysis  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace",
        type=Path,
        default=REPO_ROOT / "examples" / "sample_agent_trace.jsonl",
        help="Unified raw event trace, existing trace.jsonl, or legacy profiler run directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "profiler" / "demo",
        help="Output run directory.",
    )
    parser.add_argument("--run-id", default="demo")
    parser.add_argument("--config", type=Path, help="Optional profiler YAML config.")
    args = parser.parse_args()

    config = ProfilerConfig.from_yaml(args.config) if args.config else ProfilerConfig()
    result = run_profiler_analysis(
        source=args.trace,
        output_dir=args.output,
        run_id=args.run_id,
        config=config,
    )
    print(f"profiler output: {result.run_dir}")
    print(f"report: {result.report}")
    print(f"timeline: {result.figures.get('timeline')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
