#!/usr/bin/env python3
"""Run tau-bench/tau2-bench and convert official results into profiler artifacts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentserve_profiler.io import write_json, write_jsonl  # noqa: E402
from agentserve_profiler.profiler.event_recorder import ProfilerConfig  # noqa: E402
from agentserve_profiler.profiler.event_schema import ProfilerEvent  # noqa: E402
from agentserve_profiler.profiler.pipeline import run_profiler_analysis  # noqa: E402
from agentserve_profiler.profiler.sglang_log_parser import parse_sglang_log_events  # noqa: E402


DEFAULT_TAU_DIR = ROOT / "benchmarks" / "external" / "tau2-bench"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run official tau2-bench full tasks and build profiler output."
    )
    parser.add_argument("--tau-dir", type=Path, default=DEFAULT_TAU_DIR)
    parser.add_argument(
        "--domains",
        nargs="+",
        default=["airline", "retail"],
        help="Default is original tau-bench style domains: airline retail.",
    )
    parser.add_argument("--task-split-name", default="base")
    parser.add_argument("--num-tasks", type=int)
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument("--max-concurrency", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--agent", default="llm_agent")
    parser.add_argument("--user", default="user_simulator")
    parser.add_argument("--agent-llm", default=os.environ.get("MODEL_NAME") or "gpt-4.1-2025-04-14")
    parser.add_argument("--user-llm")
    parser.add_argument("--agent-llm-args", default='{"temperature": 0.0}')
    parser.add_argument("--user-llm-args", default='{"temperature": 0.0}')
    parser.add_argument(
        "--retrieval-config",
        default=None,
        help="Optional retrieval config for banking_knowledge, e.g. no_knowledge.",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "profiler")
    parser.add_argument("--save-prefix", default=None)
    parser.add_argument("--convert-only", nargs="*", default=None)
    parser.add_argument(
        "--sglang-log",
        nargs="*",
        type=Path,
        default=None,
        help="Optional SGLang server logs to convert into batch-level KV/cache telemetry.",
    )
    parser.add_argument("--allow-missing-credentials", action="store_true")
    parser.add_argument("--no-execute", action="store_true")
    args = parser.parse_args()

    run_id = args.run_id or f"tau2-full-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    preflight = check_preflight(args)
    (run_dir / "preflight.json").write_text(
        json.dumps(preflight, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if not preflight["ok"] and not args.allow_missing_credentials:
        print(f"preflight failed: {run_dir / 'preflight.json'}", file=sys.stderr)
        return 2

    result_paths: list[Path] = []
    command_log: list[dict[str, Any]] = []
    if args.convert_only:
        result_paths = [Path(item) for item in args.convert_only]
    elif not args.no_execute:
        for domain in args.domains:
            save_to = args.save_prefix or f"{run_id}-{domain}"
            if len(args.domains) > 1 or args.save_prefix is None:
                save_to = f"{save_to}" if save_to.endswith(domain) else f"{save_to}-{domain}"
            cmd = build_tau2_command(args, domain, save_to)
            entry = {"domain": domain, "save_to": save_to, "command": cmd}
            try:
                completed = run(cmd, cwd=args.tau_dir)
                entry["returncode"] = completed.returncode
                entry["output_tail"] = tail(completed.stdout)
            except subprocess.CalledProcessError as exc:
                entry["returncode"] = exc.returncode
                entry["output_tail"] = tail(exc.stdout or "")
                command_log.append(entry)
                write_json(run_dir / "tau2_command_log.json", command_log)
                print(f"tau2 run failed for {domain}: {run_dir / 'tau2_command_log.json'}", file=sys.stderr)
                return exc.returncode
            command_log.append(entry)
            result_paths.append(args.tau_dir / "data" / "simulations" / save_to / "results.json")
    else:
        print("no execution requested; preflight only")

    write_json(run_dir / "tau2_command_log.json", command_log)
    if not result_paths:
        return 0

    raw_events = tau2_results_to_events(result_paths, run_id=run_id)
    config = ProfilerConfig(
        run_id=run_id,
        model=args.agent_llm,
        backend="tau2-bench",
        dataset="tau-bench",
    )
    raw_events.extend(
        load_sglang_events(
            args=args,
            run_dir=run_dir,
            run_id=run_id,
            base_events=raw_events,
            config=config,
        )
    )
    raw_events = sorted(raw_events, key=lambda event: (event.ts, event.task_id, event.event_type))
    raw_path = run_dir / "raw_events.jsonl"
    write_jsonl(raw_path, (event.to_dict() for event in raw_events))
    result = run_profiler_analysis(source=raw_path, output_dir=run_dir, run_id=run_id, config=config)
    print(f"profiler run: {result.run_dir}")
    print(f"report: {result.report}")
    print(f"timeline: {result.figures.get('timeline')}")
    return 0


def load_sglang_events(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    run_id: str,
    base_events: list[ProfilerEvent],
    config: ProfilerConfig,
) -> list[ProfilerEvent]:
    log_paths = _sglang_log_paths(args, run_dir)
    if not log_paths:
        return []
    start_ts = min((event.ts for event in base_events), default=None)
    end_ts = max((event.ts for event in base_events), default=None)
    events = parse_sglang_log_events(
        log_paths,
        run_id=run_id,
        kv_bytes_per_token=config.kv_bytes_per_token,
        start_ts=start_ts,
        end_ts=end_ts,
    )
    print(f"sglang log telemetry: {len(events)} events from {len(log_paths)} log file(s)")
    return events


def _sglang_log_paths(args: argparse.Namespace, run_dir: Path) -> list[Path]:
    explicit = args.sglang_log
    if explicit is not None:
        return [path for item in explicit for path in sorted(Path(item).parent.glob(Path(item).name))]
    server_dir = run_dir / "server"
    return sorted(server_dir.glob("*.log")) if server_dir.exists() else []


def check_preflight(args: argparse.Namespace) -> dict[str, Any]:
    tau2_cli = args.tau_dir / ".venv" / "bin" / "tau2"
    keys = {
        "OPENAI_API_KEY": bool(os.environ.get("OPENAI_API_KEY")),
        "ANTHROPIC_API_KEY": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "OPENROUTER_API_KEY": bool(os.environ.get("OPENROUTER_API_KEY")),
        "OPENAI_BASE_URL": bool(os.environ.get("OPENAI_BASE_URL")),
        "LITELLM_PROXY_API_BASE": bool(os.environ.get("LITELLM_PROXY_API_BASE")),
    }
    has_model_route = any(keys.values())
    problems: list[str] = []
    if not tau2_cli.exists():
        problems.append(f"missing tau2 CLI: {tau2_cli}")
    if not has_model_route:
        problems.append(
            "no model credentials or OpenAI-compatible base URL found; set OPENAI_API_KEY, "
            "ANTHROPIC_API_KEY, OPENROUTER_API_KEY, OPENAI_BASE_URL, or LITELLM_PROXY_API_BASE"
        )
    return {
        "ok": not problems,
        "tau_dir": str(args.tau_dir),
        "tau2_cli": str(tau2_cli),
        "domains": args.domains,
        "agent_llm": args.agent_llm,
        "user_llm": args.user_llm or args.agent_llm,
        "env": keys,
        "problems": problems,
    }


def build_tau2_command(args: argparse.Namespace, domain: str, save_to: str) -> list[str]:
    cmd = [
        str(args.tau_dir / ".venv" / "bin" / "tau2"),
        "run",
        "--domain",
        domain,
        "--agent",
        args.agent,
        "--user",
        args.user,
        "--agent-llm",
        args.agent_llm,
        "--user-llm",
        args.user_llm or args.agent_llm,
        "--agent-llm-args",
        args.agent_llm_args,
        "--user-llm-args",
        args.user_llm_args,
        "--task-split-name",
        args.task_split_name,
        "--num-trials",
        str(args.num_trials),
        "--max-concurrency",
        str(args.max_concurrency),
        "--max-steps",
        str(args.max_steps),
        "--save-to",
        save_to,
        "--auto-resume",
        "--verbose-logs",
        "--llm-log-mode",
        "latest",
    ]
    if args.num_tasks is not None:
        cmd.extend(["--num-tasks", str(args.num_tasks)])
    if args.timeout is not None:
        cmd.extend(["--timeout", str(args.timeout)])
    if domain == "banking_knowledge" and args.retrieval_config:
        cmd.extend(["--retrieval-config", args.retrieval_config])
    return cmd


def tau2_results_to_events(paths: list[Path], *, run_id: str) -> list[ProfilerEvent]:
    events: list[ProfilerEvent] = []
    for path in paths:
        results = load_tau2_results(path)
        info = results.get("info") or {}
        domain = ((info.get("environment_info") or {}).get("domain_name") or path.parent.name)
        agent_info = info.get("agent_info") or {}
        user_info = info.get("user_info") or {}
        model_by_role = {
            "assistant": agent_info.get("llm"),
            "user": user_info.get("llm"),
        }
        for sim in results.get("simulations") or []:
            raw_task_id = str(sim.get("task_id") or sim.get("id") or "unknown")
            raw_sim_id = str(sim.get("id") or raw_task_id)
            task_id = f"{domain}:{raw_task_id}"
            sim_id = f"{domain}:{raw_sim_id}"
            start = parse_ts(sim.get("start_time") or sim.get("timestamp"))
            end = parse_ts(sim.get("end_time")) or (start + float(sim.get("duration") or 0.0))
            events.append(event("task_arrive", start, task_id, run_id, sim_id, metadata={"domain": domain}))
            events.append(event("task_admit", start, task_id, run_id, sim_id, metadata={"domain": domain}))
            tool_starts: dict[str, tuple[float, str]] = {}
            for idx, msg in enumerate(sim.get("messages") or []):
                role = msg.get("role")
                msg_ts = parse_ts(msg.get("timestamp")) or start
                turn_id = int_or_none(msg.get("turn_idx")) or idx
                usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
                gen_s = float_or_none(msg.get("generation_time_seconds"))
                if role in {"assistant", "user"} and (gen_s is not None or usage):
                    events.extend(llm_events(
                        task_id=task_id,
                        run_id=run_id,
                        request_id=f"{sim_id}:{role}:{turn_id}",
                        end_ts=msg_ts,
                        generation_seconds=gen_s,
                        usage=usage,
                        role=role,
                        model=model_by_role.get(role),
                        domain=domain,
                        turn_id=turn_id,
                        output_kind="tool_call" if msg.get("tool_calls") else "message",
                    ))
                for tool_call in msg.get("tool_calls") or []:
                    tool_id = str(tool_call.get("id") or f"{sim_id}:tool:{idx}")
                    tool_name = str(tool_call.get("name") or "unknown")
                    tool_starts[tool_id] = (msg_ts, tool_name)
                    events.append(
                        event(
                            "tool_call_start",
                            msg_ts,
                            task_id,
                            run_id,
                            sim_id,
                            turn_id=turn_id,
                            tool_name=tool_name,
                            metadata={"domain": domain, "requestor": tool_call.get("requestor")},
                        )
                    )
                if role == "tool":
                    tool_id = str(msg.get("id") or "")
                    start_ts, tool_name = tool_starts.get(tool_id, (msg_ts, "unknown"))
                    returned_context_tokens = estimate_text_tokens(msg.get("content"))
                    events.append(
                        event(
                            "tool_call_end",
                            msg_ts,
                            task_id,
                            run_id,
                            sim_id,
                            turn_id=turn_id,
                            tool_name=tool_name,
                            token_len=returned_context_tokens,
                            metadata={
                                "domain": domain,
                                "tool_call_id": tool_id,
                                "duration_s": max(0.0, msg_ts - start_ts),
                                "error": msg.get("error"),
                                "is_error": bool(msg.get("error")),
                                "returned_context_tokens": returned_context_tokens,
                                "returned_context_chars": len(str(msg.get("content") or "")),
                            },
                        )
                    )
                    events.append(
                        event(
                            "task_resume",
                            msg_ts,
                            task_id,
                            run_id,
                            sim_id,
                            turn_id=turn_id,
                            metadata={"domain": domain, "after_tool": tool_name},
                        )
                    )
            events.append(
                event(
                    "task_finish",
                    end,
                    task_id,
                    run_id,
                    sim_id,
                    metadata={
                        "domain": domain,
                        "duration": sim.get("duration"),
                        "termination_reason": sim.get("termination_reason"),
                        "reward": ((sim.get("reward_info") or {}).get("reward")),
                    },
                )
            )
    return sorted(events, key=lambda item: item.ts)


def llm_events(
    *,
    task_id: str,
    run_id: str,
    request_id: str,
    end_ts: float,
    generation_seconds: float | None,
    usage: dict[str, Any],
    role: str,
    model: str | None,
    domain: str,
    turn_id: int,
    output_kind: str,
) -> list[ProfilerEvent]:
    input_tokens = token_value(usage, "prompt_tokens", "input_tokens")
    output_tokens = token_value(usage, "completion_tokens", "output_tokens")
    duration = max(0.0, generation_seconds or 0.0)
    start = end_ts - duration
    prefill = duration * 0.3 if duration else 0.0
    prefill_end = start + prefill
    base = {
        "role": role,
        "model": model,
        "domain": domain,
        "output_kind": output_kind,
        "estimated_stage_split": generation_seconds is not None,
    }
    return [
        event("llm_prefill_start", start, task_id, run_id, request_id, turn_id=turn_id, input_tokens=input_tokens, metadata=base),
        event("llm_prefill_end", prefill_end, task_id, run_id, request_id, turn_id=turn_id, input_tokens=input_tokens, metadata=base),
        event("decode_start", prefill_end, task_id, run_id, request_id, turn_id=turn_id, output_tokens=0, metadata=base),
        event("decode_end", end_ts, task_id, run_id, request_id, turn_id=turn_id, input_tokens=input_tokens, output_tokens=output_tokens, metadata=base),
    ]


def event(
    event_type: str,
    ts: float,
    task_id: str,
    run_id: str,
    request_id: str | None,
    *,
    turn_id: int | None = None,
    tool_name: str | None = None,
    token_len: int | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> ProfilerEvent:
    return ProfilerEvent(
        ts=ts,
        event_type=event_type,
        task_id=task_id,
        request_id=request_id,
        agent_id=task_id,
        turn_id=turn_id,
        tool_name=tool_name,
        token_len=token_len,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        metadata=metadata or {},
        run_id=run_id,
    )


def load_tau2_results(path: Path) -> dict[str, Any]:
    path = path if path.name == "results.json" else path / "results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    sims_dir = path.parent / "simulations"
    if sims_dir.exists() and not data.get("simulations"):
        data["simulations"] = [
            json.loads(item.read_text(encoding="utf-8"))
            for item in sorted(sims_dir.glob("*.json"))
        ]
    return data


def parse_ts(value: Any) -> float:
    if value is None:
        return datetime.now(timezone.utc).timestamp()
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return datetime.now(timezone.utc).timestamp()


def token_value(usage: dict[str, Any], *names: str) -> int | None:
    for name in names:
        value = usage.get(name)
        if value is not None:
            return int_or_none(value)
    return None


def int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def estimate_text_tokens(value: Any) -> int:
    if value is None:
        return 0
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    # Lightweight approximation for returned tool context when tokenizer output
    # is not present in tau2 result files.
    return max(1, int(len(text) / 4)) if text else 0


def run(cmd: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    print("$", " ".join(cmd))
    return subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def tail(text: str, lines: int = 80) -> str:
    return "\n".join((text or "").splitlines()[-lines:])


if __name__ == "__main__":
    raise SystemExit(main())
