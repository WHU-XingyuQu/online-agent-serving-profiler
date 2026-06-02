from __future__ import annotations

from agentserve_profiler import AgentServeProfiler


def run_search() -> list[str]:
    return ["agent serving", "prefix cache", "tool latency"]


def main() -> None:
    profiler = AgentServeProfiler(
        "examples/agentserve/sdk_demo_run",
        run_id="sdk-demo",
        redact_patterns=[r"sk-[A-Za-z0-9_-]+"],
    )
    with profiler.span(
        "agent.turn",
        category="agent",
        agent_id="agent-demo",
        payload={"input": "Find cache bottlenecks"},
    ):
        with profiler.span(
            "tool.search",
            category="tool",
            agent_id="agent-demo",
            payload={"query": "agent serving profiler sk-demo-secret"},
        ):
            run_search()
        profiler.record_kv(
            "standby",
            agent_id="agent-demo",
            tokens=4096,
            state="gpu_standby",
        )


if __name__ == "__main__":
    main()

