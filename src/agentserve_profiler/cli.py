"""Command line interface for the agent serving profiler."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from agentserve_profiler.demo import build_demo_run
from agentserve_profiler.diagnosis import write_diagnosis_report
from agentserve_profiler.diff import write_diff_report
from agentserve_profiler.io import TRACE_FILENAME, write_json
from agentserve_profiler.live import run_live
from agentserve_profiler.metrics import infer_metrics_url, sample_metrics
from agentserve_profiler.normalize import normalize_run
from agentserve_profiler.otlp import export_otlp
from agentserve_profiler.profiler.event_recorder import ProfilerConfig
from agentserve_profiler.profiler.pipeline import run_profiler_analysis
from agentserve_profiler.proxy import run_proxy
from agentserve_profiler.report import build_markdown_report
from agentserve_profiler.rules import write_rules_report
from agentserve_profiler.summary import summarize_trace
from agentserve_profiler.timeline import build_timeline_report


app = typer.Typer(
    no_args_is_help=True,
    help="Trace, diagnose, and compare multi-turn agent serving workloads.",
)


@app.command()
def proxy(
    target: str = typer.Option(..., "--target", help="Target OpenAI-compatible base URL."),
    listen: str = typer.Option("127.0.0.1:9000", "--listen", help="Listen address."),
    output_dir: Path = typer.Option(Path("agentserve-runs"), "--output-dir"),
    run_id: Optional[str] = typer.Option(None, "--run-id"),
    timeout_s: float = typer.Option(600.0, "--timeout-s"),
    hash_only: bool = typer.Option(
        False,
        "--hash-only",
        help="Store prompt block hashes and sizes without text previews.",
    ),
    max_preview_chars: int = typer.Option(
        240,
        "--max-preview-chars",
        help="Maximum prompt preview characters stored per block.",
    ),
    redact: Optional[list[str]] = typer.Option(
        None,
        "--redact",
        help="Regex to replace with [REDACTED] in prompt previews. Repeatable.",
    ),
    metrics_url: Optional[str] = typer.Option(
        None,
        "--metrics-url",
        help="Prometheus /metrics endpoint to sample while proxying.",
    ),
    metrics_interval_s: float = typer.Option(5.0, "--metrics-interval-s"),
) -> None:
    """Start an OpenAI-compatible tracing reverse proxy."""

    resolved_run_id = run_id or f"proxy-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    run_dir = output_dir / resolved_run_id
    run_proxy(
        listen=listen,
        target_base_url=target,
        run_dir=run_dir,
        run_id=resolved_run_id,
        timeout_s=timeout_s,
        hash_only=hash_only,
        max_preview_chars=max_preview_chars,
        redact_patterns=redact or [],
        metrics_url=metrics_url,
        metrics_interval_s=metrics_interval_s,
    )


@app.command()
def demo(
    output_dir: Path = typer.Option(Path("agentserve-runs"), "--output-dir"),
    run_id: Optional[str] = typer.Option(None, "--run-id"),
    tasks: int = typer.Option(8, "--tasks", min=1),
    scenario: str = typer.Option(
        "tool_tail",
        "--scenario",
        help="One of: healthy, tool_tail, cache_break, queue_pressure.",
    ),
    no_analyze: bool = typer.Option(False, "--no-analyze"),
) -> None:
    """Generate a deterministic demo run for quick validation."""

    resolved_run_id = run_id or f"demo-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    run_dir = build_demo_run(
        output_dir=output_dir,
        run_id=resolved_run_id,
        tasks=tasks,
        scenario=scenario,
    )
    typer.echo(f"run: {run_dir}")
    if not no_analyze:
        analyze_run(run_dir)


@app.command()
def normalize(
    run_dir: Path = typer.Argument(..., help="Legacy profiler run directory."),
    output: Optional[Path] = typer.Option(None, "--output"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    """Convert legacy profiler artifacts into trace.jsonl."""

    trace_path = normalize_run(run_dir, output=output, force=force)
    typer.echo(str(trace_path))


@app.command()
def analyze(
    run_dir: Path = typer.Argument(..., help="Run directory containing trace.jsonl or legacy artifacts."),
    force_normalize: bool = typer.Option(False, "--force-normalize"),
) -> None:
    """Generate Markdown, diagnostics, summary, and timeline reports."""

    ensure_trace(run_dir, force=force_normalize)
    analyze_run(run_dir)


@app.command()
def rules(
    run_dir: Path = typer.Argument(..., help="Run directory containing trace.jsonl or legacy artifacts."),
    force_normalize: bool = typer.Option(False, "--force-normalize"),
) -> None:
    """Run automatic diagnostic rules."""

    ensure_trace(run_dir, force=force_normalize)
    report = write_rules_report(run_dir)
    typer.echo(f"{report['finding_count']} findings")
    typer.echo(str(run_dir / "analysis" / "rules.md"))


@app.command()
def ui(
    run_dir: Path = typer.Argument(..., help="Run directory containing trace.jsonl or legacy artifacts."),
    output: Optional[Path] = typer.Option(None, "--output"),
    force_normalize: bool = typer.Option(False, "--force-normalize"),
) -> None:
    """Render a self-contained HTML timeline."""

    ensure_trace(run_dir, force=force_normalize)
    report = build_timeline_report(run_dir, output=output)
    typer.echo(str(report))


@app.command()
def report(
    run_dir: Path = typer.Argument(..., help="Run directory containing trace.jsonl or legacy artifacts."),
    output: Optional[Path] = typer.Option(None, "--output"),
    force_normalize: bool = typer.Option(False, "--force-normalize"),
) -> None:
    """Render a Markdown profiler report."""

    ensure_trace(run_dir, force=force_normalize)
    report_path = build_markdown_report(run_dir, output=output)
    typer.echo(str(report_path))


@app.command("characterize")
def characterize(
    source: Path = typer.Argument(
        ...,
        help="raw_events.jsonl, trace.jsonl, or legacy profiler run directory.",
    ),
    output: Path = typer.Option(Path("outputs/profiler/run"), "--output"),
    run_id: Optional[str] = typer.Option(None, "--run-id"),
    config_path: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Generate workload/KV characterization artifacts and figures."""

    config = ProfilerConfig.from_yaml(config_path) if config_path else ProfilerConfig()
    result = run_profiler_analysis(
        source=source,
        output_dir=output,
        run_id=run_id,
        config=config,
    )
    typer.echo(f"profiler run: {result.run_dir}")
    typer.echo(f"report: {result.report}")
    typer.echo(f"timeline: {result.figures.get('timeline')}")


@app.command()
def diagnose(
    run_dir: Path = typer.Argument(..., help="Run directory containing trace.jsonl or legacy artifacts."),
    output: Optional[Path] = typer.Option(None, "--output"),
    force_normalize: bool = typer.Option(False, "--force-normalize"),
) -> None:
    """Write bottleneck diagnosis JSON."""

    ensure_trace(run_dir, force=force_normalize)
    diagnosis = write_diagnosis_report(run_dir, output=output)
    if output:
        typer.echo(str(output))
    else:
        typer.echo(str(run_dir / "analysis" / "diagnosis.json"))
    typer.echo(f"bottleneck: {diagnosis['id']} [{diagnosis['severity']}]")


@app.command("sample-metrics")
def sample_metrics_command(
    run_dir: Path = typer.Argument(..., help="Run directory where trace.jsonl will be appended."),
    metrics_url: Optional[str] = typer.Option(None, "--metrics-url"),
    base_url: Optional[str] = typer.Option(None, "--base-url"),
    samples: int = typer.Option(1, "--samples", min=1),
    interval_s: float = typer.Option(1.0, "--interval-s"),
    timeout_s: float = typer.Option(5.0, "--timeout-s"),
) -> None:
    """Sample a vLLM/SGLang/TGI Prometheus metrics endpoint into trace.jsonl."""

    resolved_url = metrics_url or infer_metrics_url(base_url or "http://127.0.0.1:8000/v1")
    trace_path = sample_metrics(
        metrics_url=resolved_url,
        run_dir=run_dir,
        samples=samples,
        interval_s=interval_s,
        timeout_s=timeout_s,
    )
    typer.echo(f"trace: {trace_path}")
    typer.echo(f"metrics: {resolved_url}")


@app.command("export-otlp")
def export_otlp_command(
    run_dir: Path = typer.Argument(..., help="Run directory containing trace.jsonl or legacy artifacts."),
    output: Optional[Path] = typer.Option(None, "--output"),
    endpoint: Optional[str] = typer.Option(None, "--endpoint"),
    timeout_s: float = typer.Option(10.0, "--timeout-s"),
    force_normalize: bool = typer.Option(False, "--force-normalize"),
) -> None:
    """Export trace spans as OTLP JSON and optionally POST them to an OTLP endpoint."""

    ensure_trace(run_dir, force=force_normalize)
    result = export_otlp(run_dir, output=output, endpoint=endpoint, timeout_s=timeout_s)
    typer.echo(f"otlp: {result['output']}")
    typer.echo(f"spans: {result['span_count']}")
    if endpoint:
        typer.echo(f"posted: {result['response_status']}")


@app.command()
def live(
    run_dir: Path = typer.Argument(..., help="Run directory containing trace.jsonl or legacy artifacts."),
    interval_s: float = typer.Option(2.0, "--interval-s"),
    once: bool = typer.Option(False, "--once"),
    iterations: int = typer.Option(0, "--iterations", min=0),
    no_clear: bool = typer.Option(False, "--no-clear"),
    force_normalize: bool = typer.Option(False, "--force-normalize"),
) -> None:
    """Render a terminal live snapshot for an active run."""

    ensure_trace(run_dir, force=force_normalize)
    run_live(
        run_dir,
        interval_s=interval_s,
        iterations=1 if once else iterations,
        clear=not no_clear and not once,
    )


@app.command("diff")
def diff_command(
    base_run: Path = typer.Argument(..., help="Base run directory."),
    candidate_run: Path = typer.Argument(..., help="Candidate run directory."),
    output: Path = typer.Option(Path("agentserve_diff.md"), "--output"),
    force_normalize: bool = typer.Option(False, "--force-normalize"),
) -> None:
    """Compare two runs and write markdown/JSON diff reports."""

    ensure_trace(base_run, force=force_normalize)
    ensure_trace(candidate_run, force=force_normalize)
    write_diff_report(base_run, candidate_run, output=output)
    typer.echo(str(output))


@app.command()
def summary(
    run_dir: Path = typer.Argument(..., help="Run directory containing trace.jsonl or legacy artifacts."),
    output: Optional[Path] = typer.Option(None, "--output"),
    force_normalize: bool = typer.Option(False, "--force-normalize"),
) -> None:
    """Print or write aggregate trace metrics."""

    ensure_trace(run_dir, force=force_normalize)
    payload = summarize_trace(run_dir)
    if output:
        write_json(output, payload)
        typer.echo(str(output))
    else:
        for key, value in payload.items():
            typer.echo(f"{key}: {value}")


def analyze_run(run_dir: Path) -> None:
    rules = write_rules_report(run_dir)
    write_diagnosis_report(run_dir)
    timeline = build_timeline_report(run_dir)
    write_json(run_dir / "analysis" / "summary.json", summarize_trace(run_dir))
    report = build_markdown_report(run_dir)
    typer.echo(f"report: {report}")
    typer.echo(f"rules: {run_dir / 'analysis' / 'rules.md'}")
    typer.echo(f"diagnosis: {run_dir / 'analysis' / 'diagnosis.json'}")
    typer.echo(f"timeline: {timeline}")
    typer.echo(f"findings: {rules['finding_count']}")


def ensure_trace(run_dir: Path, *, force: bool = False) -> Path:
    trace_path = run_dir / TRACE_FILENAME
    if force or not trace_path.exists():
        if (run_dir / "requests.jsonl").exists():
            return normalize_run(run_dir, force=force)
        if not trace_path.exists():
            raise typer.BadParameter(f"{run_dir} has no trace.jsonl or legacy requests.jsonl")
    return trace_path


if __name__ == "__main__":
    app()
