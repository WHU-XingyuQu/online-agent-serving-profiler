#!/usr/bin/env python3
"""Set up external agent benchmark datasets used by profiler experiments."""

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
DEFAULT_EXTERNAL_DIR = ROOT / "benchmarks" / "external"
DEFAULT_STATUS_DIR = ROOT / "outputs" / "profiler" / "agent_benchmark_setup"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clone/install tau2-bench and try to download GAIA from Hugging Face."
    )
    parser.add_argument("--external-dir", type=Path, default=DEFAULT_EXTERNAL_DIR)
    parser.add_argument("--status-dir", type=Path, default=DEFAULT_STATUS_DIR)
    parser.add_argument(
        "--tau-repo",
        default="https://github.com/sierra-research/tau2-bench",
        help="Official tau-bench/tau2-bench repository URL.",
    )
    parser.add_argument("--skip-tau", action="store_true")
    parser.add_argument("--skip-gaia", action="store_true")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"))
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any requested dataset cannot be downloaded.",
    )
    args = parser.parse_args()

    args.external_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "external_dir": str(args.external_dir),
        "tau_bench": {"requested": not args.skip_tau},
        "gaia": {"requested": not args.skip_gaia},
    }

    if not args.skip_tau:
        status["tau_bench"] = setup_tau_bench(args.external_dir, args.tau_repo)

    if not args.skip_gaia:
        status["gaia"] = setup_gaia(args.external_dir, args.hf_token)

    args.status_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.status_dir / "status.json"
    status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"status: {status_path}")

    failed = [
        name
        for name, payload in status.items()
        if isinstance(payload, dict) and payload.get("requested") and not payload.get("ok")
    ]
    if failed and args.strict:
        print(f"setup incomplete: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def setup_tau_bench(external_dir: Path, repo_url: str) -> dict[str, Any]:
    repo_dir = external_dir / "tau2-bench"
    payload: dict[str, Any] = {
        "requested": True,
        "ok": False,
        "repo_url": repo_url,
        "repo_dir": str(repo_dir),
    }
    try:
        if (repo_dir / ".git").exists():
            warnings = []
            for cmd in (
                ["git", "-C", str(repo_dir), "fetch", "--depth=1", "origin", "main"],
                ["git", "-C", str(repo_dir), "checkout", "main"],
                ["git", "-C", str(repo_dir), "pull", "--ff-only"],
            ):
                try:
                    run(cmd)
                except subprocess.CalledProcessError as exc:
                    warnings.append(format_process_error(exc))
            if warnings:
                payload["warnings"] = warnings
        else:
            run(["git", "clone", "--depth=1", repo_url, str(repo_dir)])
        run(["uv", "sync"], cwd=repo_dir)
        counts = count_tau_tasks(repo_dir)
        payload.update(
            {
                "ok": True,
                "venv_python": str(repo_dir / ".venv" / "bin" / "python"),
                "tau2_cli": str(repo_dir / ".venv" / "bin" / "tau2"),
                "task_counts": counts,
            }
        )
    except subprocess.CalledProcessError as exc:
        payload["error"] = format_process_error(exc)
    except Exception as exc:  # noqa: BLE001 - setup script should report any failure.
        payload["error"] = f"{type(exc).__name__}: {exc}"
    return payload


def setup_gaia(external_dir: Path, hf_token: str | None) -> dict[str, Any]:
    gaia_root = external_dir / "gaia"
    venv_dir = gaia_root / ".venv"
    data_dir = gaia_root / "GAIA"
    payload: dict[str, Any] = {
        "requested": True,
        "ok": False,
        "repo_id": "gaia-benchmark/GAIA",
        "data_dir": str(data_dir),
        "venv_python": str(venv_dir / "bin" / "python"),
        "hf_token_present": bool(hf_token),
    }
    try:
        gaia_root.mkdir(parents=True, exist_ok=True)
        if not (venv_dir / "bin" / "python").exists():
            run(["uv", "venv", str(venv_dir), "--python", "3.12"])
        run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(venv_dir / "bin" / "python"),
                "huggingface_hub>=0.25",
                "datasets>=3.0",
                "pandas>=2.2",
                "pyarrow>=15.0",
            ]
        )
        env = os.environ.copy()
        env["HF_HUB_DISABLE_XET"] = "1"
        if hf_token:
            env["HF_TOKEN"] = hf_token
            env["HUGGINGFACE_HUB_TOKEN"] = hf_token
        code = f"""
from pathlib import Path
from huggingface_hub import snapshot_download

out = Path({str(data_dir)!r})
path = snapshot_download(
    repo_id='gaia-benchmark/GAIA',
    repo_type='dataset',
    local_dir=str(out),
    max_workers=4,
    force_download=True,
)
print(path)
"""
        run([str(venv_dir / "bin" / "python"), "-c", code], env=env)
        data_files = count_files(data_dir, exclude_parts={".cache"})
        if data_files < 10:
            raise RuntimeError(
                f"GAIA snapshot completed without expected dataset files; found {data_files} data files"
            )
        payload.update({"ok": True, "files": data_files})
    except subprocess.CalledProcessError as exc:
        error = format_process_error(exc)
        payload["error"] = error
        if "GatedRepoError" in error or "401" in error:
            payload["blocked_by"] = "huggingface_gated_dataset_auth"
            payload["resolution"] = (
                "Accept the GAIA dataset terms on Hugging Face and rerun with HF_TOKEN or "
                "HUGGINGFACE_HUB_TOKEN set."
            )
    except Exception as exc:  # noqa: BLE001
        payload["error"] = f"{type(exc).__name__}: {exc}"
        if "without expected dataset files" in str(exc):
            payload["blocked_by"] = "huggingface_download_incomplete"
            payload["resolution"] = "Rerun after Hugging Face auth/network is healthy; remove the empty GAIA directory if needed."
    return payload


def count_tau_tasks(repo_dir: Path) -> dict[str, int]:
    root = repo_dir / "data" / "tau2" / "domains"
    counts: dict[str, int] = {}
    for task_file in sorted(root.glob("*/tasks.json")):
        try:
            rows = json.loads(task_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        counts[task_file.parent.name] = len(rows) if isinstance(rows, list) else 0
    return counts


def count_files(path: Path, *, exclude_parts: set[str] | None = None) -> int:
    if not path.exists():
        return 0
    exclude_parts = exclude_parts or set()
    return sum(
        1
        for item in path.rglob("*")
        if item.is_file() and not (exclude_parts & set(item.relative_to(path).parts))
    )


def run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    print("$", " ".join(cmd))
    return subprocess.run(
        cmd,
        cwd=cwd or ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )


def format_process_error(exc: subprocess.CalledProcessError) -> str:
    output = exc.stdout or ""
    tail = "\n".join(output.splitlines()[-40:])
    return f"command exited {exc.returncode}: {' '.join(exc.cmd)}\n{tail}"


if __name__ == "__main__":
    raise SystemExit(main())
