#!/usr/bin/env python3
"""Combine flint-bench JSON reports into one Markdown table and one CSV.

The input is the JSONL manifest `scripts/bench_compare.sh` writes. Each line
points at a raw report. Metrics come from that report. This script does not
fill missing runs with guessed numbers.

    python3 scripts/bench_summarize.py \
        --runs bench-results/compare/runs.jsonl \
        --meta bench-results/compare/meta.json \
        --out-md bench-results/compare/summary.md \
        --out-csv bench-results/compare/summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

COLUMNS = [
    "engine",
    "config",
    "model",
    "dtype",
    "quant",
    "speculative",
    "draft_model",
    "concurrency",
    "requests",
    "output_tokens",
    "throughput_tok_s",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "itl_p50_ms",
    "e2e_p50_ms",
    "peak_vram_mib",
    "loaded_vram_mib",
    "wall_seconds",
    "report",
]


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        text = line.strip()
        if not text:
            continue
        try:
            rows.append(json.loads(text))
        except json.JSONDecodeError as err:
            raise SystemExit(f"{path}:{line_no}: invalid JSON: {err}") from err
    return rows


def metric(report: dict, name: str) -> float | None:
    block = report.get(name)
    if not isinstance(block, dict) or "p50" not in block:
        return None
    return float(block["p50"])


def cell(value: object, digits: int | None = None) -> str:
    if value is None or value == "":
        return ""
    if digits is None:
        return str(value)
    return f"{float(value):.{digits}f}"


def build_rows(manifest: list[dict]) -> list[dict]:
    built = []
    for entry in manifest:
        report_path = Path(entry["report"])
        if not report_path.is_file():
            raise SystemExit(f"missing bench report {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if "throughput_tok_s" not in report or "ttft_ms" not in report:
            raise SystemExit(f"{report_path} is not a flint-bench report")
        manifest_concurrency = entry.get("concurrency")
        report_concurrency = report.get("concurrency", manifest_concurrency)
        if (
            manifest_concurrency is not None
            and report_concurrency is not None
            and int(manifest_concurrency) != int(report_concurrency)
        ):
            print(
                f"warning: {report_path} concurrency {report_concurrency} "
                f"does not match the manifest value {manifest_concurrency}",
                file=sys.stderr,
            )
        itl = metric(report, "itl_ms")
        ttft = report.get("ttft_ms") or {}
        e2e = report.get("e2e_ms") or {}
        built.append(
            {
                "engine": entry["engine"],
                "config": entry["config"],
                "model": entry.get("model", report.get("model", "")),
                "dtype": entry.get("dtype", ""),
                "quant": entry.get("quant", report.get("quant", "")),
                "speculative": "yes" if entry.get("speculative") else "no",
                "draft_model": entry.get("draft_model") or "",
                "concurrency": int(report_concurrency),
                "requests": report.get("requests", ""),
                "output_tokens": report.get("output_tokens", ""),
                "throughput_tok_s": float(report["throughput_tok_s"]),
                "ttft_p50_ms": float(ttft["p50"]),
                "ttft_p99_ms": float(ttft["p99"]),
                "itl_p50_ms": itl,
                "e2e_p50_ms": float(e2e["p50"]) if "p50" in e2e else None,
                "peak_vram_mib": entry.get("peak_vram_mib"),
                "loaded_vram_mib": entry.get("loaded_vram_mib"),
                "wall_seconds": float(report.get("wall_seconds", 0.0)),
                "report": str(report_path),
            }
        )
    built.sort(key=lambda row: (row["engine"], row["config"], row["concurrency"]))
    return built


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: cell(row.get(column)) for column in COLUMNS})


def speedup_lines(rows: list[dict]) -> list[str]:
    # Engine is part of the key. vLLM and Flint both use config "3b-bf16".
    baseline = {
        (row["engine"], row["model"], row["config"], row["concurrency"]): row
        for row in rows
        if row["speculative"] == "no"
    }
    lines = []
    for row in rows:
        if row["speculative"] != "yes":
            continue
        config = str(row["config"])
        if not config.endswith("-spec"):
            continue
        key = (row["engine"], row["model"], config[: -len("-spec")], row["concurrency"])
        base = baseline.get(key)
        if base is None or not base["throughput_tok_s"]:
            continue
        ratio = float(row["throughput_tok_s"]) / float(base["throughput_tok_s"])
        lines.append(
            f"| {row['model']} | {row['concurrency']} | "
            f"{base['throughput_tok_s']:.2f} | {row['throughput_tok_s']:.2f} | {ratio:.2f}x |"
        )
    return lines


def meta_lines(meta_path: Path | None) -> list[str]:
    if meta_path is None or not meta_path.is_file():
        return []
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    lines = ["", "## Run"]
    for key in (
        "gpu",
        "driver_cuda",
        "max_tokens",
        "temperature",
        "endpoint",
        "ignore_eos",
        "concurrencies",
        "vllm_version",
        "llamacpp_ref",
        "flint_git",
    ):
        if key in meta:
            lines.append(f"- {key}: `{meta[key]}`")
    prompts = meta.get("prompts") or []
    if prompts:
        lines.append("- prompts:")
        lines.extend(f"  - {prompt}" for prompt in prompts)
    return lines


def write_markdown(path: Path, rows: list[dict], meta_path: Path | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "# Flint comparison",
        "",
        "Measured by `scripts/bench_compare.sh` through `flint-bench`.",
        "Empty cells were not measured. Nothing in this file is estimated.",
    ]
    header.extend(meta_lines(meta_path))
    header.extend(
        [
            "",
            "| engine | config | conc | tok/s | TTFT p50 ms | TTFT p99 ms | ITL p50 ms | E2E p50 ms | peak VRAM MiB |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    if not rows:
        header.append("| _no measured runs_ | | | | | | | | |")
    for row in rows:
        header.append(
            "| {engine} | {config} | {concurrency} | {tok} | {ttft50} | {ttft99} | {itl} | {e2e} | {vram} |".format(
                engine=row["engine"],
                config=row["config"],
                concurrency=row["concurrency"],
                tok=cell(row["throughput_tok_s"], 2),
                ttft50=cell(row["ttft_p50_ms"], 1),
                ttft99=cell(row["ttft_p99_ms"], 1),
                itl=cell(row["itl_p50_ms"], 1),
                e2e=cell(row["e2e_p50_ms"], 1),
                vram=cell(row["peak_vram_mib"], 0),
            )
        )
    header.extend(
        [
            "",
            "## Speculative speedup",
            "",
            "Speedup is spec throughput divided by the same model without a draft,",
            "at the same concurrency. A missing pair is omitted.",
            "",
            "| model | conc | baseline tok/s | spec tok/s | speedup |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    pairs = speedup_lines(rows)
    if pairs:
        header.extend(pairs)
    else:
        header.append("| _no speculative pair in this run_ | | | | |")
    header.append("")
    path.write_text("\n".join(header), encoding="utf-8")


def summarize(runs: Path, out_md: Path, out_csv: Path, meta: Path | None) -> int:
    rows = build_rows(load_jsonl(runs))
    write_csv(out_csv, rows)
    write_markdown(out_md, rows, meta)
    print(f"wrote {out_md} and {out_csv} ({len(rows)} rows)")
    return 0


def self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        report_path = root / "report.json"
        report = {
            "url": "http://127.0.0.1:8000",
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "requests": 4,
            "output_tokens": 256,
            "wall_seconds": 1.25,
            "throughput_tok_s": 204.8,
            "ttft_ms": {"p50": 12.5, "p99": 20.0, "mean": 13.0, "min": 11.0, "max": 20.0},
            "itl_ms": {"p50": 4.5, "p99": 6.0, "mean": 4.7, "min": 4.0, "max": 6.0},
            "e2e_ms": {"p50": 300.0, "p99": 310.0, "mean": 302.0, "min": 290.0, "max": 310.0},
            "quant": "none",
            "concurrency": 1,
            "max_tokens": 64,
            "temperature": 0.0,
            "endpoint": "completions",
            "label": "flint-0.5b-bf16",
            "ignore_eos": True,
            "samples": [],
        }
        report_path.write_text(json.dumps(report), encoding="utf-8")
        spec_path = root / "spec.json"
        spec = dict(report)
        spec["model"] = "Qwen/Qwen2.5-3B-Instruct"
        spec["throughput_tok_s"] = 80.0
        spec["label"] = "flint-3b-bf16-spec"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        base_path = root / "base.json"
        base = dict(spec)
        base["throughput_tok_s"] = 40.0
        base["label"] = "flint-3b-bf16"
        base_path.write_text(json.dumps(base), encoding="utf-8")
        decoy_path = root / "decoy.json"
        decoy = dict(base)
        decoy["throughput_tok_s"] = 10.0
        decoy["label"] = "vllm-3b-bf16"
        decoy_path.write_text(json.dumps(decoy), encoding="utf-8")
        runs = root / "runs.jsonl"
        manifest = [
            {
                "engine": "flint",
                "config": "0.5b-bf16",
                "model": report["model"],
                "dtype": "bf16",
                "quant": "none",
                "speculative": False,
                "draft_model": "",
                "concurrency": 1,
                "peak_vram_mib": 2400,
                "loaded_vram_mib": 1800,
                "report": str(report_path),
                "log": "log",
            },
            {
                "engine": "flint",
                "config": "3b-bf16",
                "model": base["model"],
                "dtype": "bf16",
                "quant": "none",
                "speculative": False,
                "concurrency": 1,
                "peak_vram_mib": 8000,
                "loaded_vram_mib": 7000,
                "report": str(base_path),
                "log": "log",
            },
            {
                "engine": "vllm",
                "config": "3b-bf16",
                "model": base["model"],
                "dtype": "bf16",
                "quant": "none",
                "speculative": False,
                "concurrency": 1,
                "peak_vram_mib": 10000,
                "loaded_vram_mib": 9000,
                "report": str(decoy_path),
                "log": "log",
            },
            {
                "engine": "flint",
                "config": "3b-bf16-spec",
                "model": spec["model"],
                "dtype": "bf16",
                "quant": "none",
                "speculative": True,
                "draft_model": "Qwen/Qwen2.5-0.5B-Instruct",
                "concurrency": 1,
                "peak_vram_mib": 9000,
                "loaded_vram_mib": 8500,
                "report": str(spec_path),
                "log": "log",
            },
        ]
        runs.write_text("\n".join(json.dumps(row) for row in manifest) + "\n", encoding="utf-8")
        out_md = root / "summary.md"
        out_csv = root / "summary.csv"
        summarize(runs, out_md, out_csv, None)
        text = out_csv.read_text(encoding="utf-8")
        if "204.8" not in text or "throughput_tok_s" not in text:
            raise SystemExit("csv missing measured throughput")
        markdown = out_md.read_text(encoding="utf-8")
        if "2.00x" not in markdown:
            raise SystemExit(f"speculative speedup was not derived from the reports:\n{markdown}")
        if "PLACEHOLDER" in markdown or "_pending_" in markdown:
            raise SystemExit("summary invented a placeholder")
        empty = root / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        summarize(empty, root / "empty.md", root / "empty.csv", None)
        if "_no measured runs_" not in (root / "empty.md").read_text(encoding="utf-8"):
            raise SystemExit("empty manifest should say there were no measured runs")
    print("bench_summarize self-test passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="JSONL manifest of measured runs")
    parser.add_argument("--out-md", type=Path, help="Markdown summary path")
    parser.add_argument("--out-csv", type=Path, help="CSV summary path")
    parser.add_argument("--meta", type=Path, help="Optional run metadata JSON")
    parser.add_argument("--self-test", action="store_true", help="Check the combiner on a temp fixture")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not args.runs or not args.out_md or not args.out_csv:
        parser.error("--runs, --out-md, and --out-csv are required")
    return summarize(args.runs, args.out_md, args.out_csv, args.meta)


if __name__ == "__main__":
    sys.exit(main())
