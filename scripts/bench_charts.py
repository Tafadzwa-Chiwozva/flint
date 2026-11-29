#!/usr/bin/env python3
"""Draw comparison charts from a measured summary CSV.

The CSV is the one `scripts/bench_summarize.py` writes. This script exits
without writing an image when the file is missing, empty, or still contains
placeholder markers. It does not embed benchmark results.

    python3 scripts/bench_charts.py \
        --summary bench-results/compare/summary.csv \
        --out-dir bench-results/compare/charts
"""

from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

SERIES_ORDER = {"flint": 0, "vllm": 1, "llamacpp": 2}


def load_rows(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if "_pending_" in text or "PLACEHOLDER" in text:
        raise SystemExit(f"{path} still contains placeholder markers; refusing to chart it")
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for record in csv.DictReader(handle):
            if not record.get("engine") or not record.get("throughput_tok_s"):
                continue
            record["concurrency"] = int(record["concurrency"])
            record["throughput_tok_s"] = float(record["throughput_tok_s"])
            record["ttft_p50_ms"] = float(record["ttft_p50_ms"]) if record.get("ttft_p50_ms") else None
            rows.append(record)
    return rows


def series_key(row: dict) -> tuple:
    return (SERIES_ORDER.get(row["engine"], 9), row["engine"], row["config"])


def series_label(row: dict) -> str:
    return f"{row['engine']} {row['config']}"


def grouped_bars(ax, rows: list[dict], field: str, ylabel: str, title: str, source: str) -> None:
    concurrencies = sorted({row["concurrency"] for row in rows})
    series = []
    seen = set()
    for row in sorted(rows, key=series_key):
        label = series_label(row)
        if label not in seen:
            seen.add(label)
            series.append(label)
    width = 0.8 / max(len(series), 1)
    index = {label: position for position, label in enumerate(series)}
    by_series = defaultdict(dict)
    for row in rows:
        value = row.get(field)
        if value is None or value == "":
            continue
        by_series[series_label(row)][row["concurrency"]] = float(value)
    positions = list(range(len(concurrencies)))
    for label in series:
        heights = []
        for concurrency in concurrencies:
            raw = by_series[label].get(concurrency)
            heights.append(float("nan") if raw is None else raw)
        offset = (index[label] - (len(series) - 1) / 2) * width
        ax.bar([position + offset for position in positions], heights, width=width, label=label)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(concurrency) for concurrency in concurrencies])
    ax.set_xlabel("concurrency")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2, loc="upper left", frameon=False)
    ax.annotate(
        f"source: {source}",
        xy=(0, 0),
        xycoords="figure fraction",
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=7,
        color="#444",
    )


def plot_throughput(rows: list[dict], out_dir: Path, source: str) -> Path:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(11, 6))
    grouped_bars(axis, rows, "throughput_tok_s", "output tokens / s", "Throughput by concurrency", source)
    path = out_dir / "throughput.png"
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def plot_ttft(rows: list[dict], out_dir: Path, source: str) -> Path:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(11, 6))
    grouped_bars(axis, rows, "ttft_p50_ms", "milliseconds", "Time to first token (p50)", source)
    path = out_dir / "ttft.png"
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def plot_speculative(rows: list[dict], out_dir: Path, source: str) -> Path | None:
    import matplotlib.pyplot as plt

    baseline = {
        (row["engine"], row["model"], row["config"], row["concurrency"]): row
        for row in rows
        if row.get("speculative") == "no"
    }
    pairs = []
    for row in rows:
        if row.get("speculative") != "yes":
            continue
        config = row["config"]
        if not str(config).endswith("-spec"):
            continue
        base = baseline.get(
            (row["engine"], row["model"], config[: -len("-spec")], row["concurrency"])
        )
        if base is None or base["throughput_tok_s"] <= 0:
            continue
        pairs.append((base, row))
    if not pairs:
        print("speculative speedup chart skipped: no measured baseline/spec pair", file=sys.stderr)
        return None
    pairs.sort(key=lambda item: (item[0]["model"], item[0]["concurrency"]))
    labels = [f"{base['engine']} c={base['concurrency']}" for base, _spec in pairs]
    base_vals = [base["throughput_tok_s"] for base, _spec in pairs]
    spec_vals = [spec["throughput_tok_s"] for _base, spec in pairs]
    figure, axis = plt.subplots(figsize=(8, 5))
    positions = list(range(len(pairs)))
    axis.bar([position - 0.18 for position in positions], base_vals, width=0.36, label="baseline")
    bars = axis.bar([position + 0.18 for position in positions], spec_vals, width=0.36, label="speculative")
    for bar, base_val, spec_val in zip(bars, base_vals, spec_vals):
        ratio = spec_val / base_val
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{ratio:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    model = pairs[0][0]["model"]
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_ylabel("output tokens / s")
    axis.set_title(f"Speculative speedup\n{model}")
    axis.legend(frameon=False)
    axis.annotate(
        f"source: {source}",
        xy=(0, 0),
        xycoords="figure fraction",
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=7,
        color="#444",
    )
    figure.tight_layout()
    path = out_dir / "speculative_speedup.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def render(summary: Path, out_dir: Path) -> int:
    if not summary.is_file():
        print(f"no results file at {summary}; run scripts/bench_compare.sh first", file=sys.stderr)
        return 2
    import matplotlib

    matplotlib.use("Agg")
    rows = load_rows(summary)
    if not rows:
        print(f"{summary} has no measured rows to chart", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    source = summary.name
    written = [
        plot_throughput(rows, out_dir, source),
        plot_ttft(rows, out_dir, source),
    ]
    spec = plot_speculative(rows, out_dir, source)
    if spec is not None:
        written.append(spec)
    for path in written:
        print(f"wrote {path}")
    return 0


def self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        summary = root / "summary.csv"
        summary.write_text(
            "\n".join(
                [
                    "engine,config,model,dtype,quant,speculative,draft_model,concurrency,requests,output_tokens,throughput_tok_s,ttft_p50_ms,ttft_p99_ms,itl_p50_ms,e2e_p50_ms,peak_vram_mib,loaded_vram_mib,wall_seconds,report",
                    "flint,0.5b-bf16,Qwen/Qwen2.5-0.5B-Instruct,bf16,none,no,,1,8,512,100,20,30,5,400,2000,1800,5,a.json",
                    "flint,0.5b-bf16,Qwen/Qwen2.5-0.5B-Instruct,bf16,none,no,,8,16,1024,180,40,70,6,500,2200,1800,6,b.json",
                    "vllm,0.5b-bf16,Qwen/Qwen2.5-0.5B-Instruct,bf16,none,no,,1,8,512,110,18,28,4,380,3000,2500,5,c.json",
                    "flint,3b-bf16,Qwen/Qwen2.5-3B-Instruct,bf16,none,no,,1,8,512,40,50,80,12,900,8000,7000,12,d.json",
                    "vllm,3b-bf16,Qwen/Qwen2.5-3B-Instruct,bf16,none,no,,1,8,512,10,90,120,20,2000,12000,11000,20,decoy.json",
                    "flint,3b-bf16-spec,Qwen/Qwen2.5-3B-Instruct,bf16,none,yes,Qwen/Qwen2.5-0.5B-Instruct,1,8,512,70,45,75,8,800,9000,8500,8,e.json",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        out_dir = root / "charts"
        code = render(summary, out_dir)
        if code != 0:
            raise SystemExit(f"render returned {code}")
        for name in ("throughput.png", "ttft.png", "speculative_speedup.png"):
            blob = (out_dir / name).read_bytes()
            if not blob.startswith(b"\x89PNG"):
                raise SystemExit(f"{name} is not a PNG")
        missing = render(root / "absent.csv", out_dir)
        if missing != 2:
            raise SystemExit("a missing summary should fail closed")
        placeholder = root / "placeholder.csv"
        placeholder.write_text("engine,throughput_tok_s\n_pending_,1\n", encoding="utf-8")
        try:
            render(placeholder, out_dir)
        except SystemExit:
            pass
        else:
            raise SystemExit("placeholder input should be refused")
    print("bench_charts self-test passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, help="Measured summary.csv")
    parser.add_argument("--out-dir", type=Path, help="Directory for PNG files")
    parser.add_argument("--self-test", action="store_true", help="Draw a temp fixture and check the PNG headers")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.summary is None or args.out_dir is None:
        parser.error("--summary and --out-dir are required")
    if not args.summary.is_file():
        print(f"no results file at {args.summary}; run scripts/bench_compare.sh first", file=sys.stderr)
        return 2
    return render(args.summary, args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
