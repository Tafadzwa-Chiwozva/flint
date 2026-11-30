#!/usr/bin/env bash
# Head-to-head benchmark for one RTX 4090 pod (PyTorch template, root, CUDA 12 or 13).
#
# Builds Flint with CUDA, installs a pinned vLLM, builds llama.cpp v1.0.0 with
# CUDA, and drives every server with the same flint-bench command: the prompts
# in scripts/bench_prompts.txt, temperature 0, ignore_eos, and concurrency
# 1, 8, and 32. Raw JSON lands in bench-results/compare/raw/. A Markdown table
# and a CSV are written next to it, then charts when matplotlib is available.
#
# The script exits on the first broken install. A measured config is retried
# once. Servers are killed between configs. Set FLINT_SKIP_ENGINES to skip
# flint, vllm, and/or llamacpp.
#
# Usage:
#   bash scripts/bench_compare.sh
#   bash scripts/bench_compare.sh --help

set -euo pipefail

# Do not source /etc/rp_environment. RunPod writes NVIDIA_VISIBLE_DEVICES=void
# in that file, which hides every GPU from CUDA. A login shell may already
# have exported it; drop only that sentinel and leave a real device list alone.
case "${NVIDIA_VISIBLE_DEVICES:-}" in
  void | VOID | Void)
    unset NVIDIA_VISIBLE_DEVICES
    ;;
esac

usage() {
  cat <<'EOF'
Usage: bash scripts/bench_compare.sh

Run from a checkout on an NVIDIA GPU machine. A fresh RTX 4090 pod takes
about 35 to 45 minutes (release build, vLLM install, llama.cpp CUDA build,
weight downloads, and the measured runs). A second run reuses models/,
third_party/llama.cpp, .venv-compare, and target/.

Engines
  Flint     Qwen2.5-0.5B-Instruct bf16 and int8
            Qwen2.5-3B-Instruct bf16, then the same target with a 0.5B int8 draft
  vLLM      0.5B and 3B bf16, OpenAI server, version pinned from the driver CUDA
  llama.cpp v1.0.0 CUDA build, 0.5B Q8_0 and FP16, 3B Q8_0

Every request uses scripts/bench_prompts.txt, temperature 0, ignore_eos, and
the completions endpoint. Concurrency is 1, 8, and 32.

Environment
  FLINT_SKIP_ENGINES     comma list: flint, vllm, llamacpp (aliases: llama, llama.cpp)
  FLINT_SKIP_3B=1        skip every 3B config, including speculative decoding
  FLINT_LLAMA_F16_3B=1   also bench the split FP16 3B GGUF (about 7GB extra)
  FLINT_PORT             default 8000
  FLINT_GPU_INDEX        nvidia-smi index, also exported as CUDA_VISIBLE_DEVICES
  FLINT_BENCH_OUT        default bench-results/compare
  FLINT_BENCH_MAX_TOKENS default 64
  FLINT_BENCH_REQUESTS_1 default 8
  FLINT_BENCH_REQUESTS_8 default 16
  FLINT_BENCH_REQUESTS_32 default 32
  FLINT_BENCH_WARMUP     auto (one wave at the target concurrency) or a count
  FLINT_BENCH_ENDPOINT   completions (default) or chat
  FLINT_BENCH_CONCURRENCY default "1 8 32"
  FLINT_LLAMA_REF        default v1.0.0
  HF_TOKEN               optional Hugging Face token for downloads

Outputs
  bench-results/compare/raw/*.json
  bench-results/compare/summary.md
  bench-results/compare/summary.csv
  bench-results/compare/charts/*.png
  bench-results/compare/logs/
  bench-results/compare/harness.log
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
if [[ "$#" -gt 0 ]]; then
  echo "unexpected arguments: $*" >&2
  usage >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT="${FLINT_BENCH_OUT:-${ROOT}/bench-results/compare}"
PORT="${FLINT_PORT:-8000}"
GPU_INDEX="${FLINT_GPU_INDEX:-0}"
MAX_TOKENS="${FLINT_BENCH_MAX_TOKENS:-64}"
ENDPOINT="${FLINT_BENCH_ENDPOINT:-completions}"
LLAMA_REF="${FLINT_LLAMA_REF:-v1.0.0}"
MODEL_05="Qwen/Qwen2.5-0.5B-Instruct"
MODEL_3="Qwen/Qwen2.5-3B-Instruct"
DIR_05="${ROOT}/models/${MODEL_05//\//--}"
DIR_3="${ROOT}/models/${MODEL_3//\//--}"
GGUF_DIR="${ROOT}/models/gguf"
GGUF_05_Q8="${GGUF_DIR}/qwen2.5-0.5b-instruct-q8_0.gguf"
GGUF_05_F16="${GGUF_DIR}/qwen2.5-0.5b-instruct-fp16.gguf"
GGUF_3_Q8="${GGUF_DIR}/qwen2.5-3b-instruct-q8_0.gguf"
GGUF_3_F16_A="${GGUF_DIR}/qwen2.5-3b-instruct-fp16-00001-of-00002.gguf"
GGUF_3_F16_B="${GGUF_DIR}/qwen2.5-3b-instruct-fp16-00002-of-00002.gguf"
VENV="${ROOT}/.venv-compare"
LLAMA_DIR="${ROOT}/third_party/llama.cpp"
LLAMA_SERVER="${LLAMA_DIR}/build/bin/llama-server"
PROMPTS="${ROOT}/scripts/bench_prompts.txt"
START_EPOCH="$(date +%s)"
SERVER_PID=""
VRAM_PID=""
VRAM_LOG=""
DL_PID=""
PENDING_JSONL=""
DRIVER_CUDA=""
VLLM_VERSION=""
VLLM_HELP=""
LLAMA_HELP=""
GPU_NAME=""
PYTHON=""
declare -a CONCURRENCIES=()
declare -a VLLM_PIP=()
declare -a AUTH=(-H "X-Flint-Bench: 1")
declare -a APT=()

mkdir -p "${OUT}/logs" "${OUT}/raw" "${OUT}/charts"
# Truncate the manifest so a rerun cannot mix with an older summary.
: >"${OUT}/runs.jsonl"
exec > >(tee -a "${OUT}/harness.log") 2>&1

die() {
  echo "FATAL: $*" >&2
  exit 1
}

fmt_elapsed() {
  local now elapsed min sec
  now="$(date +%s)"
  elapsed=$((now - START_EPOCH))
  min=$((elapsed / 60))
  sec=$((elapsed % 60))
  printf '%dm%02ds' "$min" "$sec"
}

skip_engine() {
  local name="$1"
  local item
  local skipped="${FLINT_SKIP_ENGINES:-}"
  local -a items=()
  IFS=',' read -r -a items <<< "$skipped"
  for item in "${items[@]}"; do
    item="${item//[[:space:]]/}"
    case "$item" in
      llama.cpp | llama) item="llamacpp" ;;
    esac
    if [[ "$item" == "$name" ]]; then
      return 0
    fi
  done
  return 1
}

skip_3b() {
  [[ "${FLINT_SKIP_3B:-0}" == "1" ]]
}

need_hf() {
  ! skip_engine flint || ! skip_engine vllm
}

cleanup() {
  local code=$?
  trap - EXIT
  set +e
  if [[ -n "${DL_PID}" ]]; then
    kill "${DL_PID}" 2>/dev/null || true
    wait "${DL_PID}" 2>/dev/null || true
    DL_PID=""
  fi
  stop_vram
  stop_server
  if [[ -f "${OUT}/runs.jsonl" ]]; then
    python3 "${ROOT}/scripts/bench_summarize.py" \
      --runs "${OUT}/runs.jsonl" \
      --out-md "${OUT}/summary.md" \
      --out-csv "${OUT}/summary.csv" \
      --meta "${OUT}/meta.json"
    if python3 -c 'import matplotlib' >/dev/null 2>&1; then
      python3 "${ROOT}/scripts/bench_charts.py" \
        --summary "${OUT}/summary.csv" \
        --out-dir "${OUT}/charts"
    else
      echo "charts skipped: matplotlib is not installed"
      echo "  python3 scripts/bench_charts.py --summary ${OUT}/summary.csv --out-dir ${OUT}/charts"
    fi
  fi
  echo "elapsed $(fmt_elapsed)"
  echo "summary: ${OUT}/summary.md"
  echo "csv: ${OUT}/summary.csv"
  echo "logs: ${OUT}/logs"
  exit "$code"
}
trap cleanup EXIT

require_uint() {
  local name="$1"
  local value="$2"
  local minimum="$3"
  if [[ ! "$value" =~ ^[0-9]+$ ]] || [[ "$value" -lt "$minimum" ]]; then
    die "${name} must be an integer >= ${minimum} (got '${value}')"
  fi
}

requests_for() {
  local concurrency="$1"
  case "$concurrency" in
    1) echo "${FLINT_BENCH_REQUESTS_1:-8}" ;;
    8) echo "${FLINT_BENCH_REQUESTS_8:-16}" ;;
    32) echo "${FLINT_BENCH_REQUESTS_32:-32}" ;;
    *) echo "${FLINT_BENCH_REQUESTS:-16}" ;;
  esac
}

warmup_for() {
  local concurrency="$1"
  local policy="${FLINT_BENCH_WARMUP:-auto}"
  if [[ "$policy" == "auto" ]]; then
    echo "$concurrency"
    return 0
  fi
  if [[ ! "$policy" =~ ^[0-9]+$ ]]; then
    die "FLINT_BENCH_WARMUP must be 'auto' or a non-negative integer"
  fi
  echo "$policy"
}

port_open() {
  if command -v ss >/dev/null 2>&1; then
    ss -ltn | grep -q ":${PORT} "
    return
  fi
  curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1
}

wait_port_free() {
  local i
  for i in $(seq 1 40); do
    if ! port_open; then
      return 0
    fi
    sleep 0.25
  done
  echo "port ${PORT} is still in use" >&2
  return 1
}

stop_server() {
  if [[ -z "${SERVER_PID}" ]]; then
    return 0
  fi
  local pid="${SERVER_PID}"
  SERVER_PID=""
  kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
  local i
  for i in $(seq 1 40); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      wait "${pid}" 2>/dev/null || true
      wait_port_free || true
      return 0
    fi
    sleep 0.25
  done
  kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
  wait "${pid}" 2>/dev/null || true
  wait_port_free || true
}

start_server() {
  local log="$1"
  shift
  stop_server || true
  {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
  } >"$log"
  setsid "$@" >>"$log" 2>&1 &
  SERVER_PID=$!
  echo "started pid ${SERVER_PID} log ${log}"
}

wait_health() {
  local log="$1"
  local timeout_s="$2"
  local i
  for ((i = 1; i <= timeout_s; i++)); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
      return 0
    fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "server exited before becoming healthy. Last log lines:" >&2
      tail -n 80 "$log" >&2
      return 1
    fi
    sleep 1
  done
  echo "server did not become healthy within ${timeout_s}s. Last log lines:" >&2
  tail -n 80 "$log" >&2
  return 1
}

discover_model() {
  local body
  body="$(curl -sf "http://127.0.0.1:${PORT}/v1/models")" || return 1
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' <<<"$body"
}

vram_once() {
  nvidia-smi -i "$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits \
    | awk 'NR == 1 { gsub(/[[:space:]]/, "", $1); if ($1 ~ /^[0-9]+$/) print $1 }'
}

start_vram() {
  stop_vram
  VRAM_LOG="$(mktemp)"
  (
    while true; do
      nvidia-smi -i "$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1
      sleep 0.25
    done
  ) >"$VRAM_LOG" &
  VRAM_PID=$!
}

stop_vram() {
  if [[ -n "${VRAM_PID}" ]]; then
    kill "${VRAM_PID}" 2>/dev/null || true
    wait "${VRAM_PID}" 2>/dev/null || true
    VRAM_PID=""
  fi
}

peak_vram() {
  awk 'BEGIN { max = 0; seen = 0 }
    {
      gsub(/[[:space:]]/, "", $1)
      if ($1 ~ /^[0-9]+$/ && ($1 + 0) > max) { max = $1 + 0; seen = 1 }
    }
    END { if (seen) print max }' "$1"
}

record_run() {
  local dest="$1"
  ENGINE="$2" CONFIG="$3" MODEL="$4" DTYPE="$5" QUANT="$6" \
    SPECULATIVE="$7" DRAFT_MODEL="$8" CONCURRENCY="$9" PEAK="${10}" LOADED="${11}" \
    REPORT="${12}" LOG_PATH="${13}" \
    python3 - "$dest" <<'PY'
import json, os, sys

def maybe_int(name):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    return int(raw)

row = {
    "engine": os.environ["ENGINE"],
    "config": os.environ["CONFIG"],
    "model": os.environ["MODEL"],
    "dtype": os.environ["DTYPE"],
    "quant": os.environ["QUANT"],
    "speculative": os.environ["SPECULATIVE"] == "yes",
    "draft_model": os.environ.get("DRAFT_MODEL", ""),
    "concurrency": int(os.environ["CONCURRENCY"]),
    "peak_vram_mib": maybe_int("PEAK"),
    "loaded_vram_mib": maybe_int("LOADED"),
    "report": os.environ["REPORT"],
    "log": os.environ["LOG_PATH"],
}
with open(sys.argv[1], "a", encoding="utf-8") as handle:
    handle.write(json.dumps(row) + "\n")
PY
}

check_report() {
  python3 - "$1" <<'PY'
import json, sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
tokens = int(report.get("output_tokens") or 0)
if tokens <= 0:
    raise SystemExit("bench report has no output tokens")
print(
    f"tok/s={report['throughput_tok_s']:.2f} "
    f"ttft_p50={report['ttft_ms']['p50']:.1f} "
    f"ttft_p99={report['ttft_ms']['p99']:.1f} "
    f"tokens={tokens}"
)
PY
}

bench_levels() {
  local engine="$1"
  local config="$2"
  local model="$3"
  local dtype="$4"
  local quant="$5"
  local speculative="$6"
  local draft="$7"
  local log="$8"
  local loaded served c reqs warmup json peak bench_log
  sleep 2
  loaded="$(vram_once || true)"
  served="$(discover_model)" || return 1
  echo "server model id: ${served}"
  PENDING_JSONL="$(mktemp)"
  for c in "${CONCURRENCIES[@]}"; do
    reqs="$(requests_for "$c")"
    warmup="$(warmup_for "$c")"
    require_uint "requests for concurrency ${c}" "$reqs" 1
    json="${OUT}/raw/${engine}-${config}-c${c}.json"
    bench_log="${OUT}/logs/${engine}-${config}-c${c}.bench.log"
    echo "== bench ${engine} ${config} c=${c} requests=${reqs} warmup=${warmup} elapsed=$(fmt_elapsed) =="
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "server died before concurrency ${c}" >&2
      rm -f "$PENDING_JSONL"
      return 1
    fi
    start_vram
    if ! "${ROOT}/target/release/flint-bench" \
      --url "http://127.0.0.1:${PORT}" \
      --model "$served" \
      --endpoint "$ENDPOINT" \
      --concurrency "$c" \
      --requests "$reqs" \
      --warmup "$warmup" \
      --max-tokens "$MAX_TOKENS" \
      --temperature 0 \
      --ignore-eos \
      --timeout-secs 180 \
      --label "${engine}-${config}" \
      --quant "$quant" \
      --prompt-file "$PROMPTS" \
      --json-out "$json" \
      | tee "$bench_log"; then
      stop_vram
      rm -f "$PENDING_JSONL"
      return 1
    fi
    stop_vram
    peak="$(peak_vram "$VRAM_LOG" || true)"
    rm -f "$VRAM_LOG"
    if ! check_report "$json"; then
      rm -f "$PENDING_JSONL"
      return 1
    fi
    record_run "$PENDING_JSONL" "$engine" "$config" "$model" "$dtype" "$quant" \
      "$speculative" "$draft" "$c" "$peak" "$loaded" "$json" "$log"
  done
  stop_server || return 1
}

commit_runs() {
  if [[ ! -s "${PENDING_JSONL}" ]]; then
    echo "no measured rows to commit" >&2
    return 1
  fi
  cat "$PENDING_JSONL" >>"${OUT}/runs.jsonl"
  rm -f "$PENDING_JSONL"
  PENDING_JSONL=""
}

run_config() {
  local name="$1"
  shift
  local attempt
  for attempt in 1 2; do
    echo "== ${name} attempt ${attempt} elapsed=$(fmt_elapsed) =="
    if "$@"; then
      echo "== ${name} done elapsed=$(fmt_elapsed) =="
      return 0
    fi
    stop_server || true
    rm -f "$PENDING_JSONL"
    PENDING_JSONL=""
    echo "${name} attempt ${attempt} failed"
  done
  die "${name} failed after 2 attempts. See ${OUT}/logs and ${OUT}/harness.log"
}

run_flint() {
  local config="$1"
  local model_id="$2"
  local model_dir="$3"
  local quant="$4"
  local draft_dir="${5:-}"
  local log="${OUT}/logs/flint-${config}.log"
  local speculative="no"
  local draft=""
  local -a args=(
    "${ROOT}/target/release/flint" serve
    --device cuda
    --dtype bf16
    --quant "$quant"
    --host 127.0.0.1
    --port "$PORT"
    --model "$model_id"
    --model-dir "$model_dir"
    --max-num-seqs 32
    --max-batched-tokens 4096
    --prefill-chunk-size 512
    --num-blocks 1024
    --max-seq-len 2048
    --max-new-tokens "$SERVER_MAX_NEW"
  )
  if [[ -n "$draft_dir" ]]; then
    args+=(--draft-model "$draft_dir" --draft-quant int8 --speculative-tokens 4)
    speculative="yes"
    draft="$MODEL_05"
  fi
  start_server "$log" "${args[@]}"
  wait_health "$log" 300 || return 1
  bench_levels flint "$config" "$model_id" bf16 "$quant" "$speculative" "$draft" "$log" || return 1
  if grep -q "disabling CUDA graphs" "$log"; then
    echo "CUDA graphs were disabled for flint ${config}. See ${log}" >&2
    rm -f "$PENDING_JSONL"
    PENDING_JSONL=""
    return 1
  fi
  commit_runs
}

run_vllm() {
  local config="$1"
  local model_id="$2"
  local model_dir="$3"
  local log="${OUT}/logs/vllm-${config}.log"
  load_vllm_help
  local -a args=(
    "${VENV}/bin/vllm" serve "$model_dir"
    --host 127.0.0.1
    --port "$PORT"
    --dtype bfloat16
    --max-model-len 2048
    --max-num-seqs 32
    --gpu-memory-utilization 0.90
  )
  if vllm_has "--served-model-name"; then
    args+=(--served-model-name "$model_id")
  fi
  if vllm_has "--generation-config"; then
    args+=(--generation-config vllm)
  else
    die "this vLLM build has no --generation-config; the checkpoint sampling defaults would change the run"
  fi
  if vllm_has "--disable-prefix-caching"; then
    args+=(--disable-prefix-caching)
  elif vllm_has "--no-enable-prefix-caching"; then
    args+=(--no-enable-prefix-caching)
  else
    echo "WARN: this vLLM build has no flag to disable prefix caching"
  fi
  if vllm_has "--max-num-batched-tokens"; then
    args+=(--max-num-batched-tokens 4096)
  fi
  start_server "$log" "${args[@]}"
  wait_health "$log" 600 || return 1
  bench_levels vllm "$config" "$model_id" bf16 none no "" "$log" || return 1
  commit_runs
}

llama_gpu_ok() {
  local log="$1"
  local line
  line="$(grep -E 'offloaded [0-9]+/' "$log" | tail -n 1 || true)"
  if [[ -z "$line" ]]; then
    echo "llama.cpp log has no layer-offload line. See ${log}" >&2
    return 1
  fi
  if [[ "$line" == *"offloaded 0/"* ]]; then
    echo "llama.cpp offloaded no layers (${line}). See ${log}" >&2
    return 1
  fi
  echo "llama.cpp ${line}"
}

run_llama() {
  local config="$1"
  local model_id="$2"
  local gguf="$3"
  local quant="$4"
  local log="${OUT}/logs/llamacpp-${config}.log"
  local http_threads=1
  local c
  for c in "${CONCURRENCIES[@]}"; do
    if [[ "$c" -gt "$http_threads" ]]; then
      http_threads="$c"
    fi
  done
  local -a args=(
    "$LLAMA_SERVER"
    -m "$gguf"
    --host 127.0.0.1
    --port "$PORT"
    -ngl all
    -c 16384
    -np 32
    -b 2048
    --alias "$model_id"
  )
  # The layer-offload line is verbose. Pass one documented flag, preferring
  # the short form this harness was run with on llama.cpp v1.0.0.
  if llama_has "-lv"; then
    args+=(-lv 4)
  elif llama_has "--log-verbosity"; then
    args+=(--log-verbosity 4)
  elif llama_has "--verbosity"; then
    args+=(--verbosity 4)
  else
    echo "WARN: llama-server has no -lv, --log-verbosity, or --verbosity; the offload check may not see a log line"
  fi
  if llama_has "--threads-http"; then
    args+=(--threads-http "$http_threads")
  fi
  if llama_has "--flash-attn"; then
    args+=(--flash-attn on)
  else
    echo "WARN: llama-server has no --flash-attn"
  fi
  if llama_has "--no-cache-prompt"; then
    args+=(--no-cache-prompt)
  fi
  if llama_has "--kv-unified"; then
    args+=(--kv-unified)
  fi
  if llama_has "--cont-batching"; then
    args+=(--cont-batching)
  fi
  start_server "$log" "${args[@]}"
  wait_health "$log" 300 || return 1
  llama_gpu_ok "$log" || return 1
  bench_levels llamacpp "$config" "$model_id" gguf "$quant" no "" "$log" || return 1
  commit_runs
}

load_vllm_help() {
  if [[ -n "$VLLM_HELP" ]]; then
    return 0
  fi
  # vLLM 0.34 prints a group index for `--help` and lists flags under
  # `--help=all`. Older releases reject that form, so fall back to `--help`
  # when the long output does not mention a flag the server always has.
  VLLM_HELP="$("${VENV}/bin/vllm" serve --help=all 2>&1 || true)"
  if ! grep -q -F -- "--port" <<<"$VLLM_HELP"; then
    VLLM_HELP="$("${VENV}/bin/vllm" serve --help 2>&1 || true)"
  fi
  [[ -n "$VLLM_HELP" ]] || die "vllm serve --help produced no output"
}

vllm_has() {
  grep -q -F -- "$1" <<<"$VLLM_HELP"
}

llama_has() {
  grep -q -F -- "$1" <<<"$LLAMA_HELP"
}

curl_to() {
  local url="$1"
  local out="$2"
  local -a resume=()
  if [[ -s "${out}.partial" ]]; then
    resume=(-C -)
  fi
  if curl -fL --retry 5 --retry-delay 2 --connect-timeout 30 \
    ${resume[@]+"${resume[@]}"} "${AUTH[@]}" -o "${out}.partial" "$url"; then
    mv "${out}.partial" "$out"
    return 0
  fi
  rm -f "${out}.partial"
  if [[ "${#resume[@]}" -gt 0 ]]; then
    echo "retrying ${url} without resume" >&2
    if curl -fL --retry 5 --retry-delay 2 --connect-timeout 30 \
      "${AUTH[@]}" -o "${out}.partial" "$url"; then
      mv "${out}.partial" "$out"
      return 0
    fi
    rm -f "${out}.partial"
  fi
  return 1
}

reject_tiny_weight() {
  local out="$1"
  local size
  size="$(stat -c%s "$out")"
  if [[ "$size" -lt 1000000 ]]; then
    echo "download ${out} is only ${size} bytes" >&2
    rm -f "$out"
    return 1
  fi
}

hf_get() {
  local model_id="$1"
  local name="$2"
  local dest="$3"
  local mode="$4"
  local out="${dest}/${name}"
  local url="https://huggingface.co/${model_id}/resolve/main/${name}"
  if [[ -s "$out" ]]; then
    case "$name" in
      *.safetensors | *.gguf)
        if reject_tiny_weight "$out"; then
          return 0
        fi
        ;;
      *) return 0 ;;
    esac
  fi
  mkdir -p "$(dirname "$out")"
  echo "download ${url}"
  if ! curl_to "$url" "$out"; then
    if [[ "$mode" == "required" ]]; then
      echo "failed to download ${url}" >&2
      return 1
    fi
    return 0
  fi
  case "$name" in
    *.safetensors | *.gguf)
      if ! reject_tiny_weight "$out"; then
        if [[ "$mode" == "required" ]]; then
          return 1
        fi
        return 0
      fi
      ;;
  esac
}

download_url() {
  local url="$1"
  local out="$2"
  if [[ -s "$out" ]] && reject_tiny_weight "$out"; then
    return 0
  fi
  mkdir -p "$(dirname "$out")"
  echo "download ${url}"
  if ! curl_to "$url" "$out"; then
    echo "failed to download ${url}" >&2
    return 1
  fi
  reject_tiny_weight "$out"
}

download_hf_snapshot() {
  local model_id="$1"
  local dest="$2"
  mkdir -p "$dest"
  hf_get "$model_id" config.json "$dest" required
  hf_get "$model_id" tokenizer.json "$dest" required
  hf_get "$model_id" tokenizer_config.json "$dest" optional
  hf_get "$model_id" generation_config.json "$dest" optional
  hf_get "$model_id" vocab.json "$dest" optional
  hf_get "$model_id" merges.txt "$dest" optional
  hf_get "$model_id" special_tokens_map.json "$dest" optional
  if [[ -s "${dest}/model.safetensors" ]]; then
    reject_tiny_weight "${dest}/model.safetensors" || true
  fi
  if [[ ! -s "${dest}/model.safetensors" ]]; then
    hf_get "$model_id" model.safetensors "$dest" optional
  fi
  if [[ -s "${dest}/model.safetensors" ]]; then
    return 0
  fi
  hf_get "$model_id" model.safetensors.index.json "$dest" required
  python3 - "${dest}/model.safetensors.index.json" >"${dest}/.shards" <<'PY'
import json, sys
index = json.load(open(sys.argv[1], encoding="utf-8"))
files = sorted({value for value in index["weight_map"].values()})
print("\n".join(files))
PY
  local shard
  while IFS= read -r shard; do
    [[ -n "$shard" ]] || continue
    hf_get "$model_id" "$shard" "$dest" required
  done <"${dest}/.shards"
  [[ -s "${dest}/config.json" ]] || return 1
  [[ -s "${dest}/model.safetensors.index.json" ]] || return 1
}

download_needed() {
  if need_hf; then
    download_hf_snapshot "$MODEL_05" "$DIR_05"
    if ! skip_3b; then
      download_hf_snapshot "$MODEL_3" "$DIR_3"
    fi
  fi
  if ! skip_engine llamacpp; then
    download_url "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf" "$GGUF_05_Q8"
    download_url "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-fp16.gguf" "$GGUF_05_F16"
    if ! skip_3b; then
      download_url "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q8_0.gguf" "$GGUF_3_Q8"
    fi
    if [[ "${FLINT_LLAMA_F16_3B:-0}" == "1" ]]; then
      download_url "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-fp16-00001-of-00002.gguf" "$GGUF_3_F16_A"
      download_url "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-fp16-00002-of-00002.gguf" "$GGUF_3_F16_B"
    fi
  fi
}

apt_setup() {
  if [[ "$(id -u)" -eq 0 ]]; then
    APT=(env DEBIAN_FRONTEND=noninteractive apt-get)
  elif command -v sudo >/dev/null 2>&1; then
    APT=(sudo env DEBIAN_FRONTEND=noninteractive apt-get)
  else
    die "need root or sudo to install build packages"
  fi
  "${APT[@]}" update || die "apt-get update failed"
  "${APT[@]}" install -y \
    build-essential pkg-config libssl-dev curl ca-certificates \
    python3 python3-venv python3-pip cmake git ninja-build \
    || die "apt-get install failed"
  python3 -m venv --help >/dev/null 2>&1 || die "python3-venv is not usable after apt install"
  command -v ninja >/dev/null 2>&1 || die "ninja-build did not provide a ninja binary"
}

ensure_nvcc() {
  if ! command -v nvcc >/dev/null 2>&1; then
    if [[ -x /usr/local/cuda/bin/nvcc ]]; then
      export PATH="/usr/local/cuda/bin:${PATH}"
    else
      echo "nvcc not on PATH; installing nvidia-cuda-toolkit"
      "${APT[@]}" install -y nvidia-cuda-toolkit || die "could not install nvcc"
    fi
  fi
  command -v nvcc >/dev/null 2>&1 || die "nvcc is not on PATH after install"
  nvcc --version
  if [[ -d /usr/local/cuda/lib64 ]]; then
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
  fi
  local libdir
  for libdir in /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64 /usr/lib64; do
    if [[ -d "$libdir" ]]; then
      export LD_LIBRARY_PATH="${libdir}:${LD_LIBRARY_PATH:-}"
    fi
  done
}

ensure_rust() {
  if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -fsS https://sh.rustup.rs \
      | sh -s -- -y --default-toolchain 1.100.0 \
      || die "rustup install failed"
    # shellcheck disable=SC1091
    source "${HOME}/.cargo/env"
  fi
  command -v cargo >/dev/null 2>&1 || die "cargo is not on PATH"
  rustc --version
}

choose_python() {
  local candidate major minor
  for candidate in python3 python3.12 python3.11; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PYTHON="$candidate"
      break
    fi
  done
  [[ -n "$PYTHON" ]] || die "python3 is required"
  major="$("$PYTHON" -c 'import sys; print(sys.version_info.major)')"
  minor="$("$PYTHON" -c 'import sys; print(sys.version_info.minor)')"
  if [[ "$major" -lt 3 || ("$major" -eq 3 && "$minor" -lt 11) ]]; then
    "${APT[@]}" install -y python3.11 python3.11-venv || die "could not install Python 3.11"
    PYTHON=python3.11
  fi
  "$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' \
    || die "vLLM needs Python 3.11 or newer"
  echo "python $("$PYTHON" --version)"
}

detect_vllm_pin() {
  local major minor
  major="${DRIVER_CUDA%%.*}"
  minor="${DRIVER_CUDA#*.}"
  if [[ "$major" -ge 13 ]]; then
    VLLM_VERSION="0.34.0"
    VLLM_PIP=(vllm==0.34.0 --extra-index-url https://download.pytorch.org/whl/cu130)
  elif [[ "$major" -eq 12 && "$minor" -ge 8 ]]; then
    VLLM_VERSION="0.32.0"
    VLLM_PIP=(
      vllm==0.32.0
      --extra-index-url https://wheels.vllm.ai/0.32.0/cu129
      --extra-index-url https://download.pytorch.org/whl/cu129
    )
  else
    die "driver CUDA is ${DRIVER_CUDA}. vLLM 0.34 needs a CUDA 13 driver, and the CUDA 12 wheels stop at vLLM 0.32.0 (CUDA 12.8+). Skip vLLM with FLINT_SKIP_ENGINES=vllm or use a newer driver."
  fi
  echo "vLLM pin ${VLLM_VERSION} for driver CUDA ${DRIVER_CUDA}"
}

ensure_vllm() {
  choose_python
  detect_vllm_pin
  if [[ ! -x "${VENV}/bin/python" ]]; then
    "$PYTHON" -m venv "$VENV" || die "could not create ${VENV}"
  fi
  local have=""
  have="$("${VENV}/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || true)"
  if [[ "$have" == "$VLLM_VERSION" ]]; then
    echo "vLLM ${have} already installed"
    return 0
  fi
  echo "installing vLLM ${VLLM_VERSION}"
  "${VENV}/bin/python" -m pip install --disable-pip-version-check --upgrade pip \
    || die "pip upgrade failed"
  "${VENV}/bin/python" -m pip install --disable-pip-version-check "${VLLM_PIP[@]}" \
    || die "vLLM ${VLLM_VERSION} install failed"
  "${VENV}/bin/python" -c 'import vllm; print(vllm.__version__)' \
    || die "vLLM failed to import after install"
}

llama_cmake_has() {
  local name="$1"
  grep -Rqs -F --exclude-dir=.git --exclude-dir=build \
    --include='CMakeLists.txt' --include='*.cmake' \
    "$name" "$LLAMA_DIR"
}

ensure_llama() {
  command -v cmake >/dev/null 2>&1 || die "cmake is required to build llama.cpp"
  command -v nvcc >/dev/null 2>&1 || die "nvcc is required to build llama.cpp with CUDA"
  if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
    rm -rf "$LLAMA_DIR"
    git clone --depth 1 --branch "$LLAMA_REF" https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR" \
      || die "git clone of llama.cpp ${LLAMA_REF} failed"
  fi
  local cap
  cap="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  [[ -n "$cap" ]] || die "could not read the GPU compute capability"
  if [[ ! -x "$LLAMA_SERVER" ]]; then
    # A failed configure (the prebuilt web UI is the usual one) leaves a cache
    # that the next configure must not reuse.
    rm -rf "${LLAMA_DIR}/build"
    local -a cmake_args=(-S "$LLAMA_DIR" -B "${LLAMA_DIR}/build")
    if command -v ninja >/dev/null 2>&1; then
      cmake_args+=(-G Ninja)
    fi
    cmake_args+=(
      -DGGML_CUDA=ON
      -DCMAKE_BUILD_TYPE=Release
      -DCMAKE_CUDA_ARCHITECTURES="$cap"
    )
    # v1.0.0 defaults LLAMA_USE_PREBUILT_UI=ON. That download fails
    # ui_validate_assets. The benchmark only needs the HTTP API, so turn the
    # UI off when this checkout actually defines the option.
    if llama_cmake_has "LLAMA_BUILD_UI"; then
      cmake_args+=(-DLLAMA_BUILD_UI=OFF)
    fi
    if llama_cmake_has "LLAMA_USE_PREBUILT_UI"; then
      cmake_args+=(-DLLAMA_USE_PREBUILT_UI=OFF)
    fi
    cmake "${cmake_args[@]}" || die "llama.cpp configure failed"
    cmake --build "${LLAMA_DIR}/build" --config Release -j "$(nproc)" --target llama-server \
      || die "llama.cpp CUDA build failed"
  fi
  [[ -x "$LLAMA_SERVER" ]] || die "llama-server was not produced at ${LLAMA_SERVER}"
  LLAMA_HELP="$("$LLAMA_SERVER" --help 2>&1 || true)"
  llama_has "--alias" || die "llama-server ${LLAMA_REF} has no --alias"
  echo "llama.cpp ${LLAMA_REF} ready (CUDA arch ${cap})"
}

build_flint() {
  if skip_engine flint; then
    cargo build --release -p flint-bench || die "flint-bench build failed"
  else
    cargo build --release -p flint-server --features cuda || die "flint CUDA build failed"
    cargo build --release -p flint-bench || die "flint-bench build failed"
  fi
  [[ -x "${ROOT}/target/release/flint-bench" ]] || die "flint-bench binary is missing"
}

ensure_matplotlib() {
  if python3 -c 'import matplotlib' >/dev/null 2>&1; then
    return 0
  fi
  python3 -m pip install --disable-pip-version-check matplotlib \
    || python3 -m pip install --disable-pip-version-check --break-system-packages matplotlib \
    || echo "WARN: matplotlib install failed; charts will be skipped after the run"
}

write_meta() {
  GPU_NAME="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=name --format=csv,noheader | head -n 1 | sed 's/^ *//;s/ *$//')"
  local vllm_meta="${VLLM_VERSION:-skipped}"
  local llama_meta="skipped"
  if ! skip_engine llamacpp; then
    llama_meta="$LLAMA_REF"
  fi
  if skip_engine vllm; then
    vllm_meta="skipped"
  fi
  GPU_NAME="$GPU_NAME" DRIVER_CUDA="$DRIVER_CUDA" MAX_TOKENS="$MAX_TOKENS" \
    ENDPOINT="$ENDPOINT" VLLM_META="$vllm_meta" LLAMA_META="$llama_meta" \
    CONCURRENCY_TEXT="${CONCURRENCIES[*]}" \
    GIT_SHA="$(git -C "$ROOT" rev-parse --short HEAD)" \
    python3 - "${OUT}/meta.json" "$PROMPTS" <<'PY'
import json, os, sys
prompts = []
for line in open(sys.argv[2], encoding="utf-8"):
    line = line.strip()
    if line and not line.startswith("#"):
        prompts.append(line)
meta = {
    "gpu": os.environ.get("GPU_NAME", ""),
    "driver_cuda": os.environ.get("DRIVER_CUDA", ""),
    "max_tokens": int(os.environ["MAX_TOKENS"]),
    "temperature": 0,
    "endpoint": os.environ["ENDPOINT"],
    "ignore_eos": True,
    "concurrencies": [int(part) for part in os.environ["CONCURRENCY_TEXT"].split()],
    "prompts": prompts,
    "vllm_version": os.environ.get("VLLM_META", "skipped"),
    "llamacpp_ref": os.environ.get("LLAMA_META", "skipped"),
    "flint_git": os.environ.get("GIT_SHA", ""),
}
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump(meta, handle, indent=2)
    handle.write("\n")
PY
}

preflight() {
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is not on PATH. This harness needs an NVIDIA driver and a GPU."
  nvidia-smi -i "$GPU_INDEX" || die "nvidia-smi could not query GPU ${GPU_INDEX}"
  export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
  DRIVER_CUDA="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
  [[ -n "$DRIVER_CUDA" ]] || die "could not read the CUDA version from nvidia-smi"
  require_uint FLINT_PORT "$PORT" 1
  require_uint FLINT_BENCH_MAX_TOKENS "$MAX_TOKENS" 1
  case "$ENDPOINT" in
    chat | completions) ;;
    *) die "FLINT_BENCH_ENDPOINT must be chat or completions" ;;
  esac
  local raw item
  raw="${FLINT_BENCH_CONCURRENCY:-1 8 32}"
  # shellcheck disable=SC2206
  CONCURRENCIES=($raw)
  [[ "${#CONCURRENCIES[@]}" -gt 0 ]] || die "FLINT_BENCH_CONCURRENCY is empty"
  for item in "${CONCURRENCIES[@]}"; do
    require_uint "concurrency" "$item" 1
  done
  if skip_engine flint && skip_engine vllm && skip_engine llamacpp; then
    die "FLINT_SKIP_ENGINES skipped every engine"
  fi
  [[ -s "$PROMPTS" ]] || die "missing ${PROMPTS}"
  command -v setsid >/dev/null 2>&1 || die "setsid is required"
  local free_gb
  free_gb="$(df -BG "$ROOT" | awk 'NR == 2 { gsub(/G/, "", $4); print $4 }')"
  if [[ "$free_gb" =~ ^[0-9]+$ && "$free_gb" -lt 25 ]]; then
    echo "WARN: ${free_gb}GB free on the filesystem holding ${ROOT}. Weights, vLLM, and the llama.cpp build want about 25GB."
  fi
  local token="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
  if [[ -n "$token" ]]; then
    AUTH+=(-H "Authorization: Bearer ${token}")
  fi
}

echo "==== flint bench_compare $(date -u +%Y-%m-%dT%H:%M:%SZ) ===="
preflight
echo "GPU index ${GPU_INDEX}, driver CUDA ${DRIVER_CUDA}, port ${PORT}"
echo "max_tokens=${MAX_TOKENS} temperature=0 endpoint=${ENDPOINT} ignore_eos=true"
echo "concurrencies: ${CONCURRENCIES[*]}"
echo "Expected runtime on a fresh RTX 4090 pod: about 35 to 45 minutes."
echo "Output: ${OUT}"

apt_setup
# Install matplotlib before downloads and builds. The EXIT trap charts whatever
# runs.jsonl already contains, including when a later step fails.
ensure_matplotlib
ensure_nvcc
ensure_rust
SERVER_MAX_NEW="$MAX_TOKENS"
if [[ "$SERVER_MAX_NEW" -lt 512 ]]; then
  SERVER_MAX_NEW=512
fi

download_needed >"${OUT}/logs/download.log" 2>&1 &
DL_PID=$!
echo "downloading weights in the background (log ${OUT}/logs/download.log)"
build_flint
if ! wait "$DL_PID"; then
  DL_PID=""
  echo "---- download log (tail) ----" >&2
  tail -n 60 "${OUT}/logs/download.log" >&2 || true
  die "model download failed"
fi
DL_PID=""
echo "downloads finished elapsed=$(fmt_elapsed)"

if ! skip_engine vllm; then
  ensure_vllm
fi
if ! skip_engine llamacpp; then
  ensure_llama
fi
write_meta

export VLLM_NO_USAGE_STATS=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export TOKENIZERS_PARALLELISM=false

if ! skip_engine flint; then
  run_config "flint 0.5B bf16" run_flint 0.5b-bf16 "$MODEL_05" "$DIR_05" none
  run_config "flint 0.5B int8" run_flint 0.5b-int8 "$MODEL_05" "$DIR_05" int8
  if ! skip_3b; then
    run_config "flint 3B bf16" run_flint 3b-bf16 "$MODEL_3" "$DIR_3" none
    run_config "flint 3B bf16 + 0.5B int8 draft" run_flint 3b-bf16-spec "$MODEL_3" "$DIR_3" none "$DIR_05"
  fi
fi
if ! skip_engine vllm; then
  run_config "vLLM 0.5B bf16" run_vllm 0.5b-bf16 "$MODEL_05" "$DIR_05"
  if ! skip_3b; then
    run_config "vLLM 3B bf16" run_vllm 3b-bf16 "$MODEL_3" "$DIR_3"
  fi
fi
if ! skip_engine llamacpp; then
  run_config "llama.cpp 0.5B Q8_0" run_llama 0.5b-q8_0 "$MODEL_05" "$GGUF_05_Q8" q8_0
  run_config "llama.cpp 0.5B f16" run_llama 0.5b-f16 "$MODEL_05" "$GGUF_05_F16" f16
  if ! skip_3b; then
    run_config "llama.cpp 3B Q8_0" run_llama 3b-q8_0 "$MODEL_3" "$GGUF_3_Q8" q8_0
  fi
  if [[ "${FLINT_LLAMA_F16_3B:-0}" == "1" ]]; then
    run_config "llama.cpp 3B f16" run_llama 3b-f16 "$MODEL_3" "$GGUF_3_F16_A" f16
  fi
fi

echo "measured runs are in ${OUT}"
