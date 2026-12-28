#!/usr/bin/env bash
# Single-Spark (NVIDIA GB10 / SM121, 128 GiB unified memory) launcher for Qwen4-35B-A3B (v3 DSpine2-b8 / DFlash2)
# Usage:
#   ./run.sh serve   [extra flare run args...]   # Launch optimized OpenAI-compatible server
#   ./run.sh export                              # Export v3 DSpine2-b8 (or SPEC_METHOD=dflash2) core
#   ./run.sh bench                               # Run full v3 verification + long-context sweep
set -Eeuo pipefail

ROOT="${QWEN4_V3_ROOT:-$HOME/qwen4-v3-dspine2}"
SPEC_METHOD="${SPEC_METHOD:-dspine2}"
DRAFT_PROJ_QUANT="${DRAFT_PROJ_QUANT:-nvfp4_tail}"
FLARE_BIN="${FLARE_BIN:-$ROOT/hyperflare/flare-cli/target/release/flare}"
IGNITION_BIN="${IGNITION_BIN:-$ROOT/bin/ignition}"
CORE_CONFIG="${CORE_CONFIG:-$ROOT/configs/qwen4-v3.toml}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/Qwen4-35B-A3B-NVFP4}"
DSPINE2_DIR="${DSPINE2_DIR:-$ROOT/models/Qwen4-35B-A3B-DSpine2-b8}"
ENTRY_FILE="${ENTRY_FILE:-$ROOT/configs/v31-dspine2-nvfp4tail.entry}"
TRUST_STORE="${TRUST_STORE:-$ROOT/configs/trust.toml}"
PUBLISHER_KEYS="${PUBLISHER_KEYS:-$ROOT/configs/development-publisher.json}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# Proven v3 Helios scheduler default on GB10 (SM121): slash multi-agent P50 TTFT by -10% to -21%
# while preserving Dec 27 Helios's packed adaptive prefix allocation at batch=8.
export FLARE_PREFILL_PRIORITY="${FLARE_PREFILL_PRIORITY:-16}"

# Wrap with systemd-run when memlock is capped (e.g. Tailscale/OpenSSH sessions) so b12x io_uring succeeds.
maybe_systemd_run() {
  local memlock
  memlock="$(ulimit -l || echo 0)"
  if [ "$memlock" != "unlimited" ] && command -v systemd-run >/dev/null 2>&1; then
    exec systemd-run --user --pipe --wait --collect \
      --property=LimitMEMLOCK=infinity \
      --setenv="FLARE_PREFILL_PRIORITY=$FLARE_PREFILL_PRIORITY" \
      "$@"
  else
    exec "$@"
  fi
}

cmd="${1:-serve}"
shift || true

case "$cmd" in
  export)
    DRAFT_ARGS=()
    if [ "$SPEC_METHOD" = "dspine2" ]; then
      DRAFT_ARGS=(--draft-checkpoint "$DSPINE2_DIR")
      if [ -n "$DRAFT_PROJ_QUANT" ] && [ "$DRAFT_PROJ_QUANT" != "none" ]; then
        DRAFT_ARGS+=(--draft-projection-quantization "$DRAFT_PROJ_QUANT")
      fi
    fi
    maybe_systemd_run "$IGNITION_BIN" export "$MODEL_DIR" \
      --config "$CORE_CONFIG" \
      --max-concurrency 8 \
      --image-concurrency 4 \
      --speculative-method "$SPEC_METHOD" \
      "${DRAFT_ARGS[@]}" \
      --mtp-draft-tokens 7 \
      --speculative-token-capacity 64 \
      --force-moe-decode-a16 \
      --online-mxfp8 \
      --draft-head-quantization nvfp4 \
      --autotune-effort default \
      "$@"
    ;;

  serve)
    CORE_ENTRY="${CORE_ENTRY:-$(cat "$ENTRY_FILE")}"
    APPROVAL_ARGS=()
    if [ -f "$PUBLISHER_KEYS" ] && [ -f "$TRUST_STORE" ]; then
      FP="$("$FLARE_BIN" inspect "$CORE_ENTRY" --json --publisher-keys "$PUBLISHER_KEYS" --trust-store "$TRUST_STORE" \
        | python3 -c 'import json,sys; c=json.load(sys.stdin)["core"]; p=c.get("publisher"); print(p["fingerprint"] if isinstance(p,dict) else c.get("publisher_fingerprint",""))')"
      NS="$("$FLARE_BIN" inspect "$CORE_ENTRY" --json --publisher-keys "$PUBLISHER_KEYS" --trust-store "$TRUST_STORE" \
        | python3 -c 'import json,sys; c=json.load(sys.stdin)["core"]; p=c.get("publisher"); print((p.get("namespace") if isinstance(p,dict) else p) or "local-development")')"
      APPROVAL_ARGS=(
        --publisher-keys "$PUBLISHER_KEYS"
        --trust-store "$TRUST_STORE"
        --dangerously-approve-key "$FP"
        --dangerously-accept-publisher "$NS"
      )
    fi
    maybe_systemd_run "$FLARE_BIN" run "$CORE_ENTRY" \
      --config "$CORE_CONFIG" \
      --gpus 0 \
      --host "$HOST" \
      --port "$PORT" \
      --no-advertise \
      "${APPROVAL_ARGS[@]}" \
      --mtp-draft-tokens 7 \
      --mtp-adaptive-verification \
      --embedding-table-storage ram \
      --prefix-cache-memory 16G \
      --scheduler-policy throughput \
      "$@"
    ;;

  bench)
    CORE_ENTRY="${CORE_ENTRY:-$(cat "$ENTRY_FILE")}"
    maybe_systemd_run python3 "$ROOT/scripts/run_v3_bench.py" \
      --tag "v3-${SPEC_METHOD}-verify-$(date +%Y%m%dT%H%M%S)" \
      --entry "$CORE_ENTRY" \
      "$@"
    ;;

  *)
    echo "Usage: $0 {serve|export|bench} [extra args...]" >&2
    exit 2
    ;;
esac
