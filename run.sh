#!/usr/bin/env bash
# Single-Spark (NVIDIA GB10 / SM121, 128 GiB unified memory) launcher for Qwen4-35B-A3B
# Usage:
#   ./run.sh serve   [extra flare run args...]   # Launch optimized OpenAI-compatible server
#   ./run.sh export                              # Export Opt1 core from local checkpoints
#   ./run.sh bench                               # Run full verification benchmark suite
set -Eeuo pipefail

ROOT="${QWEN4_OPT_ROOT:-$HOME/hillclimb/qwen4-35b-opt}"
FLARE_BIN="${FLARE_BIN:-$ROOT/hyperflare/flare-cli/target/release/flare}"
IGNITION_BIN="${IGNITION_BIN:-$ROOT/recipes/.venv/bin/ignition}"
CORE_CONFIG="${CORE_CONFIG:-$ROOT/configs/qwen4.toml}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/Qwen4-35B-A3B-NVFP4}"
DFLASH2_DIR="${DFLASH2_DIR:-$ROOT/models/Qwen4-35B-A3B-Dflash2}"
ENTRY_FILE="${ENTRY_FILE:-$ROOT/configs/opt1-dflash2.entry}"
TRUST_STORE="${TRUST_STORE:-$ROOT/configs/benchmark-trust.toml}"
PUBLISHER_KEYS="${PUBLISHER_KEYS:-$ROOT/configs/development-publisher.json}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# Proven Pareto-optimal Helios scheduler settings on GB10 (SM121)
export FLARE_PREFILL_PRIORITY="${FLARE_PREFILL_PRIORITY:-16}"
export FLARE_COLD_CHECKPOINT_PRIOR="${FLARE_COLD_CHECKPOINT_PRIOR:-1}"
export FLARE_SPEC_WIDTH_BY_BATCH="${FLARE_SPEC_WIDTH_BY_BATCH:-8:3}"
export FLARE_DFLASH2_PATH="$DFLASH2_DIR"

# Wrap with systemd-run when memlock is capped (e.g. Tailscale/OpenSSH sessions) so b12x io_uring succeeds.
maybe_systemd_run() {
  local memlock
  memlock="$(ulimit -l || echo 0)"
  if [ "$memlock" != "unlimited" ] && command -v systemd-run >/dev/null 2>&1; then
    exec systemd-run --user --pipe --wait --collect \
      --setenv="FLARE_PREFILL_PRIORITY=$FLARE_PREFILL_PRIORITY" \
      --setenv="FLARE_COLD_CHECKPOINT_PRIOR=$FLARE_COLD_CHECKPOINT_PRIOR" \
      --setenv="FLARE_SPEC_WIDTH_BY_BATCH=$FLARE_SPEC_WIDTH_BY_BATCH" \
      --setenv="FLARE_DFLASH2_PATH=$FLARE_DFLASH2_PATH" \
      "$@"
  else
    exec "$@"
  fi
}

cmd="${1:-serve}"
shift || true

case "$cmd" in
  export)
    maybe_systemd_run "$IGNITION_BIN" export "$MODEL_DIR" \
      --config "$CORE_CONFIG" \
      --repo-id "local-inference-lab/Qwen4-35B-A3B-NVFP4" \
      --gpus 0 \
      --verbose \
      --compile-workers 8 \
      --max-concurrency 8 \
      --image-concurrency 4 \
      --speculative-method dflash2 \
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
    maybe_systemd_run python3 "$ROOT/scripts/run_arm_bench.py" \
      --tag "qwen4-35b-verify-$(date +%Y%m%dT%H%M%S)" \
      --entry "$CORE_ENTRY" \
      --serve-flags "--mtp-draft-tokens 7 --mtp-adaptive-verification --embedding-table-storage ram --prefix-cache-memory 16G --scheduler-policy throughput" \
      --env "FLARE_PREFILL_PRIORITY=$FLARE_PREFILL_PRIORITY" \
      --env "FLARE_COLD_CHECKPOINT_PRIOR=$FLARE_COLD_CHECKPOINT_PRIOR" \
      --env "FLARE_SPEC_WIDTH_BY_BATCH=$FLARE_SPEC_WIDTH_BY_BATCH" \
      "$@"
    ;;

  *)
    echo "Usage: $0 {serve|export|bench} [extra args...]" >&2
    exit 2
    ;;
esac
