#!/usr/bin/env bash
# Explicit queues only. No queue opens held-out test sets or runs joint training.
set -euo pipefail
base="$(cd -- "$(dirname -- "$0")" && pwd -P)"
errors=0

run_step() {
    local status label="$1"
    case "$1" in
        preflight|smoke) label="$1 $3" ;;
        real)
            label="$1 $3"
            if [[ "${!#}" == --exclude-train ]]; then label="$label --exclude-train"; fi
            ;;
    esac
    printf '\n[%s] %s\n' "$(date -u +%FT%TZ)" "$label"
    bash "$base/run.sh" "$@" || {
        status=$?
        printf 'Failed: %s (exit %s)\n' "$label" "$status" >&2
        # An operator interrupt should never advance to another job.
        case "$status" in 129|130|143) exit "$status" ;; esac
        return "$status"
    }
}

zinc_validation() {
    if ! run_step real --dataset ZINC --split val "$@"; then
        echo "ZINC --exclude-train skipped. Validation failed." >&2
        return 1
    fi

    # The reader validates v1 metadata and parses only the requested splits.
    if [[ -n "${ZINC_TRAIN_JSON:-}" ]]; then
        if [[ ! -f "$ZINC_TRAIN_JSON" ]]; then
            echo "ZINC --exclude-train skipped. ZINC_TRAIN_JSON file missing." >&2
            return 0
        fi
        set -- "$@" "--train-data=$ZINC_TRAIN_JSON"
    elif [[ -n "${ZINC_JSON:-}" ]]; then
        if [[ ! -f "$ZINC_JSON.source.json" ]]; then
            echo "ZINC --exclude-train skipped. For separate files set ZINC_TRAIN_JSON."
            return 0
        fi
    elif [[ ! -f "$ZINC_PYG/subset/processed/train.pt" ]]; then
        echo "ZINC --exclude-train skipped. No trusted subset/processed/train.pt."
        return 0
    fi
    run_step real --dataset ZINC --split val "$@" --exclude-train
}

train_after_smoke() {
    if run_step smoke --part "$1"; then
        run_step "$@" || errors=1
    else
        echo "$1 skipped. Its smoke check failed." >&2
        errors=1
    fi
}

if [[ $# != 1 ]]; then
    echo "Usage: bash queue.sh cpu|gpu|expand" >&2
    exit 2
fi
case "$1" in
    cpu)
        if [[ -n "${ZINC_JSON:-}" && -n "${ZINC_PYG:-}" ]]; then
            echo "Set exactly one ZINC input" >&2
            exit 2
        fi
        if [[ -n "${ZINC_TRAIN_JSON:-}" && -z "${ZINC_JSON:-}" ]]; then
            echo "ZINC_TRAIN_JSON requires ZINC_JSON" >&2
            exit 2
        fi
        export CUDA_VISIBLE_DEVICES=""
        run_step verify
        run_step preflight --part cpu
        count=0
        if [[ -n "${ZINC_JSON:-}" ]]; then
            zinc_validation "--data=$ZINC_JSON" || errors=1
            count=$((count+1))
        elif [[ -n "${ZINC_PYG:-}" ]]; then
            if run_step preflight --part pyg; then
                zinc_validation "--trusted-pyg=$ZINC_PYG" || errors=1
            else
                echo "ZINC skipped. PyG preflight failed." >&2
                errors=1
            fi
            count=$((count+1))
        else
            echo "ZINC validation skipped. Set ZINC_JSON or ZINC_PYG."
        fi
        if [[ -n "${TU_ROOT:-}" ]]; then
            for name in MUTAG PROTEINS COLLAB; do
                found=0
                for dir in "$TU_ROOT" "$TU_ROOT/raw" "$TU_ROOT/$name" "$TU_ROOT/$name/raw"; do
                    if [[ -f "$dir/${name}_graph_indicator.txt" ]]; then found=1;break;fi
                done
                if [[ "$found" == 1 ]]; then
                    run_step real --dataset "$name" "--data=$TU_ROOT" || errors=1
                    count=$((count+1))
                else
                    echo "$name skipped. No graph indicator found."
                fi
            done
        else
            echo "TU collections skipped. Set TU_ROOT."
        fi
        if [[ "$count" == 0 ]]; then echo "No local panel was supplied." >&2; exit 2; fi
        ;;
    gpu|expand)
        run_step verify
        run_step gpu-check
        if [[ "$1" == gpu ]]; then
            if run_step preflight --part profile; then
                run_step profile || errors=1
            else
                echo "Profile skipped. Its preflight failed." >&2
                errors=1
            fi
            train_after_smoke router --stage train --steps 1000 --seeds 0 1 2 3 4
            train_after_smoke executor --steps 1000 --depths 4 --seeds 0
        else
            train_after_smoke executor --steps 1000 --depths 4 5 6 7 --seeds 0 1 2 3 4
        fi
        ;;
    *)
        echo "Usage: bash queue.sh cpu|gpu|expand" >&2
        exit 2
        ;;
esac
run_step collect
exit "$errors"
