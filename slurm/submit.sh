#!/usr/bin/env bash
# One allocation per invocation, without arrays or dependent-job fan-out.
set -euo pipefail
stage="${1:?Usage: bash slurm/submit.sh STAGE}"
case "$stage" in preprocess|cache|legacy-audit|legacy-train|legacy-predict|smoke|pilot|numeric|obs-audit|normalize|train-upstream|forecast|pairs|train-correctors|validate|learn|test|later|report|export) ;; *) printf 'Run review/approval stages interactively; unknown stage: %s\n' "$stage" >&2; exit 2 ;; esac
export TS_RELEASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TS_STAGE="$stage" TS_CPUS="${TS_CPUS:-8}" TS_WORKERS="${TS_WORKERS:-4}" TS_GPUS="${TS_GPUS:-1}"
for n in "$TS_CPUS" "$TS_WORKERS" "$TS_GPUS"; do [[ "$n" =~ ^[1-9][0-9]*$ ]] || exit 2; done
(( TS_WORKERS <= TS_CPUS )) || { printf 'Workers exceed allocated CPUs\n' >&2; exit 2; }
mkdir -p "$TS_RELEASE_ROOT/logs"
partition="${TS_CPU_PARTITION:-${TS_PARTITION:-5090}}"
case "$stage" in preprocess|legacy-train|legacy-predict|smoke|train-upstream|forecast|train-correctors|validate|learn|test|later)
 [[ -z "${TS_CPU_PARTITION:-}" ]] || { printf 'GPU stage cannot use TS_CPU_PARTITION\n' >&2; exit 2; } ;;
esac
options=(--job-name="TS-$stage" --nodes=1 --ntasks=1 --cpus-per-task="$TS_CPUS"
 --mem="${TS_MEM:-64G}" --time="${TS_WALLTIME:-24:00:00}" --partition="$partition"
 --chdir="$TS_RELEASE_ROOT" --output="$TS_RELEASE_ROOT/logs/$stage-%j.out"
 --error="$TS_RELEASE_ROOT/logs/$stage-%j.err" --export=ALL)
if [[ -z "${TS_CPU_PARTITION:-}" ]]; then options+=(--gres="gpu:$TS_GPUS"); fi
exclude="${TS_EXCLUDE-node-5090-2}"
[[ -z "$exclude" ]] || options+=(--exclude="$exclude")
[[ -z "${TS_ACCOUNT:-}" ]] || options+=(--account="$TS_ACCOUNT")
[[ -z "${TS_QOS:-}" ]] || options+=(--qos="$TS_QOS")
"${TS_BATCH:-yhbatch}" "${options[@]}" "$TS_RELEASE_ROOT/slurm/job.sh"
