#!/usr/bin/env bash
# Reruns made after the first full run, into a folder of their own (copied into benchmarks/results):
#   stripes (GPU and CPU) and batch     the grid period that falls on the database period of T* is dropped
#   cs-divn                             SuiteSpot on the objective of CS_Selection (divisor n), both scorings
#   repeat_cpu_a, repeat_cpu_b          the three methods, annealing included, in two CPU processes
#   ablation                            sweep limit 1000 instead of 200
# Usage (from the repository root):  GPU=1 bash benchmarks/review_rerun.sh [step ...]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=benchmarks/results_review
LOGS=$OUT/logs
mkdir -p "$LOGS"
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU to the one device to use}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export SUITESPOT_RESULTS="$PWD/$OUT"
CACHE="$PWD/benchmarks/.jax_cache"

guard () {   # other compute jobs on the device, its use, the load average
  echo "$(date +%FT%T),$1,$2,\"$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr '\n' ';')\",\"$(nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')\",$(cut -d' ' -f1-3 /proc/loadavg | tr ' ' ',')" >> "$LOGS/guard.csv"
}

step () {   # $1 = tag, rest = command; skipped when its log ends with "end <tag>"
  local tag="$1"; shift
  if grep -q "end $tag\$" "$LOGS/$tag.log" 2>/dev/null; then echo "$(date +%T) skip $tag"; return 0; fi
  guard "$tag" start
  "$@" >> "$LOGS/$tag.log" 2>&1
  echo "$(date +%T) end $tag" >> "$LOGS/$tag.log"; guard "$tag" end; echo "$(date +%T) ok   $tag"
}

chunk () {   # $1 = tag, $2 = chunk spec of run_experiments.py, rest = env settings
  local tag="$1" spec="$2"; shift 2
  step "$tag" env "$@" SUITESPOT_CHUNK="$tag" $PY -W ignore::RuntimeWarning benchmarks/run_experiments.py "$spec"
}

$PY -c "import suitespot, sys; print('suitespot from', suitespot.__file__); sys.exit(0 if suitespot.__file__.startswith('$PWD/') else 1)" \
  | tee -a "$LOGS/environment.txt"

[ $# -eq 0 ] && set -- stripes stripes_cpu batch cs_divn repeat_cpu ablation
for s in "$@"; do
  case "$s" in
    stripes)     chunk stripes stripes -u JAX_COMPILATION_CACHE_DIR ;;   # first calls include compilation
    stripes_cpu) chunk stripes_cpu stripes -u JAX_COMPILATION_CACHE_DIR JAX_PLATFORMS=cpu ;;
    batch)       chunk batch batch JAX_COMPILATION_CACHE_DIR="$CACHE" ;;
    cs_divn)     step cs_divn env JAX_COMPILATION_CACHE_DIR="$CACHE" $PY -W ignore::RuntimeWarning \
                   benchmarks/compare_cs_matlab.py --divisor-n benchmarks/results/matlab ;;
    repeat_cpu)  for t in a b; do
                   step "repeat_cpu_$t" env JAX_PLATFORMS=cpu SUITESPOT_RESULTS="$PWD/$OUT" $PY -W ignore::RuntimeWarning \
                     benchmarks/repeat_runs.py "cpu_$t"
                 done ;;
    ablation)    chunk ablation ablation JAX_COMPILATION_CACHE_DIR="$CACHE" ;;
    *) echo "unknown step $s"; exit 2 ;;
  esac
done
echo "$(date +%T) all done"
