#!/usr/bin/env bash
# Every run behind the paper.  Each chunk runs in its own process (a crashed chunk is retried up to
# five times; compiled kernels are cached on disk, so a retry does not compile them again).
#
#   [GPU=<index>] bash benchmarks/run_all.sh [stage ...]
#
# Stages, in this order (default: all of them):
#   suitespot H+V, CS, quality against time, batches, scaling (GPU and CPU), ablation, feasibility,
#             strict mode of legacy/gmsm2022 (cross-check only), method comparison on H+V (GPU and CPU)
#             with first-call times without the compile cache
#   matlab    CS_Selection as distributed and with a no-op progress bar (needs MATLAB and
#             benchmarks/external/CS_Selection)
#   cs        SuiteSpot on the CS_Selection problems, correlation term, method comparison on the
#             CS_Selection problem (needs the matlab stage)
#   opencl    the OpenCL notebook of Shokrabadi et al. (2022) for every (suite size, seed): hours;
#             needs pyopencl
#   post      scoring of the OpenCL suites, strict-mode parity, correlation yardstick
#   large     256 conditional spectra in one call against one call each; peak GPU memory and time on the
#             whole database, replicated up to 8 times, with and without the correlation term
#   largecpu  the grid of conditional spectra and the whole database (one copy) on the CPU; not in the default
#
# GPU pins one device (CUDA_VISIBLE_DEVICES) for JAX and for OpenCL.  On a shared machine, the jobs
# of other users on that device and the load average are logged before and after every chunk
# (results/logs/guard.csv), and the device state every 5 s (results/logs/power_*.csv).
# Results: benchmarks/results/.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOGS=benchmarks/results/logs
mkdir -p "$LOGS"
if [ -n "${GPU:-}" ]; then export CUDA_VISIBLE_DEVICES="$GPU"; SMI_DEV="-i $GPU"; else SMI_DEV=""; fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/benchmarks/.jax_cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0

guard () {   # $1 = chunk, $2 = start|end: other compute jobs on the device, its use, the load average
  local apps use
  apps=$(nvidia-smi $SMI_DEV --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';')
  use=$(nvidia-smi $SMI_DEV --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ';')
  echo "$(date +%FT%T),$1,$2,\"$use\",\"$apps\",$(cut -d' ' -f1-3 /proc/loadavg | tr ' ' ',')" >> "$LOGS/guard.csv"
}

run_cmd () {   # $1 = tag, rest = command: run once (skipped when its log ends with "end <tag>")
  local tag="$1"; shift
  if grep -q "end $tag\$" "$LOGS/$tag.log" 2>/dev/null; then echo "$(date +%T) skip $tag (done)"; return 0; fi
  guard "$tag" start
  if "$@" >> "$LOGS/$tag.log" 2>&1; then
    echo "$(date +%T) end $tag" >> "$LOGS/$tag.log"; guard "$tag" end; sync; echo "$(date +%T) ok   $tag"; return 0
  fi
  guard "$tag" end; echo "$(date +%T) FAIL $tag"; return 1
}

run_chunk () {   # $1 = chunk spec of run_experiments.py, $2 = extra arguments of env (optional)
  local spec="$1" tag="${1//[:.]/_}"
  case "${2:-}" in *JAX_PLATFORMS=cpu*) tag="${tag}_cpu";; esac
  if grep -q "end $spec\$" "$LOGS/$tag.log" 2>/dev/null; then echo "$(date +%T) skip $spec (done)"; return 0; fi
  for attempt in 1 2 3 4 5; do
    guard "$tag" start
    if env ${2:-} SUITESPOT_CHUNK="$tag" $PY -W ignore::RuntimeWarning benchmarks/run_experiments.py "$spec" >> "$LOGS/$tag.log" 2>&1; then
      guard "$tag" end; sync; echo "$(date +%T) ok   $spec"; return 0
    fi
    guard "$tag" end; echo "$(date +%T) FAIL $spec (attempt $attempt)"
  done
}

# Machine-state log, flushed to disk every 5 s so it survives a hard reset.
POWER_LOG=$LOGS/power_$(date +%Y%m%dT%H%M%S).csv
CORETEMP=$(grep -l coretemp /sys/class/hwmon/hwmon*/name 2>/dev/null | head -1 | xargs -r dirname)
( while :; do
    g=$(nvidia-smi $SMI_DEV --query-gpu=timestamp,index,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ';')
    c=$(( $(cat "$CORETEMP/temp1_input" 2>/dev/null || echo 0) / 1000 ))
    echo "$g cpu $c C, load $(cut -d' ' -f1 /proc/loadavg)" >> "$POWER_LOG"
    sync "$POWER_LOG"
    sleep 5
  done ) &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null' EXIT

stage_suitespot () {
  run_chunk env
  for n in 5 10 20 30 50 75 100 150; do run_chunk "hv:$n"; done
  for t in 0.2 1.0 3.0; do run_chunk "cs:$t:10:20:30:40"; done
  for c in hv cs; do for fam in coordinate multistart anneal; do run_chunk "pareto:$c:$fam"; done; done
  run_chunk batch
  for f in 1 2 4 8; do run_chunk "scaling:$f"; done
  run_chunk ablation
  for f in 1 2; do run_chunk "scaling:$f" "JAX_PLATFORMS=cpu"; done
  for f in 1 2 4 8; do run_chunk "scaling:$f:m=greedy-default"; done   # greedy with the package defaults
  for f in 1 2; do run_chunk "scaling:$f:m=greedy-default" "JAX_PLATFORMS=cpu"; done
  run_chunk feasibility
  for n in 5 10 20 30 50 75 100 150; do run_chunk "hv-strict:$n"; done
  stage_methods hv
}

stage_matlab () {
  local cs=benchmarks/external/CS_Selection
  run_cmd matlab_cs_selection matlab -nodisplay -batch \
    "addpath('benchmarks/matlab'); run_cs_selection('$cs', 'benchmarks/results/matlab', [0.2 1 3], [10 20 30 40], 1:10)"
  run_cmd matlab_cs_selection_nowaitbar matlab -nodisplay -batch \
    "addpath('benchmarks/matlab'); run_cs_selection('$cs', 'benchmarks/results/matlab_nowaitbar', [0.2 1 3], [10 20 30 40], 1:10, true)"
}

stage_cs () {
  run_cmd compare_cs_matlab $PY -W ignore::RuntimeWarning benchmarks/compare_cs_matlab.py
  run_chunk "pareto:cs-matlab"
  for t in 0.2 1 3; do run_chunk "corr:cs:w=0,0.1,0.3,1,3:t=$t"; done
  for n in 5 10 20 30 50; do run_chunk "corr:hv:w=0,0.3,1,3,10:n=$n"; done
  stage_methods cs
}

stage_methods () {   # $1 = hv | cs (cs is the CS_Selection problem, so it needs the matlab stage)
  run_chunk "methods:$1"
  run_chunk "methods:$1" "JAX_PLATFORMS=cpu"
  if [ "$1" = hv ]; then   # the other suite sizes on the CPU (on the GPU they are in the hv chunks)
    for n in 5 10 20 50 75 100 150; do run_chunk "methods:hv:n=$n" "JAX_PLATFORMS=cpu"; done
    for n in 5 10 20 50 75 100 150; do for m in greedy greedy-default coordinate anneal-64; do
      run_chunk "coldstart:$m:hv:n=$n" "-u JAX_COMPILATION_CACHE_DIR"
    done; done
  fi
  for m in greedy greedy-default coordinate anneal-64; do run_chunk "coldstart:$m:$1" "-u JAX_COMPILATION_CACHE_DIR"; done
}

stage_opencl () {   # seedValue 1..10 for 5 to 30 records, 1..5 for 50, 1 for 150; finished runs are skipped
  local n s
  for n in 5 10 20 30; do for s in 1 2 3 4 5 6 7 8 9 10; do
    guard "opencl_${n}_${s}" start; $PY benchmarks/run_opencl_seeds.py "$n:$s" >> "$LOGS/opencl.log" 2>&1; guard "opencl_${n}_${s}" end
  done; echo "$(date +%T) opencl n=$n done"; done
  for s in 1 2 3 4 5; do
    guard "opencl_50_${s}" start; $PY benchmarks/run_opencl_seeds.py "50:$s" >> "$LOGS/opencl.log" 2>&1; guard "opencl_50_${s}" end
  done; echo "$(date +%T) opencl n=50 done"
  guard opencl_150_1 start; $PY benchmarks/run_opencl_seeds.py 150:1 >> "$LOGS/opencl.log" 2>&1; guard opencl_150_1 end
  echo "$(date +%T) opencl n=150 done"
}

stage_post () {
  run_cmd score_opencl $PY -W ignore::RuntimeWarning benchmarks/score_opencl.py
  run_cmd check_strict_parity $PY -W ignore::RuntimeWarning benchmarks/check_strict_parity.py
  run_cmd correlation_yardstick $PY -W ignore::RuntimeWarning benchmarks/correlation_yardstick.py
}

stage_large () {   # grid of conditional spectra in one call; memory and time on the whole database
  # No compile cache in these chunks: the first-call times include compilation, and the peak memory is that
  # of a process that compiled its kernels (with a cache hit the reported peak was lower).
  local nc="-u JAX_COMPILATION_CACHE_DIR"
  run_chunk stripes "$nc"
  for f in 1 4 8; do for w in 0 1; do run_chunk "memory:$f:coordinate:$w" "$nc"; done; done
  for f in 1 4; do for w in 0 1; do run_chunk "memory:$f:anneal:$w" "$nc"; done; done
  run_chunk "memory:1:anneal:1:chunk=0" "$nc"   # block scoring off, for comparison
}

stage_repeat () {   # the same searches in two processes on each device: do they return the same suites?  (not in the default)
  local t
  for t in a b; do run_cmd "repeat_gpu_$t" $PY -W ignore::RuntimeWarning benchmarks/repeat_runs.py "gpu_$t"; done
  for t in a b; do run_cmd "repeat_cpu_$t" env JAX_PLATFORMS=cpu $PY -W ignore::RuntimeWarning benchmarks/repeat_runs.py "cpu_$t"; done
}

stage_largecpu () {   # the same on the CPU, where it finishes in minutes: the grid, and the whole database once
  local nc="-u JAX_COMPILATION_CACHE_DIR JAX_PLATFORMS=cpu"
  run_chunk stripes "$nc"
  for w in 0 1; do run_chunk "memory:1:coordinate:$w" "$nc"; done
  run_chunk "memory:1:anneal:0" "$nc"
}

[ $# -eq 0 ] && set -- suitespot matlab cs opencl post large
for stage in "$@"; do
  case "$stage" in
    suitespot|matlab|cs|opencl|post|large|largecpu|repeat) echo "$(date +%T) stage $stage"; "stage_$stage";;
    *) echo "$(date +%T) chunk $stage"; run_chunk "$stage";;   # a single chunk spec, e.g. hv:30
  esac
done
echo "$(date +%T) all done: $*"
