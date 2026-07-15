#!/usr/bin/env bash
set -euo pipefail

# Reproducible first standardized evaluation family for HTO. The workloads are
# BabelStream-compatible adaptations; this script does not claim certification
# by the upstream BabelStream project.
profile="${1:-smoke}"

calibrated=false
calibration_sizes=""
calibration_warmups=0
calibration_repetitions=0

case "$profile" in
  smoke)
    sizes="1024,16384"
    warmups=1
    repetitions=2
    bootstrap=100
    ;;
  calibrated-smoke)
    sizes="1024,16384"
    warmups=1
    repetitions=2
    bootstrap=100
    calibrated=true
    calibration_sizes="512,4096,32768"
    calibration_warmups=1
    calibration_repetitions=2
    ;;
  publication)
    sizes="1024,4096,16384,65536,262144,1048576,4194304"
    warmups=10
    repetitions=30
    bootstrap=5000
    ;;
  calibrated-publication)
    sizes="1024,4096,16384,65536,262144,1048576,4194304"
    warmups=10
    repetitions=30
    bootstrap=5000
    calibrated=true
    calibration_sizes="512,2048,8192,32768,131072,524288,2097152,8388608"
    calibration_warmups=5
    calibration_repetitions=15
    ;;
  *)
    echo "usage: $0 [smoke|calibrated-smoke|publication|calibrated-publication]" >&2
    exit 2
    ;;
esac

seed=5211582036751275332
timestamp="$(date +%s)"
suite_dir="results/standard/babelstream-${profile}-${timestamp}"
mkdir -p "$suite_dir"
marker="$suite_dir/.started"
touch "$marker"

zig build
hto="zig-out/bin/hto"

for kernel in copy mul add triad dot; do
  calibration_argument=()
  if [[ "$calibrated" == true ]]; then
    calibration_marker="$suite_dir/.calibration-${kernel}"
    touch "$calibration_marker"
    "$hto" calibrate "examples/benchmarks/babelstream/${kernel}.hto" \
      --sizes="$calibration_sizes" \
      --warmups="$calibration_warmups" \
      --repetitions="$calibration_repetitions" \
      --seed="$seed"
    calibration_path="$(find "results/calibration/${kernel}" -type f -name 'calibration-*.json' -newer "$calibration_marker" -print | sort | tail -n 1)"
    rm "$calibration_marker"
    if [[ -z "$calibration_path" ]]; then
      echo "failed to locate calibration artifact for $kernel" >&2
      exit 1
    fi
    calibration_argument=("--calibration=$calibration_path")
  fi
  "$hto" study "examples/benchmarks/babelstream/${kernel}.hto" \
    --sizes="$sizes" \
    --warmups="$warmups" \
    --repetitions="$repetitions" \
    --bootstrap="$bootstrap" \
    --seed="$seed" \
    "${calibration_argument[@]}"
done

cat > "$suite_dir/suite.env" <<EOF
suite=babelstream-compatible
profile=$profile
seed=$seed
sizes=$sizes
warmups=$warmups
repetitions=$repetitions
bootstrap=$bootstrap
calibrated=$calibrated
calibration_sizes=$calibration_sizes
calibration_warmups=$calibration_warmups
calibration_repetitions=$calibration_repetitions
git_revision=$(git rev-parse HEAD 2>/dev/null || echo unknown)
zig_version=$(zig version)
llvm_version=$(/opt/homebrew/opt/llvm/bin/llvm-config --version 2>/dev/null || llvm-config-21 --version 2>/dev/null || echo unknown)
EOF

find results -type f -name 'study.json' -newer "$marker" -print \
  | sort \
  | while IFS= read -r manifest; do shasum -a 256 "$manifest"; done \
  > "$suite_dir/study-manifests.sha256"
find results -type f -name 'calibration-*.json' -newer "$marker" -print \
  | sort \
  | while IFS= read -r manifest; do shasum -a 256 "$manifest"; done \
  > "$suite_dir/calibration-manifests.sha256"

# Preserve a compact cross-kernel table in addition to each study's complete
# raw CSV/JSON artifacts. For Copy, Mul, Add, and Triad, bytes/ns is numerically
# equal to decimal GB/s. Dot stays task-decomposed, so assigning one byte count
# would conceal its intermediate and reduction traffic.
aggregate="$suite_dir/aggregate-summary.csv"
echo "kernel,input_size,configuration,mean_ns,ci_low_ns,ci_high_ns,regret_ratio,logical_gbps" > "$aggregate"
find results -type f -name 'summary.csv' -newer "$marker" -print \
  | sort \
  | while IFS= read -r summary; do
      kernel="$(printf '%s' "$summary" | cut -d/ -f3)"
      case "$kernel" in
        copy|mul) bytes_per_element=8 ;;
        add|triad) bytes_per_element=12 ;;
        dot) bytes_per_element=0 ;;
        *) continue ;;
      esac
      awk -F, -v kernel="$kernel" -v bytes="$bytes_per_element" '
        NR > 1 {
          bandwidth = bytes == 0 ? "NA" : ($1 * bytes) / $3
          printf "%s,%s,%s,%s,%s,%s,%s,%s\n", kernel, $1, $2, $3, $4, $5, $12, bandwidth
        }
      ' "$summary" >> "$aggregate"
    done
rm "$marker"

echo "HTO standardized benchmark suite completed: $profile"
echo "Suite manifest: $suite_dir/suite.env"
echo "Artifact hashes: $suite_dir/study-manifests.sha256"
echo "Aggregate table: $aggregate"
