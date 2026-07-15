#!/usr/bin/env bash
set -euo pipefail

# Runs the same workload families for quick demonstrations and final research.
# Usage: scripts/run-benchmark-suite.sh [smoke|publication]
profile="${1:-smoke}"

case "$profile" in
  smoke)
    sizes="64,256"
    square_sizes="64,256"
    shapes="4x8x4,8x4x16"
    warmups=1
    repetitions=2
    bootstrap=100
    ;;
  publication)
    sizes="1024,4096,16384,65536,262144,1048576"
    square_sizes="1024,4096,16384,65536,262144,1048576"
    shapes="32x64x16,64x32x128,128x128x32,256x64x256,384x192x96,512x128x512"
    warmups=10
    repetitions=30
    bootstrap=5000
    ;;
  *)
    echo "usage: $0 [smoke|publication]" >&2
    exit 2
    ;;
esac

seed=5211582036751275332
suite_timestamp="$(date +%s)"
suite_dir="results/suites/suite-${suite_timestamp}"
mkdir -p "$suite_dir"
marker="$suite_dir/.started"
touch "$marker"
zig build
hto="zig-out/bin/hto"

run_size_study() {
  local source="$1"
  shift
  "$hto" study "$source" \
    --sizes="$sizes" \
    --warmups="$warmups" \
    --repetitions="$repetitions" \
    --bootstrap="$bootstrap" \
    --seed="$seed" "$@"
}

run_size_study examples/vector_addition.hto
run_size_study examples/saxpy_pipeline.hto
run_size_study examples/reduction_sum.hto
run_size_study examples/fused_elementwise.hto --fusion=on
run_size_study examples/image_enhancement.hto
run_size_study examples/image_energy.hto

"$hto" study examples/matrix_multiplication.hto \
  --sizes="$square_sizes" \
  --warmups="$warmups" \
  --repetitions="$repetitions" \
  --bootstrap="$bootstrap" \
  --seed="$seed"

"$hto" study-shapes examples/rectangular_matrix_multiplication.hto \
  --shapes="$shapes" \
  --warmups="$warmups" \
  --repetitions="$repetitions" \
  --bootstrap="$bootstrap" \
  --seed="$seed"

cat > "$suite_dir/suite.env" <<EOF
profile=$profile
seed=$seed
sizes=$sizes
square_sizes=$square_sizes
shapes=$shapes
warmups=$warmups
repetitions=$repetitions
bootstrap=$bootstrap
git_revision=$(git rev-parse HEAD 2>/dev/null || echo unknown)
zig_version=$(zig version)
llvm_version=$(/opt/homebrew/opt/llvm/bin/llvm-config --version 2>/dev/null || llvm-config-21 --version 2>/dev/null || echo unknown)
EOF

find results -type f -name 'study.json' -newer "$marker" -print \
  | sort \
  | while IFS= read -r manifest; do shasum -a 256 "$manifest"; done \
  > "$suite_dir/study-manifests.sha256"
rm "$marker"

echo "HTO benchmark suite completed with profile: $profile"
echo "Suite manifest: $suite_dir/suite.env"
echo "Artifact hashes: $suite_dir/study-manifests.sha256"
