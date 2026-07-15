#!/usr/bin/env bash
set -euo pipefail

# Produces a reproducible, multi-domain CPU/GPU scheduler demonstration.
# `smoke` is suitable for a live presentation; `publication` uses the complete
# statistical protocol and should run on the declared evaluation machine.
profile="${1:-smoke}"

case "$profile" in
  smoke)
    sizes="1024,4096"
    square_sizes="1024,4096"
    shapes="16x32x8,32x16x64"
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
started="$(date +%s)"
showcase_dir="results/showcases/gallery-${started}"
mkdir -p "$showcase_dir"
marker="$showcase_dir/.started"
touch "$marker"

zig build
hto="zig-out/bin/hto"

run_study() {
  "$hto" study "$1" \
    --sizes="$2" \
    --warmups="$warmups" \
    --repetitions="$repetitions" \
    --bootstrap="$bootstrap" \
    --seed="$seed"
}

run_study examples/gallery/signal_energy.hto "$sizes"
run_study examples/gallery/portfolio_value.hto "$sizes"
run_study examples/gallery/particle_update.hto "$sizes"
run_study examples/gallery/field_relaxation.hto "$square_sizes"

"$hto" study-shapes examples/gallery/dense_layer.hto \
  --shapes="$shapes" \
  --warmups="$warmups" \
  --repetitions="$repetitions" \
  --bootstrap="$bootstrap" \
  --seed="$seed"

{
  echo "schema_version=1"
  echo "profile=$profile"
  echo "seed=$seed"
  echo "sizes=$sizes"
  echo "square_sizes=$square_sizes"
  echo "shapes=$shapes"
  echo "warmups=$warmups"
  echo "repetitions=$repetitions"
  echo "bootstrap=$bootstrap"
  echo "git_revision=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "zig_version=$(zig version)"
  echo "llvm_version=$(/opt/homebrew/opt/llvm/bin/llvm-config --version 2>/dev/null || llvm-config-21 --version 2>/dev/null || echo unknown)"
} > "$showcase_dir/showcase.env"

find results -type f \( -name 'study.json' -o -name 'summary.csv' -o -name 'timing.svg' \) -newer "$marker" -print \
  | sort \
  | while IFS= read -r artifact; do shasum -a 256 "$artifact"; done \
  > "$showcase_dir/artifacts.sha256"
rm "$marker"

echo "HTO general-purpose gallery showcase completed: $profile"
echo "Manifest: $showcase_dir/showcase.env"
echo "Hashes:   $showcase_dir/artifacts.sha256"
