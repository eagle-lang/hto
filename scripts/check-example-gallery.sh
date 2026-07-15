#!/usr/bin/env bash
set -euo pipefail

# Fast, deterministic validation for every public general-purpose example.
# Build once so all checks exercise the same installed compiler executable.
zig build

hto="zig-out/bin/hto"
examples=(
  examples/gallery/signal_energy.hto
  examples/gallery/portfolio_value.hto
  examples/gallery/particle_update.hto
  examples/gallery/dense_layer.hto
  examples/gallery/field_relaxation.hto
  examples/gallery/fork_join.hto
)

for example in "${examples[@]}"; do
  "$hto" check "$example"
done

# Execute one small workload from each domain through the reference backend.
"$hto" run examples/gallery/signal_energy.hto samples=1,2,3,4
"$hto" run examples/gallery/portfolio_value.hto quantities=2,3,4 prices=10,20,5
"$hto" run examples/gallery/particle_update.hto \
  velocities=2,-1,0.5 time_steps=0.25,0.25,0.25 positions=10,4,-2
"$hto" run examples/gallery/dense_layer.hto \
  --dim=m=2 --dim=k=3 --dim=n=2 \
  activations=1,2,3,4,5,6 weights=1,0,0,1,1,1 bias=0.5,0.5,0.5,0.5
"$hto" run examples/gallery/field_relaxation.hto \
  --dim=n=3 field=0,0,0,0,1,0,0,0,0
"$hto" run examples/gallery/fork_join.hto input=1,2,3,4

echo "General-purpose example gallery passed."
