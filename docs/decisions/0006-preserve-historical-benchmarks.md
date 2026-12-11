# ADR 0006: Preserve historical benchmarks; isolate platform runner

## Status

Accepted

## Context

The repo already contains research scripts (`benchmarks/`) and measured result
files (`results/*.json`) from prior experiments with engine-specific schemas.

## Decision

- Keep historical scripts/results untouched.
- Add a separate `benchmarking` package that writes new timestamped JSON under
  `results/benchmarks/` and never overwrites existing paths.
- CI schema validation accepts both platform schema v1 and historical shapes.

## Consequences

- Research continuity without forcing a migration.
- Platform regressions use schema v1 + threshold compare only.
- Docs must label historical numbers as archived measurements.
