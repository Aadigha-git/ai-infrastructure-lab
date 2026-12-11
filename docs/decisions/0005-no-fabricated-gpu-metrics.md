# ADR 0005: Do not fabricate GPU or Metal metrics

## Status

Accepted

## Context

Operators want GPU visibility, but inventing utilization or memory figures would
mislead capacity decisions.

## Decision

Scrape runtime `/metrics` when available. Populate `gpu_metrics` only from
recognized series whose names suggest GPU/Metal/device memory. Otherwise report
`available: false` / empty maps with an error string. Host CPU/RAM come from
`psutil` and are labeled as application/system metrics.

## Consequences

- Missing GPU metrics means “not observed,” not “zero usage.”
- Runtime metric format differences surface as unavailable rather than guessed.
