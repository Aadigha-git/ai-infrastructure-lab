# ADR 0007: Deployment success requires readiness and smoke

## Status

Accepted

## Context

A process that binds a port is not enough to call a release “deployed.” Offline
packaging checks also must not imply inference works.

## Decision

`release validate-deployment` sets `success=true` only when deploy status is
`ready`, health is `healthy`, and smoke status is `passed`. Failures exit
non-zero and attempt cleanup. Offline release validation records deployment as
`not_run`.

## Consequences

- Clear separation between artifact validation and runtime validation.
- Operators get a single report shape for gated release deploy checks.
