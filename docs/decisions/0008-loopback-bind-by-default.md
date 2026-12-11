# ADR 0008: Loopback bind by default

## Status

Accepted

## Context

The managed inference server exposes an unauthenticated OpenAI-compatible HTTP
API. Binding to `0.0.0.0` (or other non-loopback addresses) would make that API
reachable on adjacent networks without credentials.

## Decision

- Default `LOCAL_INFERENCE_HOST` is `127.0.0.1`.
- Non-loopback binds require `LOCAL_INFERENCE_ALLOW_NONLOCAL_BIND=1` (or
  `ALLOW_NONLOCAL_BIND=1`) and emit a stderr warning.
- Host/model/URL/path values are validated before process start.

## Consequences

Operators who need LAN access must opt in explicitly. Workflows that already
used loopback are unchanged. Tests that bind non-loopback must set the opt-in
flag.
