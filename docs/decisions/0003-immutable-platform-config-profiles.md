# ADR 0003: Immutable PlatformConfig with profiles

## Status

Accepted

## Context

Adapters, deployment, observability, and benchmarks previously risked divergent
env parsing and defaults.

## Decision

Centralize configuration in a frozen `PlatformConfig` loaded by profile
(`development` | `test` | `benchmark`) with environment overrides and strict
validation. Narrow configs use `from_platform` helpers.

## Consequences

- One validation boundary before deploy/benchmark.
- `test` profile keeps CI fast with short timeouts (not suitable for live Metal).
- Profile defaults are code-defined; `.env.example` documents operator overrides.
