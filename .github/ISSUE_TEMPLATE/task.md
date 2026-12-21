---
name: Engineering task
about: Implement a module, protocol component, or benchmark for M0–M4
title: "[M0] "
labels: help wanted
---

## Scope & milestone

- **Milestone:** `M0` / `M1` / `M2` / `M3` / `M4`
- **Subsystem:** transport / protocol / shards / inference / training / sandbox
- **Spec references:** link relevant sections of `INVARIANTS.md`, `ARCHITECTURE.md`, `docs/PROTOCOL.md`, or `docs/TRAINING.md`.

## Interface contract

Inputs, outputs, wire/IPC types, and error/rejection behavior.

## Acceptance criteria

- [ ] Concrete runnable test passing on real artifacts (no toy stand-ins)
- [ ] Negative / failure test covering the relevant `S1`–`S10` invariant
- [ ] Clean build and `python check.py` green
