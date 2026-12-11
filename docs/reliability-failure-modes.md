# Reliability failure-mode matrix

Fault-injection coverage for the local inference platform deployment lifecycle.
Automated tests live in `tests/test_fault_injection.py` and use stub processes /
mocked HTTP only (no real model weights or vLLM/llama.cpp binaries).

| # | Failure mode | Expected behavior | Test coverage | Demonstrated guarantee |
|---|--------------|-------------------|---------------|------------------------|
| 1 | Server crash during model initialization | Deploy returns `failed`; process gone; PID file cleared; no orphan on bind port | `test_server_crash_during_model_initialization_cleans_up` | Init crashes surface as failed deploy with cleanup |
| 2 | Intermittent readiness failures | Deploy keeps polling until healthy or timeout; success path reaches `ready` then clean stop | `test_intermittent_readiness_eventually_succeeds` | Transient `/health` 503s do not stick deploy in a failed state if readiness recovers in time |
| 3 | Inference HTTP 500 after readiness | Deploy can be `ready`; smoke/inference reports `failed`; process still owned until stop | `test_inference_http_500_after_readiness_reports_failed_smoke` | Readiness ≠ inference success; stop still cleans up |
| 4 | Runtime process termination after deploy | External kill ends process; subsequent stop reports `not_running` and clears PID identity | `test_runtime_killed_after_deploy_stop_recovers_metadata` | Stop is idempotent after unexpected death |
| 5 | Log directory permission failures | Start fails before/at log open; no managed PID; no orphan process | `test_log_directory_permission_failure_leaves_no_orphan` | Permission errors fail closed without launching a server |
| 6 | Corrupted observability history | Metrics collector ignores corrupt history; deploy/stop and CLI stop still succeed | `test_corrupted_observability_history_allows_stop_and_redeploy` (+ related security tests) | Observability faults do not block lifecycle |
| 7 | Concurrent deploy and shutdown | Flock serializes critical sections; final stop leaves no managed process; lock releasable | `test_concurrent_deploy_and_shutdown_leave_no_orphan` | Deploy/stop races do not leak the exclusive lock or a managed orphan |
| 8 | Child-process survival after parent termination | Unexpected parent `SIGKILL` can briefly orphan children; stop/stale-identity path reaps former session via `killpg` when leader PID is gone | `test_child_survives_parent_kill_then_stop_reaps_session` | Dead-leader sessions are best-effort reaped on stop/start stale clear (**POSIX**) |
| 9 | Stale deployment metadata after unexpected exit | Dead process + leftover PID file; next deploy clears stale identity and starts a new owned process | `test_stale_metadata_after_unexpected_exit_allows_redeploy` | Stale `{pid,create_time}` does not block redeploy |

## Related existing coverage (not duplicated)

| Area | Tests |
|------|-------|
| Concurrent double-start serialization | `test_concurrent_deploy_attempts_do_not_orphan_processes` |
| PID reuse / wrong create_time | `test_pid_reuse_does_not_terminate_unrelated_process` |
| Process-group stop of live parent+child | `test_process_group_termination_cleans_up_children` |
| Corrupt PID file contents | `test_stale_and_corrupt_pid_files_do_not_signal_unrelated_processes` |

## Guarantees **not** claimed

- Windows process-group / flock semantics (tests skip where unsupported).
- Cleanup of arbitrary unrelated orphans that never shared the managed PGID.
- That readiness success implies smoke/benchmark success (explicitly separated).
- Live Metal/vLLM/llama.cpp behavior under fault (stubs only in CI).
- Hard real-time SLOs; waits are bounded in tests but not real-time certified.

## How to run

```bash
LOCAL_INFERENCE_PROFILE=test uv run pytest tests/test_fault_injection.py -v
LOCAL_INFERENCE_PROFILE=test uv run pytest
```
