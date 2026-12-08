# NVIDIA FLARE Tests

These rules apply to both human and AI contributors adding, changing, or moving
tests. Classify each case by the behavior and boundaries it verifies. An existing
file's location is not evidence that new cases belong there.

## Choosing the test layer

| Location | What belongs here | Examples |
| --- | --- | --- |
| `tests/unit_test/` | Component behavior and policy in one interpreter, with external boundaries controlled by the test. | Deadline decisions with a fake clock/process; config validation; aggregation math; serialization; cancellation after a fake request handler has entered. |
| `tests/integration_test/fast/` | Bounded interactions across real runtime boundaries that need no extra setup; each scenario takes seconds to about a minute. | Interpreter/CLI startup and exit; process trees and reaping; IPC; live Cells, sockets, or mTLS; distributed ranks; a minimal workflow across components. |
| `tests/integration_test/slow/` | Long integration scenarios, or ones that need extra setup such as GPUs, the federated XGBoost wheel, or dataset downloads. | Extended federated training; large models/data; expensive provisioning; GPU scenarios; scenarios requiring downloads or specialized environments. |

Short runtime does not make a process or transport lifecycle test a unit test.
Executing a real Bash script or Python CLI is an integration test even when
Docker, kubectl, HTTP clients, and other commands inside it are fake executables.
Interpreter startup, shell pipelines, inherited coverage hooks, filesystem tools,
and process scheduling remain real boundaries. Keep validation and command
construction in unit tests with the component's process boundary mocked. Choose
fast or slow integration according to the workflow's actual cost and resources.
Conversely, temporary files, small CPU tensor operations, serialization, and
synchronized local threads can be valid unit-test tools. Importing a real library
does not by itself make a test integration-level; executing its distributed or
external runtime does. Choose fast versus slow integration by actual cost and
resources, not just whether a test uses the simulator or POC mode.

Split mixed suites: keep decisions/configuration in unit tests and verify real
startup, transport, and cleanup in integration tests. A fake boundary proves how
the component uses that boundary; it cannot prove the real runtime works.

Config-driven system scenarios use `tests/integration_test/system_test.py`, configs
under `data/test_configs/`, and selection through `test_configs.yml`. That YAML is
not a registry for direct pytest suites. See the
[integration guide](integration_test/README.md) for setup and commands.

The existing lightweight CI-checker suites in `tests/ci/` must keep working in
their declared minimal environment. Shared test fixtures must not eagerly import
NVFlare or optional ML dependencies into such checks.

Keep reusable factories, fakes and process targets in non-collected support modules
(for example, `tests/*_test_utils.py`), not in another collected test module.
Declare shared fixtures in the nearest common `conftest.py` and let pytest discover
them; do not import a parent `conftest.py`. Tests must run independently without
another suite first importing a mock target or registering fixtures. Import the
mock target explicitly and patch that object when lazy module loading matters.

## Unit test structure and commands

Mirror the production package under `tests/unit_test/`. For example,
`tests/unit_test/app_common/job_schedulers/job_scheduler_test.py` tests
`nvflare/app_common/job_schedulers/job_scheduler.py`. Use pytest conventions and
the `[module_name]_test.py` filename pattern for new unit modules.

Run from the repository root:

```bash
./runtest.sh -u
python3 -m pytest -q tests/unit_test/app_common/job_schedulers/job_scheduler_test.py
```

## Meaningful assertions

State the behavior being verified and what wrong implementation the test must
reject. Assert observable results, state transitions, error handling, protocol
payloads, or required ordering. Mock-call assertions are appropriate when the
boundary invocation is itself the contract. Merely returning a value configured
on a mock, instantiating a component, or completing without an exception does not
prove an unrelated behavior. A smoke test should name the limited contract it
actually checks.

Cover distinct lifecycle outcomes explicitly: successful completion, local
cancellation/shutdown, and remote or application failure can require different
behavior. A test for one outcome does not establish correctness for the others.

## Concurrency and deadline contracts

A test must establish the state it claims to exercise. Use events at the fake
request handler or I/O boundary before triggering abort, close, or failure. A
`Timer` or `sleep` before an action cannot establish that another thread reached
that boundary. For lock exclusion, `tests.timing_utils.ObservedLock` reports an
actual failed acquisition; an event before a method call still leaves a scheduling
gap. Require both that contention checkpoint and completion after release.

Keep intentionally blocked callbacks gated until the test releases them in
`finally`. A callback's own timeout can free a worker and falsely pass a test
intended to detect blocking. Capture callback exceptions separately and assert
them in the test thread, especially when production code catches callback errors.

Keep policy time separate from scheduling time. Use `ManualClock` or
`isolate_time(monkeypatch, subject_module)` before patching clock functions.
Patching `subject_module.time.sleep` without isolation changes the shared stdlib
module used by logging, networking, and unrelated workers. Match the clock fake
to the functions the subject uses: `ManualClock` controls `time` and `monotonic`,
while other functions such as `perf_counter` and `time_ns` remain real.

Use real bounded waits for readiness and cleanup. Ensure the guarded regression
also fails within a bound: a frozen-clock poll loop needs a finite poll budget or
an independent real-time watchdog. A policy clock that stops advancing must not
hang CI. Where prompt cancellation is a requirement, retain a response bound
measured from the actual abort/cancel trigger, excluding readiness/setup time.

Own every background worker through failure paths, including partial startup.
Register cleanup before launching work. Use `ThreadGroup` to release all gates
and join all threads in `finally`, including when a readiness assertion fails.
Propagate worker exceptions to the test thread. Multiprocessing fixtures must
join, terminate, then kill remaining owned children and fail if survivors remain
(`stop_processes`). Do not stop cleanup after the first failed child. Register
shared pytest fixtures under one name so alias exports do not wrap/clean up twice.

In integration tests, observe output/readiness when the assertion requires it,
then trigger the policy event. Keep a separate unit case proving that startup
time counts against deadlines. Never increase a timer to hide a missing
precondition or delete a required latency assertion to make a test pass.

A CLI completion watchdog is different from a product timeout contract. It must
allow for startup and CI contention; do not assert that an entire shell workflow
finishes in 5–15 seconds unless throughput is the behavior under test. Retain its
functional assertions, run resource-sensitive workflows serially, kill and reap
owned process groups on failure, and report captured output and recent command
progress on timeout. Unit tests of product timeout decisions should use a
controlled clock and fake process instead of waiting for a real CLI watchdog.

## CI execution and coverage

Before moving or adding a suite, check the actual workflow/runner command that
collects it. `tests/unit_test/`, `tests/integration_test/fast/` and
`tests/integration_test/slow/` are each collected as a whole directory, so placing
a suite there schedules it; a test anywhere else runs only when a command names
it. When a suite needs a dependency that `.[dev]` does not install, add the
install to the runner that collects it, so the suite runs in CI instead of
skipping.

The GitHub pre-merge workflow runs `tests/unit_test/` on every OS/Python
combination and no integration suites, and its coverage upload reflects unit
tests only. Two separate jobs, `hf-client-api-tests` and
`distillation-backend-tests`, run unit tests against real Hugging Face and
distillation backends that the unit-test jobs do not install. Integration CI
runs the whole `tests/integration_test/fast/` directory with
`ci/run_integration.sh fast`: one serial pytest invocation, outside xdist. The
runner installs Playwright Chromium for the Dashboard browser suite first.
Flower pins older web-server packages than the development environment, so the
runner installs Flower after the main run and then runs
`fast/flower_runtime_test.py`. A suite that needs an optional dependency must
skip with a visible reason when the dependency is absent; the runner passes
pytest `-rs` so skip reasons appear in CI logs.

Rules for adding tests to CI:

- Do not add an integration suite to `.github/workflows/premerge.yml`, as a step,
  a job, or a script the workflow calls. Pre-merge runs unit tests only.
- Do not add or extend a list of test files for CI to run. The directory is the
  selection: put the suite in `tests/unit_test/`, `tests/integration_test/fast/`
  or `tests/integration_test/slow/` and it is collected.
- `fast/` means cheap to run, not "runs before merge". Do not place a suite there
  to make it gate pull requests.
- When a behavior must gate every pull request, cover its decisions in a unit
  test with the runtime boundary faked, and keep the real-boundary check in
  integration.
- A new pre-merge job, or a new dependency install in the workflow, needs a
  maintainer's agreement first; propose it instead of adding it.

The fast directory also includes harness cleanup regressions and concurrency
cases whose product-deadlock watchdog must live in a separate process. Temporary
Git repositories explicitly disable commit signing; they must work even when the
invoking user's Git configuration requires a signing key.

Review these behavioral contracts through helpers and fixtures. A source-pattern
scan or a focused passing run does not establish that an entire suite is stable.

## Test review checklist

- Audit the actual target branch, including release-only additions; a scan of
  `main` does not establish that a release branch has the same tests.
- Does the case launch an interpreter, shell, CLI, policy engine, or process tree,
  including through a helper? If so, verify integration placement.
- What observable behavior is verified, and which concrete regression fails it?
- Does the chosen layer match the real boundaries and resources exercised?
- Are the asserted preconditions observed before the action that depends on them?
- Would the wrong implementation fail promptly, rather than hang or pass after a gate times out?
- Are clocks, fixtures, and worker errors isolated, and all workers cleaned up after assertion/startup failure?
- Does the actual CI command collect the case with the intended matrix, dependencies, coverage, and visible skips?
- Does the change add an integration suite, a test-file list, or a test job to the pre-merge workflow? If so, reject it.
