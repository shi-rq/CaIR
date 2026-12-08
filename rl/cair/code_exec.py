"""Run a model-written Python solution against Codeforces tests, isolated per call.

Same verdict as verl's prime_code.check_correctness(timeout=5), the RL reward of the paper: each test is limited to
`timeout` seconds (inside prime_code's run_test), all tests together to `timeout` + 1 seconds, and the solution is
correct only if every test passes.

check_correctness itself is not used: it starts a multiprocessing.Manager server and a forked child per call. In
daemonic pool workers the child cannot start (every solution silently scores 0), in other workers the Managers can
be left behind, and forking a process that holds CUDA / vLLM threads is unsafe. Here every call is a fresh python
process instead:
- in its own session; the whole process group is killed when the call returns, so nothing the solution started
  survives it;
- in a fresh temporary working directory (also HOME and TMPDIR), deleted afterwards, so files the solution writes
  do not land in the caller's directory;
- with an address-space limit.
It is not a security sandbox (prime_code's reliability_guard only disables some os functions); run untrusted code in
a container.

    run_tests(solution: str, tests: dict | str, timeout=5) -> bool
"""

import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile

# Seconds a call may take on top of the time limit of the tests (interpreter start, numpy import); after that the
# process group is killed and the solution counts as wrong.
STARTUP_GRACE = 30


def _testing_util_path() -> str:
    """prime_code's test runner of the installed verl, located without importing verl."""
    verl_dir = os.path.dirname(importlib.util.find_spec("verl").origin)
    return os.path.join(verl_dir, "utils", "reward_score", "prime_code", "testing_util.py")


TESTING_UTIL = _testing_util_path()


def extract_code(response: str) -> str:
    """The last ```python block (the whole response if there is none), as prime_code does."""
    return response.split("```python")[-1].split("```")[0]


def run_tests(solution: str, tests, timeout: int = 5, memory_gb: float = 8, total_timeout: float | None = None) -> bool:
    """True if `solution` (plain code) passes all `tests` ({"inputs": [...], "outputs": [...]} or its JSON).

    timeout: seconds per test; total_timeout: seconds for all tests (default timeout + 1, as the RL reward).
    """
    try:
        in_outs = tests if isinstance(tests, dict) else json.loads(tests)
    except (TypeError, ValueError):
        return False
    if not isinstance(in_outs, dict) or "inputs" not in in_outs:
        return False
    if total_timeout is None:
        total_timeout = timeout + 1
    job = json.dumps(dict(solution=solution, in_outs=in_outs, timeout=timeout, total_timeout=total_timeout,
                          memory_gb=memory_gb, testing_util=TESTING_UTIL))
    with tempfile.TemporaryDirectory(prefix="cair_code_", ignore_cleanup_errors=True) as tmp:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CUDA", "NCCL", "VLLM", "RAY"))}
        env.update(HOME=tmp, TMPDIR=tmp, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__)], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=tmp, env=env,
                                start_new_session=True, text=True)
        try:
            out, _ = proc.communicate(job, timeout=total_timeout + STARTUP_GRACE)
        except subprocess.TimeoutExpired:
            out = ""
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)   # the runner and anything the solution started
            except ProcessLookupError:
                pass
            proc.wait()
    try:
        res = json.loads(out)["res"]
    except (ValueError, KeyError, TypeError):
        return False
    return bool(res) and all(r is True for r in res)


def _child():
    """Runs in the throwaway process: read the job from stdin, print {"res": [...]} (or null) to stdout."""
    import resource
    import threading
    import time

    job = json.loads(sys.stdin.read())
    out = os.fdopen(os.dup(1), "w")            # the solution may replace sys.stdout
    exit_now = os._exit                        # reliability_guard removes parts of os
    lock = threading.Lock()

    def finish(payload):
        if lock.acquire(blocking=False):       # first of: tests done / global time limit
            out.write(json.dumps(payload, default=str))
            out.flush()
            exit_now(0)

    limit = int(job["memory_gb"] * 2**30)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    spec = importlib.util.spec_from_file_location("testing_util", job["testing_util"])
    tu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tu)
    sys.stdout = sys.stderr = open(os.devnull, "w")

    # time limit for all tests (check_correctness: timeout + 1 seconds)
    def watchdog():
        time.sleep(job["total_timeout"])
        finish({"res": None, "error": "global timeout"})

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        res, _ = tu.run_test(in_outs=job["in_outs"], test=job["solution"], debug=False, timeout=job["timeout"])
        res = [r if isinstance(r, bool) else (r.item() if hasattr(r, "item") else r) for r in res]
        finish({"res": res})
    except BaseException as e:  # noqa: BLE001 - any failure of the solution counts as wrong
        finish({"res": None, "error": repr(e)[:200]})


if __name__ == "__main__":
    _child()
