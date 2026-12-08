"""Generate with one vLLM engine per GPU group, dispatching work dynamically and streaming results back.

    for key, outputs in VLLMDispatch(units, shards, llm_kwargs, sampling_kwargs):   # outputs: list of dicts
        ...

`units` is an ordered list; each unit is a list of (key, prompt, n, seed) requests that go to the same engine (e.g.
the pairs of one task, which share a prefix). All units wait in one queue. Each engine process takes the next unit
whenever fewer than `waiting_buffer` sequences wait in its scheduler (vLLM's num_requests_waiting gauge), so while
work is left an engine always has requests to admit and its running batch stays at capacity (max_num_seqs, the
token budget or the KV cache). Finished requests are sent back at once, so the caller can process them while the
engines keep generating. Put long units first and small ones last so that the engines finish together.

An engine is taken as hung (a vLLM engine can get stuck in a GPU kernel) when its generation loop sends no heartbeat
for `hang_timeout` seconds after the engine was built, or when it is not built within `stall_timeout` seconds: all
engines are killed and the requests without a result are run again on fresh engines, up to
`max_restarts` times.

After the iteration, `.stats` holds the load balance: starved_frac (share of samples, while the queue still had work,
in which an engine had nothing waiting although it could run more: below max_num_seqs and KV cache under 90%; should
be ~0), finish_spread_s, tail_idle_gpu_s, mean_running (sequences), mean_kv_usage, restarts. They describe the
last run of the engines.
"""

import multiprocessing as mp
import os
import queue as queue_lib
import time
import traceback

import psutil

# Seconds between two samples of the engine state for the statistics
STATS_INTERVAL = 1.0
# Seconds between two heartbeats of an engine process (sent from its generation loop)
HEARTBEAT_INTERVAL = 30.0


class EngineStalled(RuntimeError):
    pass


def _kill_tree(pid: int):
    """Kill a process and all its descendants (the engine core is a child of the engine process) and wait for them."""
    try:
        root = psutil.Process(pid)
        procs = root.children(recursive=True) + [root]
    except psutil.NoSuchProcess:
        return
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=60)


def _engine_state(llm) -> dict:
    """Running / waiting sequences and KV-cache usage of the engine (vLLM's Prometheus gauges)."""
    state = {"running": 0.0, "waiting": 0.0, "kv_usage": 0.0}
    names = {"vllm:num_requests_running": "running", "vllm:num_requests_waiting": "waiting",
             "vllm:kv_cache_usage_perc": "kv_usage"}
    for m in llm.get_metrics():
        if m.name in names:
            state[names[m.name]] += m.value
    return state


def _engine_main(shard_idx: int, gpu_ids: list[int], llm_kwargs: dict, sampling_kwargs: dict, env: dict,
                 task_queue, result_queue, waiting_buffer: int):
    """One engine process: feed the engine from the shared queue, send finished requests back."""
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
        os.environ.update(env)
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import RequestOutputKind

        # Hybrid models with Gated DeltaNet layers (Qwen3.5): vLLM's default prefill kernel on Hopper (FlashInfer)
        # occasionally hangs an engine in its first prefill; the Triton/FLA kernel does not. The setting has no effect
        # on other models.
        llm_kwargs = {**llm_kwargs, "additional_config": {"gdn_prefill_backend": "triton",
                                                          **llm_kwargs.get("additional_config", {})}}
        llm = LLM(**llm_kwargs, disable_log_stats=False)   # stats on: the engine's waiting queue is read below
        engine = llm.llm_engine
        result_queue.put(("alive", shard_idx))
        max_num_seqs = engine.vllm_config.scheduler_config.max_num_seqs
        params_cache = {}
        pending = {}           # request id -> key
        exhausted = False
        n_requests = n_sequences = 0
        samples = []           # (running, waiting, kv_usage, queue exhausted)
        last_sample = last_beat = 0.0
        state = {"running": 0.0, "waiting": 0.0, "kv_usage": 0.0}
        while True:
            added = 0
            while not exhausted and state["waiting"] + added < waiting_buffer:
                try:
                    unit = task_queue.get(timeout=1.0)
                except queue_lib.Empty:
                    continue
                if unit is None:
                    exhausted = True
                    break
                for key, prompt, n, seed in unit:
                    if (n, seed) not in params_cache:
                        # FINAL_ONLY: one output per request with all n samples (as LLM.generate does)
                        params_cache[(n, seed)] = SamplingParams(**sampling_kwargs, n=n, seed=seed,
                                                                 output_kind=RequestOutputKind.FINAL_ONLY)
                    request_id = f"{shard_idx}-{n_requests}"   # outputs carry this id (add_request returns another)
                    engine.add_request(request_id, prompt, params_cache[(n, seed)])
                    pending[request_id] = key
                    added += n
                    n_requests += 1
                    n_sequences += n
            if exhausted and not pending:
                break
            finished = []
            for output in engine.step():
                if output.finished:
                    finished.append((pending.pop(output.request_id), [
                        dict(text=o.text, finish_reason=o.finish_reason, n_tokens=len(o.token_ids))
                        for o in output.outputs]))
            if finished:
                result_queue.put(("results", shard_idx, finished))
            state = _engine_state(llm)
            now = time.time()
            if now - last_sample >= STATS_INTERVAL:
                samples.append((state["running"], state["waiting"], state["kv_usage"], exhausted))
                last_sample = now
            if now - last_beat >= HEARTBEAT_INTERVAL:
                result_queue.put(("alive", shard_idx))
                last_beat = now

        busy = [s for s in samples if not s[3]]   # while the shared queue still had work
        mean = lambda i: sum(s[i] for s in busy) / len(busy) if busy else 0.0  # noqa: E731
        # starved: nothing waiting although the engine could run more (below max_num_seqs, KV cache not full)
        starved = [s for s in busy if s[1] == 0 and s[0] < max_num_seqs and s[2] < 0.9]
        stats = dict(sequences=n_sequences, finish_s=time.time(), busy_samples=len(busy),
                     starved_frac=len(starved) / len(busy) if busy else 0.0,
                     mean_running=mean(0), mean_kv_usage=mean(2))
        del engine, llm
        result_queue.put(("done", shard_idx, stats))
    except Exception:
        result_queue.put(("error", shard_idx, traceback.format_exc()))


class VLLMDispatch:
    """Iterate over (key, outputs) as requests finish; see the module docstring."""

    def __init__(self, units, shards: list[list[int]], llm_kwargs: dict, sampling_kwargs: dict,
                 waiting_buffer: int = 64, env: dict | None = None, port_base: int = 61000,
                 stall_timeout: float = 600.0, hang_timeout: float = 180.0, max_restarts: int = 2):
        """env: extra environment of the engine processes; "{shard}" in a value becomes the engine index."""
        self.units, self.shards = units, shards
        self.llm_kwargs, self.sampling_kwargs = llm_kwargs, sampling_kwargs
        self.waiting_buffer, self.env, self.port_base = waiting_buffer, env or {}, port_base
        self.stall_timeout, self.hang_timeout, self.max_restarts = stall_timeout, hang_timeout, max_restarts
        self.stats = {}

    def __iter__(self):
        if not self.shards:
            raise RuntimeError("No GPU shards available for generation")
        units = self.units
        for restart in range(self.max_restarts + 1):
            received = set()
            try:
                for key, outputs in self._run(units):
                    received.add(key)
                    yield key, outputs
                self.stats["restarts"] = restart
                return
            except EngineStalled as e:
                if restart == self.max_restarts:
                    raise
                units = [u for u in ([r for r in unit if r[0] not in received] for unit in units) if u]
                print(f"[VLLMDispatch] {e}; all engines killed, running the {sum(map(len, units))} requests without "
                      f"a result again (restart {restart + 1} of {self.max_restarts})", flush=True)

    def _run(self, units):
        ctx = mp.get_context("spawn")
        task_queue, result_queue = ctx.Queue(), ctx.Queue()
        for unit in units:
            task_queue.put(unit)
        for _ in self.shards:
            task_queue.put(None)
        processes = []
        for i, gpus in enumerate(self.shards):
            # unique ports per engine avoid EADDRINUSE between engines (61000+ avoids common ports)
            port = self.port_base + gpus[0] * 10 + i
            # vLLM's engine core is spawned, not forked: CUDA may already be initialized in this process
            env = {"VLLM_WORKER_MULTIPROC_METHOD": "spawn", **{k: v.format(shard=i) for k, v in self.env.items()},
                   "MASTER_PORT": str(port), "VLLM_PORT": str(port + 1)}
            p = ctx.Process(target=_engine_main, args=(i, gpus, self.llm_kwargs, self.sampling_kwargs, env,
                                                       task_queue, result_queue, self.waiting_buffer))
            p.start()
            processes.append(p)

        shard_stats = {}
        last_message = [time.time()] * len(self.shards)
        built = [False] * len(self.shards)
        ok = False
        try:
            while len(shard_stats) < len(self.shards):
                try:
                    msg = result_queue.get(timeout=10)
                except queue_lib.Empty:
                    msg = None
                    dead = [i for i, p in enumerate(processes) if i not in shard_stats and p.exitcode is not None]
                    if dead:
                        raise RuntimeError(f"vLLM engines {dead} exited without finishing")
                if msg is not None:
                    last_message[msg[1]] = time.time()
                    built[msg[1]] = True
                    if msg[0] == "results":
                        yield from msg[2]
                    elif msg[0] == "done":
                        shard_stats[msg[1]] = msg[2]
                    elif msg[0] == "error":
                        raise RuntimeError(f"vLLM engine {msg[1]} failed:\n{msg[2]}")
                now = time.time()
                stalled = [i for i in range(len(self.shards)) if i not in shard_stats and now - last_message[i] >
                           (self.hang_timeout if built[i] else self.stall_timeout)]
                if stalled:
                    raise EngineStalled(f"vLLM engines {stalled} stopped sending heartbeats "
                                        f"(built: {[built[i] for i in stalled]})")
            ok = True
        finally:
            for p in processes:
                if ok:
                    p.join(timeout=60)
                if p.is_alive():
                    _kill_tree(p.pid)   # the engine core is a separate process and would keep its GPU memory
            # after a failure the task queue may still hold units; do not block on flushing them
            task_queue.cancel_join_thread()
            task_queue.close()
            result_queue.close()

        finish = [st["finish_s"] for st in shard_stats.values()]
        busy = sum(st["busy_samples"] for st in shard_stats.values())
        weighted = lambda k: (sum(st[k] * st["busy_samples"] for st in shard_stats.values()) / busy  # noqa: E731
                              if busy else 0.0)
        self.stats = dict(
            sequences_per_engine=[shard_stats[i]["sequences"] for i in sorted(shard_stats)],
            starved_frac=weighted("starved_frac"),
            finish_spread_s=max(finish) - min(finish),
            tail_idle_gpu_s=sum(max(finish) - f for f in finish),
            mean_running=weighted("mean_running"),
            mean_kv_usage=weighted("mean_kv_usage"),
        )
