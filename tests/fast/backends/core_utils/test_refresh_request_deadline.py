"""core.refresh_request_timeout bounds generation, not delivery of a finished response.

kf-hero-miles-real-8node: all 747 "timed out" samples had finished at the HTTP
workers 1,416-1,738 s after admission, but reached the producer 963-2,452 s
later because the completed queue was full and the producer node's Ray object
store was spilling. They were counted as timeouts and the run aborted.

Abandoned requests (deadline or cancellation) are still aborted exactly once
(#48), and the worker never keeps a response nobody will fetch.
"""

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
import ray

from miles.backends.core_utils.rollout import refreshing_rollout
from miles.backends.core_utils.rollout.errors import GenerationRequestTimeout, ResponseLost, WorkerStatusTimeout
from miles.rollout.base_types import GenerateFnInput
from miles.utils import http_utils
from miles.utils.types import Sample

GENERATION_SECONDS = 0.05
DELIVERY_SECONDS = 0.6
TIMEOUT_SECONDS = 0.3

RESPONSE = {
    "text": "ok",
    "meta_info": {
        "finish_reason": {"type": "stop"},
        "prompt_tokens": 1,
        "output_token_logprobs": [[-0.5, 7], [-0.25, 8]],
        "weight_version": "0",
        "weight_versions": [{"version": "0", "start": 0, "end": 2}],
    },
}


def _args(port, timeout):
    return SimpleNamespace(
        olmo_core=SimpleNamespace(refresh_request_timeout=timeout, pipeline_observation_interval=0),
        save=None,
        sglang_router_policy="consistent_hashing",
        sglang_router_ip="127.0.0.1",
        sglang_router_port=port,
        rollout_max_response_len=2,
        rollout_max_context_len=3,
        use_sampling_support_replay=False,
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        rollout_top_logprobs_num=0,
        sglang_speculative_algorithm=None,
    )


class _Aborts:
    def __init__(self):
        self.ids = []

    def abort(self, request_id):
        self.ids.append(request_id)


def _producer(args):
    fn = refreshing_rollout.RefreshingRolloutFn.__new__(refreshing_rollout.RefreshingRolloutFn)
    fn.args = args
    fn._request_aborter = _Aborts()
    return fn


def _generate(fn):
    args = fn.args
    state = SimpleNamespace(args=args, processor=None, tokenizer=SimpleNamespace(encode=lambda *a, **kw: [1]))
    sample = Sample(index=0, group_index=0, prompt="question")
    return fn._generate_response_impl(GenerateFnInput(state, sample, {}, evaluation=False))


class _LateDeliveryWorker:
    """An HTTP worker whose generation finishes fast but whose response reaches the caller late.

    ``do_post`` is the single call the producer awaited before the fix: Ray
    resolves it only once the result has been transferred, so delivery time is
    inside it. The held-result calls split generation from delivery; the take
    starts at once (like Ray's delivery concurrency group) and its reply reaches
    the caller late, like a transfer to a producer behind a busy object store.
    """

    def __init__(self, generation_seconds=GENERATION_SECONDS, delivery_seconds=DELIVERY_SECONDS):
        self.generation_seconds = generation_seconds
        self.delivery_seconds = delivery_seconds
        self.held = http_utils._HeldResults()
        self.discarded = []
        self.do_post = SimpleNamespace(remote=self._do_post)
        self.post_and_hold = SimpleNamespace(remote=self._post_and_hold)
        # Ray starts an actor call when it is submitted, not when its ref is awaited.
        self.take_result = SimpleNamespace(remote=lambda *a, **kw: asyncio.ensure_future(self._take_result(*a, **kw)))
        self.discard_result = SimpleNamespace(remote=self._discard)

    async def _generation(self):
        await asyncio.sleep(self.generation_seconds)
        return json.loads(json.dumps(RESPONSE))

    async def _do_post(self, *args, **kwargs):
        result = await self._generation()
        await asyncio.sleep(self.delivery_seconds)
        return result

    async def _post_and_hold(self, key, *args, timeout, **kwargs):
        return await self.held.run(key, self._generation(), timeout)

    async def _take_result(self, key, wait_seconds):
        result = await self.held.take(key, wait_seconds)
        await asyncio.sleep(self.delivery_seconds)
        return result

    def _discard(self, key):
        self.discarded.append(key)
        self.held.discard(key)


@pytest.fixture
def no_ray_cancel(monkeypatch):
    cancelled = []
    monkeypatch.setattr(http_utils, "_cancel_remote_post", cancelled.append)
    return cancelled


def _use_workers(monkeypatch, workers):
    monkeypatch.setattr(http_utils, "_distributed_post_enabled", True)
    monkeypatch.setattr(http_utils, "_post_actors", workers)
    monkeypatch.setattr(http_utils, "_post_actor_idx", 0)


def test_finished_generation_delivered_late_is_not_a_timeout(monkeypatch, no_ray_cancel):
    worker = _LateDeliveryWorker()
    _use_workers(monkeypatch, [worker])
    fn = _producer(_args(1, TIMEOUT_SECONDS))
    started = time.monotonic()
    output = asyncio.run(_generate(fn))
    # Delivery really was slower than the deadline; the sample still counts.
    assert time.monotonic() - started >= GENERATION_SECONDS + DELIVERY_SECONDS
    assert output.samples.tokens == [1, 7, 8]
    assert output.samples.rollout_log_probs == [-0.5, -0.25]
    assert len(worker.held) == 0 and worker.discarded == [] and no_ray_cancel == []
    assert fn._request_aborter.ids == []


def test_generation_that_never_finishes_times_out_and_is_aborted_once(monkeypatch, no_ray_cancel):
    worker = _LateDeliveryWorker(generation_seconds=60)
    _use_workers(monkeypatch, [worker])
    fn = _producer(_args(1, TIMEOUT_SECONDS))
    started = time.monotonic()
    with pytest.raises(GenerationRequestTimeout, match="refresh_request_timeout"):
        asyncio.run(_generate(fn))
    assert time.monotonic() - started < 5
    assert len(fn._request_aborter.ids) == 1
    assert len(worker.held) == 0


def test_unresponsive_worker_times_out_at_backstop_cancels_and_discards(monkeypatch, no_ray_cancel):
    worker = _LateDeliveryWorker()

    async def hung(key, *args, **kwargs):
        await asyncio.sleep(60)

    worker.post_and_hold = SimpleNamespace(remote=hung)
    _use_workers(monkeypatch, [worker])
    monkeypatch.setattr(http_utils, "_WORKER_STATUS_GRACE_SECONDS", 0.1)
    fn = _producer(_args(1, TIMEOUT_SECONDS))
    # Retried like a generation timeout, but diagnosed as a missing worker status.
    with pytest.raises(WorkerStatusTimeout, match="HTTP worker saturation") as raised:
        asyncio.run(_generate(fn))
    assert isinstance(raised.value, GenerationRequestTimeout)
    assert "refresh_request_timeout" not in str(raised.value)
    # Both the generation and its waiting delivery call are cancelled.
    assert len(worker.discarded) == 1 and len(no_ray_cancel) == 2
    assert len(fn._request_aborter.ids) == 1


@pytest.mark.parametrize("cancel_after", [GENERATION_SECONDS / 2, GENERATION_SECONDS + DELIVERY_SECONDS / 2])
def test_cancel_aborts_once_and_releases_the_held_response(monkeypatch, no_ray_cancel, cancel_after):
    """A failed sibling cancels this request during generation or during delivery."""
    worker = _LateDeliveryWorker()
    _use_workers(monkeypatch, [worker])
    fn = _producer(_args(1, 30))

    async def scenario():
        task = asyncio.create_task(_generate(fn))
        await asyncio.sleep(cancel_after)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert len(fn._request_aborter.ids) == 1
    # During delivery the response has already left the worker; there is nothing to discard.
    assert len(worker.discarded) == (1 if cancel_after < GENERATION_SECONDS else 0)
    assert len(worker.held) == 0, "a cancelled request must not leave its response on the worker"
    # The worker call is cancelled only while generation is still running.
    # The generation and delivery calls are cancelled only while generation is still running.
    assert len(no_ray_cancel) == (2 if cancel_after < GENERATION_SECONDS else 0)


def test_held_results_free_abandoned_keys():
    held = http_utils._HeldResults()

    async def finished():
        return "result"

    async def slow():
        await asyncio.sleep(0.05)
        return "result"

    async def scenario():
        # Abandoned while running: the result must not be retained.
        running = asyncio.create_task(held.run("running", slow(), 1))
        await asyncio.sleep(0)
        held.discard("running")
        await running
        # Finished before its take arrived, then abandoned: the held result is freed.
        await held.run("late", finished(), 1)
        held.discard("late")
        # Discarding a key that was already taken or never ran leaves nothing behind.
        held.discard("unknown")
        # A waiting take is released by a discard.
        waiting = asyncio.create_task(held.take("waiting", 10))
        await asyncio.sleep(0)
        held.discard("waiting")
        assert await waiting is None
        return await held.run("kept", finished(), 1)

    status = asyncio.run(scenario())
    assert "completed_unix" in status
    assert held._results.keys() == {"kept"} and not held._running and not held._takers
    # Discarding a key no call has reached leaves only a bounded tombstone.
    assert "unknown" in held._abandoned and "unknown" in held._ended
    assert asyncio.run(held.take("kept", 1)) == "result"
    assert len(held) == 0


def test_a_waiting_take_receives_the_response_the_moment_generation_ends():
    """The response leaves the worker when generation finishes, so nothing stays on this
    detached actor for a caller that died, and a slow caller cannot lose it to a TTL."""
    held = http_utils._HeldResults()

    async def finished():
        await asyncio.sleep(0.05)
        return "result"

    async def scenario():
        take = asyncio.create_task(held.take("key", 10))
        await asyncio.sleep(0)
        status = await held.run("key", finished(), 1)
        assert "completed_unix" in status
        assert not held._results, "delivered to the waiting take, not held"
        return await take

    assert asyncio.run(scenario()) == "result"
    assert len(held) == 0


def test_a_take_that_arrives_late_still_gets_the_response():
    """Ray does not order calls across concurrency groups; a late take finds the result."""
    held = http_utils._HeldResults()

    async def finished():
        return "result"

    async def scenario():
        await held.run("key", finished(), 1)
        await asyncio.sleep(0.2)  # a busy producer, far past any generation deadline
        return await held.take("key", 10)

    assert asyncio.run(scenario()) == "result"
    assert len(held) == 0


def test_a_take_that_gives_up_drops_a_later_result():
    held = http_utils._HeldResults()

    async def slow():
        await asyncio.sleep(0.2)
        return "result"

    async def never_started():
        return "result"

    async def scenario():
        running = asyncio.create_task(held.run("running", slow(), 1))
        await asyncio.sleep(0)
        assert await held.take("running", 0.05) is None
        await running
        # A take that gave up before its call even started: the call is skipped.
        assert await held.take("queued", 0.01) is None
        return await held.run("queued", never_started(), 1)

    assert asyncio.run(scenario()) == {"abandoned": True}
    assert len(held) == 0


def test_a_discard_racing_completion_never_strands_the_response():
    """Codex repro: a discard landing between 'no longer running' and delivery used to see
    neither a running call nor a stored result, so the response stayed forever."""
    held = http_utils._HeldResults()
    finish = held._finish

    def discard_at_the_boundary(key, result):
        held.discard(key)
        finish(key, result)

    held._finish = discard_at_the_boundary

    async def finished():
        return b"x" * 1_000_000

    async def scenario():
        take = asyncio.create_task(held.take("key", 10))
        await asyncio.sleep(0)
        await held.run("key", finished(), 1)
        return await take

    assert asyncio.run(scenario()) is None
    assert len(held) == 0 and not held._results


def test_a_take_after_a_failed_or_timed_out_call_returns_at_once_and_leaves_nothing():
    held = http_utils._HeldResults()

    async def hung():
        await asyncio.sleep(10)

    async def scenario():
        status = await held.run("key", hung(), 0.01)
        assert status["timed_out"]
        return await asyncio.wait_for(held.take("key", 60), 1)

    assert asyncio.run(scenario()) is None
    assert len(held) == 0 and not held._ended


def test_a_discard_before_either_call_frees_the_delivery_slot_and_skips_the_call():
    """Codex repro: a generation cancelled while queued may never start, and its discard
    can reach the worker before the take. The late take must not hold a delivery slot
    until its deadline, the late call must not run, and later requests still deliver."""
    held = http_utils._HeldResults()

    async def generation():
        return "result"

    async def scenario():
        held.discard("cancelled")
        assert await asyncio.wait_for(held.take("cancelled", 600), 1) is None
        assert await held.run("cancelled", generation(), 1) == {"abandoned": True}
        take = asyncio.create_task(held.take("next", 10))
        await asyncio.sleep(0)
        await held.run("next", generation(), 1)
        return await take

    assert asyncio.run(scenario()) == "result"
    assert len(held) == 0


def test_a_cancelled_delivery_call_drops_the_response_when_generation_finishes():
    """Codex repro: Ray cancels take_result while it waits and the generation still completes."""
    held = http_utils._HeldResults()

    async def slow():
        await asyncio.sleep(0.05)
        return b"x" * 1_000_000

    async def scenario():
        take = asyncio.create_task(held.take("key", 10))
        running = asyncio.create_task(held.run("key", slow(), 1))
        await asyncio.sleep(0.01)
        take.cancel()
        with pytest.raises(asyncio.CancelledError):
            await take
        return await running

    assert "completed_unix" in asyncio.run(scenario())
    assert len(held) == 0 and not held._results


def test_a_response_whose_take_never_starts_expires_without_another_request(monkeypatch):
    monkeypatch.setattr(http_utils, "_WORKER_STATUS_GRACE_SECONDS", 0.05)
    held = http_utils._HeldResults()

    async def finished():
        return b"x" * 1_000_000

    async def scenario():
        await held.run("key", finished(), 1)
        assert held._results.keys() == {"key"}, "a take still on its way can collect it"
        await asyncio.sleep(0.1)  # no further calls reach the worker

    asyncio.run(scenario())
    assert len(held) == 0 and not held._results
    # A take that was merely queued past the grace returns at once instead of waiting.
    assert asyncio.run(asyncio.wait_for(held.take("key", 600), 1)) is None
    assert not held._ended


def test_a_lost_response_is_retried_through_bounded_group_recovery(monkeypatch, no_ray_cancel):
    """If the worker no longer holds a finished response, the producer gets a retryable
    GenerationRequestTimeout subclass, not a fatal RuntimeError."""
    worker = _LateDeliveryWorker(delivery_seconds=0)

    async def lost(key, wait_seconds):
        await worker.held.take(key, wait_seconds)
        return None

    worker.take_result = SimpleNamespace(remote=lambda *a, **kw: asyncio.ensure_future(lost(*a, **kw)))
    _use_workers(monkeypatch, [worker])
    fn = _producer(_args(1, 30))
    with pytest.raises(ResponseLost, match="no longer held the response") as raised:
        asyncio.run(_generate(fn))
    assert isinstance(raised.value, GenerationRequestTimeout)


def test_bounded_keys_forget_the_oldest():
    keys = http_utils._BoundedKeys(limit=2)
    for key in ("a", "b", "c"):
        keys.add(key)
    assert "a" not in keys and "b" in keys and "c" in keys and len(keys) == 2


def test_missing_worker_status_is_not_reported_as_a_generation_timeout(monkeypatch, no_ray_cancel):
    worker = _LateDeliveryWorker()

    async def hung(key, *args, **kwargs):
        await asyncio.sleep(60)

    worker.post_and_hold = SimpleNamespace(remote=hung)
    monkeypatch.setattr(http_utils, "_WORKER_STATUS_GRACE_SECONDS", 0.1)
    with pytest.raises(TimeoutError, match="No HTTP worker status within 0.4s") as raised:
        asyncio.run(http_utils._post_remote_with_deadline(worker, "http://unused", {}, 1, headers=None, timeout=0.3))
    assert "not a worker-reported generation timeout" in str(raised.value)
    # Both the generation and its waiting delivery call are cancelled.
    assert len(worker.discarded) == 1 and len(no_ray_cancel) == 2


class _Engine:
    """Hangs for ``delay`` seconds, then answers; records when the client closes the connection."""

    def __init__(self, delay):
        self.closed = threading.Event()
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.connection.settimeout(delay)
                try:
                    if self.connection.recv(1) == b"":
                        engine.closed.set()
                        return
                except TimeoutError:
                    pass
                except OSError:
                    engine.closed.set()
                    return
                body = json.dumps(RESPONSE).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def ray_worker(monkeypatch, ray_local_mode):
    for key, value in {"_post_actors": [], "_client_concurrency": 2, "_post_actor_idx": 0}.items():
        monkeypatch.setattr(http_utils, key, value)
    monkeypatch.setattr(http_utils, "_distributed_post_enabled", True)
    args = SimpleNamespace(num_gpus_per_node=1, http_post_actors_per_node=1, http_post_num_cpus=1)
    args.olmo_core = SimpleNamespace(pipeline_observation_interval=0)
    args.save = None
    http_utils._init_ray_distributed_post(args)
    (actor,) = http_utils._post_actors
    yield actor
    ray.kill(actor)


def _held_on(actor):
    deadline = time.monotonic() + 10
    while True:
        held = ray.get(actor.held_requests.remote())
        if held == 0 or time.monotonic() > deadline:
            return held
        time.sleep(0.05)


def test_real_worker_times_out_a_stuck_request_and_closes_it(ray_worker):
    """Ray end to end: the worker enforces the deadline and closes the engine connection."""
    with _Engine(delay=60) as engine:
        fn = _producer(_args(engine.server.server_port, 1.0))
        started = time.monotonic()
        with pytest.raises(GenerationRequestTimeout):
            asyncio.run(_generate(fn))
        assert time.monotonic() - started < 30
        assert engine.closed.wait(10), "worker deadline must close the engine connection"
    assert len(fn._request_aborter.ids) == 1
    assert _held_on(ray_worker) == 0


def test_real_worker_cancel_stops_the_call_and_holds_nothing(ray_worker):
    """Ray end to end: cancelling mid-generation ray.cancels the worker call and leaks nothing."""
    with _Engine(delay=3) as engine:
        fn = _producer(_args(engine.server.server_port, 30))

        async def scenario():
            task = asyncio.create_task(_generate(fn))
            await asyncio.sleep(1.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(scenario())
        assert engine.closed.wait(10), "ray.cancel must close the engine connection"
    assert len(fn._request_aborter.ids) == 1
    assert _held_on(ray_worker) == 0


@ray.remote
class _Producer:
    async def generate(self, worker, url, timeout):
        return await http_utils._post_remote_with_deadline(worker, url, {}, 1, headers=None, timeout=timeout)


def test_real_worker_releases_the_response_of_a_producer_that_died(ray_worker):
    """Ray end to end: the HTTP actor is detached, so it must not keep a dead producer's response."""
    with _Engine(delay=2) as engine:
        producer = _Producer.remote()
        ref = producer.generate.remote(ray_worker, f"http://127.0.0.1:{engine.server.server_port}/generate", 30)
        time.sleep(1.0)
        assert ray.get(ray_worker.held_requests.remote()) > 0, "the request is in flight"
        ray.kill(producer)
        with pytest.raises(ray.exceptions.RayActorError):
            ray.get(ref)
        # The engine answers after the producer is gone; nothing may stay on the worker.
        time.sleep(2.0)
        assert _held_on(ray_worker) == 0


def test_real_worker_delivers_even_when_every_generation_slot_is_busy(ray_worker):
    """Ray end to end: the take does not queue behind generations on the same actor."""
    with _Engine(delay=0.2) as engine:
        url = f"http://127.0.0.1:{engine.server.server_port}/generate"

        async def scenario():
            return await asyncio.gather(
                *(
                    http_utils._post_remote_with_deadline(ray_worker, url, {}, 1, headers=None, timeout=30)
                    for _ in range(6)
                )
            )

        responses = asyncio.run(scenario())
    assert [response["text"] for response in responses] == ["ok"] * 6
    assert _held_on(ray_worker) == 0


def test_real_worker_returns_a_response_and_releases_it(ray_worker):
    with _Engine(delay=0.2) as engine:
        output = asyncio.run(_generate(_producer(_args(engine.server.server_port, 30))))
    assert output.samples.tokens == [1, 7, 8]
    assert _held_on(ray_worker) == 0
