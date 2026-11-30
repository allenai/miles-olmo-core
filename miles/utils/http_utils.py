import asyncio
import collections
import ipaddress
import json
import multiprocessing
import os
import random
import socket
import subprocess
import threading
import time
import uuid

import httpx

from miles.utils import logger_utils
from miles.utils.http_post_errors import HTTPPostFailure
from miles.utils.http_post_observer import PostObserver
from miles.utils.logging_utils import configure_logger_raw
from miles.utils.rollout_replay import compact_token_logprobs as compact_token_logprobs_response
from miles.utils.rollout_replay import decode_response_routes

logger = logger_utils.setup_logger(__name__)

MILES_HOST_IP_ENV = "MILES_HOST_IP"
MILES_PREFER_IPV6_ENV = "MILES_PREFER_IPV6"

_CONNECT_ATTEMPT_TIMEOUT_SECONDS = 1.0
_CONNECT_RETRY_INTERVAL_SECONDS = 0.5


def find_available_port(base_port: int):
    port = base_port + random.randint(100, 1000)
    while True:
        if is_port_available(port):
            return port
        if port < 60000:
            port += 42
        else:
            port -= 43


def is_port_available(port):
    """Return whether a port is available."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("", port))
            s.listen(1)
            return True
        except OSError:
            return False
        except OverflowError:
            return False


def wait_for_server_ready(
    host: str,
    port: int,
    process: "multiprocessing.Process | subprocess.Popen | None" = None,
    timeout: float = 30,
) -> None:
    """Poll until a TCP port is accepting connections.

    Raises ``RuntimeError`` if the process dies or the timeout is exceeded.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process is not None and not _is_process_running(process):
            raise RuntimeError(f"Server process died before port {port} became ready")
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"Server at {host}:{port} not ready after {timeout}s")


async def wait_tcp_ready_async(host: str, port: int, *, timeout: float = 30) -> None:
    """Poll until a TCP port accepts connections."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        try:
            _reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host.strip("[]"), port), timeout=_CONNECT_ATTEMPT_TIMEOUT_SECONDS
            )
            writer.close()
            await writer.wait_closed()
            return
        except (OSError, asyncio.TimeoutError):
            await asyncio.sleep(_CONNECT_RETRY_INTERVAL_SECONDS)
    raise RuntimeError(f"Server at {host}:{port} not ready after {timeout}s")


def _is_process_running(process: "multiprocessing.Process | subprocess.Popen") -> bool:
    if isinstance(process, subprocess.Popen):
        return process.poll() is None
    return process.is_alive()


def resolve_ip(host: str) -> str:
    bare = host.strip("[]")
    try:
        ipaddress.ip_address(bare)
    except ValueError:
        pass
    else:
        return wrap_ipv6(bare)

    # "Prefer" is indeed strict to match old semantics
    prefer_ipv6 = os.getenv(MILES_PREFER_IPV6_ENV, "0").lower() in ("1", "true", "yes", "on")
    family = socket.AF_INET6 if prefer_ipv6 else socket.AF_INET
    # getaddrinfo allows specifying the family (AF_INET or AF_INET6)
    # Result format: [(family, type, proto, canonname, sockaddr), ...]
    infos = socket.getaddrinfo(bare, None, family=family, type=socket.SOCK_STREAM)
    for info in infos:
        ip = info[4][0]  # The first element of sockaddr is the IP
        # Must filter out loopback addresses to avoid "127.0.0.1" issues
        if not ipaddress.ip_address(ip).is_loopback:
            return wrap_ipv6(ip)

    raise RuntimeError(f"{host!r} resolves to no non-loopback {family.name} address, so nothing can bind on it")


def wrap_ipv6(host):
    """Wrap IPv6 address in [] if needed."""
    try:
        ipaddress.IPv6Address(host.strip("[]"))
        return f"[{host.strip('[]')}]"
    except ipaddress.AddressValueError:
        return host


def router_worker_base_urls(urls: list[str]) -> list[str]:
    """Strip the `@<rank>` suffix dp-aware routing adds; ranks of one engine dedupe to one address."""
    bases = []
    for url in urls:
        base, sep, rank = url.rpartition("@")
        if sep and rank.isdigit():
            url = base
        if url not in bases:
            bases.append(url)
    return bases


def run_router(args):
    # Spawned as a fresh interpreter, so it inherits no logging config.
    configure_logger_raw("router")
    try:
        from sglang_router.launch_router import launch_router

        router = launch_router(args)
        if router is None:
            return 1
        return 0
    except Exception as e:
        logger.info(e)
        return 1


def terminate_process(process: multiprocessing.Process, timeout: float = 1.0) -> None:
    """Terminate a process gracefully, with forced kill as fallback.

    Args:
        process: The process to terminate
        timeout: Seconds to wait for graceful termination before forcing kill
    """
    if not process.is_alive():
        return

    process.terminate()
    process.join(timeout=timeout)
    if process.is_alive():
        process.kill()
        process.join()


class GeneralHttpClientProvider:
    _CONNECT_TIMEOUT = 10.0
    _WRITE_TIMEOUT = 60.0
    _POOL_TIMEOUT = 60.0
    _TIMEOUT = httpx.Timeout(connect=_CONNECT_TIMEOUT, read=None, write=_WRITE_TIMEOUT, pool=_POOL_TIMEOUT)
    _LIMITS = httpx.Limits(max_connections=None, max_keepalive_connections=None)

    # TODO: entries are never evicted and the clients are never aclose()d, so a caller that keeps
    # creating event loops (repeated asyncio.run) leaks one client and its keep-alive sockets per
    # loop. Today's call sites use a bounded number of loops; add eviction before that stops holding.
    _clients: dict[asyncio.AbstractEventLoop, httpx.AsyncClient] = {}

    @classmethod
    def client(cls) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        client = cls._clients.get(loop)
        if client is None:
            client = httpx.AsyncClient(timeout=cls._TIMEOUT, limits=cls._LIMITS)
            cls._clients[loop] = client
        return client


# TODO: the client below is not general — it carries a rollout-specific connection limit and an
# optional ray-distributed POST path. Rename it (or fold it into GeneralHttpClientProvider with the
# limit as an argument) once the rollout request path is reworked.
_http_client: httpx.AsyncClient | None = None
_client_concurrency: int = 0

# Optional Ray-based distributed POST dispatch
_distributed_post_enabled: bool = False
_post_actors: list[object] = []
_post_actor_idx: int = 0


def _next_actor():
    global _post_actor_idx
    if not _post_actors:
        return None
    actor = _post_actors[_post_actor_idx % len(_post_actors)]
    _post_actor_idx = (_post_actor_idx + 1) % len(_post_actors)
    return actor


async def _post(
    client, url, payload, max_retries=60, action="post", headers=None, *, return_bytes=False, observation=None
):
    retry_count = 0
    while retry_count < max_retries:
        try:
            if action in ("delete", "get"):
                assert not payload
                response = await getattr(client, action)(url, headers=headers)
            else:
                response = await getattr(client, action)(url, json=payload or {}, headers=headers)
            response.raise_for_status()
            if observation is not None:
                observation.update(response_bytes=len(response.content), response_body_ready_unix=time.time())
            if return_bytes:
                return response.content
            decode_start, decode_cpu_start = time.monotonic(), time.thread_time()
            try:
                output = response.json()
            except json.JSONDecodeError:
                output = response.text
            finally:
                if observation is not None:
                    observation.update(
                        json_decode_seconds=time.monotonic() - decode_start,
                        json_decode_thread_cpu_seconds=time.thread_time() - decode_cpu_start,
                    )
        except Exception as e:
            retry_count += 1

            if isinstance(e, httpx.HTTPStatusError):
                response_text = e.response.text
            else:
                response_text = None

            logger.info(
                f"Error: {e}, retrying... (attempt {retry_count}/{max_retries}, url={url}, response={response_text})"
            )
            if retry_count >= max_retries:
                logger.info(f"Max retries ({max_retries}) reached, failing... (url={url})")
                raise e
            await asyncio.sleep(1)
            continue
        break

    return output


async def wait_http_ok(url: str, *, json_payload=None, timeout: float = 180.0, request_timeout: float = 60.0) -> None:
    """Poll ``url`` until it answers HTTP 200 (POST when ``json_payload`` is given,
    else GET); raise ``TimeoutError`` past the deadline."""
    deadline = time.time() + timeout
    last_error = "no attempt made"
    async with httpx.AsyncClient() as client:
        while True:
            try:
                if json_payload is not None:
                    response = await client.post(url, json=json_payload, timeout=request_timeout)
                else:
                    response = await client.get(url, timeout=request_timeout)
                if response.status_code == 200:
                    return
                last_error = f"HTTP {response.status_code}"
            except httpx.HTTPError as e:
                last_error = repr(e)
            if time.time() > deadline:
                raise TimeoutError(f"{url} not ready after {timeout}s: {last_error}")
            await asyncio.sleep(5)


async def post_bytes_no_retry(url: str, payload: dict, *, timeout: float) -> bytes:
    """Perform one raw-bytes POST with a total timeout."""
    assert _http_client is not None, "init_http_client() must run before post_bytes_no_retry()"

    async def _do() -> bytes:
        response = await _http_client.post(url, json=payload)
        if not (200 <= response.status_code < 300):
            raise RuntimeError(f"POST {url} failed with {response.status_code}: {response.text}")
        return response.content

    return await asyncio.wait_for(_do(), timeout=timeout)


def init_http_client(args):
    """Initialize HTTP client and optionally enable distributed POST via Ray."""
    global _http_client, _client_concurrency, _distributed_post_enabled
    rollout_num_gpus = args.rollout_num_gpus or 0
    if rollout_num_gpus == 0 and not args.eval_uses_snapshots:
        return

    _client_concurrency = args.sglang_server_concurrency * rollout_num_gpus // args.rollout_num_gpus_per_engine
    if args.eval_num_gpus > 0:
        _client_concurrency += args.sglang_server_concurrency * args.eval_num_gpus // args.eval_num_gpus_per_engine
    _client_concurrency = max(_client_concurrency, args.sglang_server_concurrency)
    if _http_client is None:
        _http_client = httpx.AsyncClient(
            limits=_rollout_client_limits(_client_concurrency),
            timeout=httpx.Timeout(None),
        )

    # Optionally initialize distributed POST via Ray without changing interfaces
    if args.use_distributed_post:
        _init_ray_distributed_post(args)
        _distributed_post_enabled = True


def _rollout_client_limits(concurrency):
    # Large generation responses can stall the consumer after HTTPX chooses an
    # idle socket but before it writes. The server can close that socket in the
    # meantime, losing a whole prompt group to ReadError. New connections avoid
    # this idle-reuse race without retrying potentially delivered generations.
    # General/control clients owned by other providers retain their own pools.
    return httpx.Limits(max_connections=max(1, concurrency), max_keepalive_connections=0)


class _HeldResults:
    """Worker-side generation deadline, separated from delivery to the caller.

    ``run`` bounds only the HTTP call (serving queue, generation, engine pauses)
    and returns a small status that Ray inlines in the task reply. The caller
    submits ``take`` before ``run``; it waits in the actor's delivery concurrency
    group (never queued behind generations) and returns the response as soon as
    ``run`` finishes. A slow object transfer to a busy caller therefore cannot
    turn a finished generation into a timeout, and the response leaves this
    detached actor when generation ends, even if the caller has died.
    """

    def __init__(self):
        # Ray runs each concurrency group of an async actor on its own event loop
        # thread, so takes and runs meet across threads: guard the state with a lock
        # and wake a waiting take on its own loop.
        self._lock = threading.Lock()
        # key -> (future, loop) of a take waiting for its response
        self._takers = {}
        # Responses that finished before their take arrived (Ray does not order the
        # two calls across concurrency groups); the take is already on its way.
        self._results = {}
        self._running = set()
        # Calls the caller gave up on; their results are dropped.
        self._abandoned = _BoundedKeys()
        # Calls that ended without a response (timeout, failure, abandoned), so a take
        # that arrives after the call returns at once instead of waiting.
        self._ended = _BoundedKeys()

    async def run(self, key, call, timeout):
        with self._lock:
            skip = key in self._abandoned
            if skip:
                # The take gave up before this call started (its caller is gone).
                self._abandoned.discard(key)
            else:
                self._running.add(key)
        if skip:
            call.close()
            return {"abandoned": True}
        started = time.monotonic()
        result = None
        try:
            result = await asyncio.wait_for(call, timeout)
        except asyncio.TimeoutError:
            # Cancelling the call closes its connection to the router.
            return {"timed_out": True, "elapsed_seconds": time.monotonic() - started}
        finally:
            # Finish and hand off in one critical section, so a concurrent discard sees
            # either a running call or a delivered result, never neither. Also on
            # cancellation (ray.cancel), so nothing about this key stays behind.
            self._finish(key, None if isinstance(result, HTTPPostFailure) else result)
        if isinstance(result, HTTPPostFailure):
            return {"failure": result}
        return {"elapsed_seconds": time.monotonic() - started, "completed_unix": time.time()}

    def _finish(self, key, result):
        with self._lock:
            self._running.discard(key)
            abandoned = key in self._abandoned
            self._abandoned.discard(key)
            if result is not None and not abandoned:
                if not self._wake(key, result):
                    self._results[key] = result
                    # The take is submitted first and never queues behind generations, so
                    # a response nobody takes within the grace means the take is gone
                    # (cancelled before it started, or its caller died).
                    asyncio.get_running_loop().call_later(_WORKER_STATUS_GRACE_SECONDS, self._expire, key)
            elif not self._wake(key, None):
                self._ended.add(key)

    def _expire(self, key):
        with self._lock:
            expired = self._results.pop(key, _MISSING) is not _MISSING
            if expired:
                # A take that still arrives returns at once; its caller retries the group.
                self._ended.add(key)
        if expired:
            logger.warning("Dropped a distributed HTTP response no caller took: key=%s", key)

    async def take(self, key, wait_seconds):
        """Return the response, or None if the call failed, timed out or was discarded."""
        loop = asyncio.get_running_loop()
        with self._lock:
            if key in self._results:
                return self._results.pop(key)
            if key in self._ended:
                self._ended.discard(key)
                return None
            taker = loop.create_future()
            self._takers[key] = (taker, loop)
        try:
            return await asyncio.wait_for(taker, wait_seconds)
        except asyncio.TimeoutError:
            self._give_up(key)
            return None
        except asyncio.CancelledError:
            # ray.cancel of the delivery call, or the caller is gone.
            self._give_up(key)
            raise
        finally:
            with self._lock:
                self._takers.pop(key, None)

    def _give_up(self, key):
        """Nobody will take this key's response; drop it now or when (if) the call finishes."""
        with self._lock:
            self._takers.pop(key, None)
            if self._results.pop(key, _MISSING) is _MISSING:
                self._abandoned.add(key)

    def discard(self, key):
        with self._lock:
            woke = self._wake(key, None)
            if self._results.pop(key, _MISSING) is not _MISSING:
                return
            if key in self._running:
                self._abandoned.add(key)
            elif key not in self._ended:
                # The call has not started (Ray does not order calls across concurrency
                # groups, and a cancelled call may never start): skip it if it does, and
                # let a take that has not arrived yet return at once instead of holding a
                # delivery slot until its deadline.
                self._abandoned.add(key)
                if not woke:
                    self._ended.add(key)

    def _wake(self, key, value):
        """Resolve a waiting take on its own loop; call with the lock held."""
        if key not in self._takers:
            return False
        taker, loop = self._takers.pop(key)
        loop.call_soon_threadsafe(_resolve, taker, value)
        return True

    def __len__(self):
        with self._lock:
            # Held resources only; the bounded abandoned/ended tombstones are bookkeeping.
            return len(self._results) + len(self._running) + len(self._takers)


class _BoundedKeys:
    """Insertion-ordered key set that forgets its oldest keys past ``limit``.

    Bookkeeping for calls whose two halves arrive out of order; a key that falls out
    only costs a take waiting until its own deadline.
    """

    def __init__(self, limit=65536):
        self._keys = collections.OrderedDict()
        self._limit = limit

    def add(self, key):
        self._keys[key] = None
        self._keys.move_to_end(key)
        while len(self._keys) > self._limit:
            self._keys.popitem(last=False)

    def discard(self, key):
        self._keys.pop(key, None)

    def __contains__(self, key):
        return key in self._keys

    def __len__(self):
        return len(self._keys)

    def __bool__(self):
        return bool(self._keys)


def _resolve(future, value):
    if not future.done():
        future.set_result(value)


class WorkerResponseLost(RuntimeError):
    """The worker finished the call but no longer holds its response (its take never
    arrived in time). Retryable: the request can be generated again."""


class WorkerStatusTimeout(TimeoutError):
    """The HTTP worker never reported a status: the call may still have been waiting for
    an actor slot, or the worker was lost. Not a worker-reported generation timeout."""


_MISSING = object()
# Backstop for a worker that never reports. The worker enforces the generation
# deadline itself, so its status normally arrives by then.
_WORKER_STATUS_GRACE_SECONDS = 300.0


def _init_ray_distributed_post(args):
    """Initialize one or more Ray async actors per node for HTTP POST.

    Uses NodeAffinitySchedulingStrategy to place actors on distinct nodes.
    Controlled by --http-post-actors-per-node and --http-post-num-cpus.
    """
    global _post_actors
    if _post_actors:
        return  # Already initialized

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    # Discover alive nodes
    nodes = [n for n in ray.nodes() if n.get("Alive")]
    if not nodes:
        raise RuntimeError("No alive Ray nodes to place HTTP POST actors.")

    # Define the async actor. Generation calls use the default concurrency group;
    # response delivery has its own group (sized below) so it never queues behind generations.
    class _HttpPosterActor:
        def __init__(self, *, concurrency: int, observation_dir=None):
            self._observer = PostObserver(observation_dir)
            # Lazy creation to this actor's event loop
            self._client = httpx.AsyncClient(
                limits=_rollout_client_limits(concurrency),
                timeout=httpx.Timeout(None),
            )
            self._held = _HeldResults()

        async def post_and_hold(self, key, url, payload, max_retries=60, headers=None, *, timeout, **options):
            return await self._held.run(
                key, self.do_post(url, payload, max_retries, headers=headers, **options), timeout
            )

        @ray.method(concurrency_group="delivery")
        async def take_result(self, key, wait_seconds):
            return await self._held.take(key, wait_seconds)

        @ray.method(concurrency_group="delivery")
        async def discard_result(self, key):
            self._held.discard(key)

        @ray.method(concurrency_group="delivery")
        async def held_requests(self):
            return len(self._held)

        async def do_post(
            self,
            url,
            payload,
            max_retries=60,
            action="post",
            headers=None,
            *,
            return_bytes=False,
            decode_routed_experts=False,
            compact_token_logprobs=False,
        ):
            observation = self._observer.start(payload)
            result = None
            try:
                response = await _post(
                    self._client,
                    url,
                    payload,
                    max_retries,
                    action=action,
                    headers=headers,
                    return_bytes=return_bytes,
                    observation=observation,
                )
                # Decode after the HTTP retry loop: malformed replay is not a
                # transport failure and must never replay a delivered request.
                processed = response
                if not return_bytes:
                    if decode_routed_experts:
                        processed = decode_response_routes(processed, observation=observation)
                    if compact_token_logprobs:
                        processed = compact_token_logprobs_response(processed, observation=observation)
                result = processed
                return result
            except httpx.HTTPError as error:
                return HTTPPostFailure.capture(error, method=action, url=url)
            finally:
                self._observer.finish(observation, result)

    # Create actors per node
    created = []
    workers_per_node = getattr(args, "http_post_actors_per_node", None)
    workers_per_node = args.num_gpus_per_node if workers_per_node is None else workers_per_node
    worker_cpus = getattr(args, "http_post_num_cpus", 0.001)
    if workers_per_node < 1 or worker_cpus <= 0:
        raise ValueError("HTTP worker count and CPU reservation must be positive")
    total_workers = len(nodes) * workers_per_node
    per_actor_conc = max(1, (_client_concurrency + total_workers - 1) // total_workers)
    observed = getattr(getattr(args, "olmo_core", None), "pipeline_observation_interval", 0) > 0
    observation_dir = getattr(args, "save", None) if observed else None
    logger.info(
        "Distributed HTTP: nodes=%d workers_per_node=%d total_workers=%d cpus_per_worker=%g concurrency_per_worker=%d",
        len(nodes),
        workers_per_node,
        total_workers,
        worker_cpus,
        per_actor_conc,
    )

    # A waiting take is an idle coroutine, so the delivery group is sized well above the
    # calls an actor normally has in flight (per_actor_conc); a take that still queues
    # past the response grace gets a retryable WorkerResponseLost.
    poster = ray.remote(concurrency_groups={"delivery": 4 * per_actor_conc + 64})(_HttpPosterActor)
    for node in nodes:
        node_id = node["NodeID"]
        scheduling = NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
        for _ in range(workers_per_node):
            actor = poster.options(
                name=None,
                lifetime="detached",
                scheduling_strategy=scheduling,
                max_concurrency=per_actor_conc,
                num_cpus=worker_cpus,
            ).remote(concurrency=per_actor_conc, observation_dir=observation_dir)
            created.append(actor)

    _post_actors = created


def _rollout_client() -> httpx.AsyncClient:
    # a process where init_http_client never ran, such as a subproc agent call, gets a default client
    return _http_client if _http_client is not None else GeneralHttpClientProvider.client()


# TODO may generalize the name since it now contains http DELETE/GET etc (with retries and remote-execution)
async def post(
    url,
    payload,
    max_retries=60,
    action="post",
    headers=None,
    *,
    return_bytes=False,
    decode_routed_experts=False,
    compact_token_logprobs=False,
    timeout=None,
):
    """POST ``payload`` and return the parsed response.

    ``decode_routed_experts`` turns the base64 routing blob into an int32 array
    and ``compact_token_logprobs`` turns per-token logprob records into flat
    arrays. Both run where the JSON was parsed, so a distributed HTTP worker
    ships buffers to the producer instead of nested Python objects.

    ``timeout`` bounds the HTTP call where it runs and raises ``TimeoutError``.
    It does not include shipping a finished response from a distributed worker
    to this process: that wait is caller backpressure, not slow generation.
    """
    # If distributed mode is enabled and actors exist, dispatch via Ray.
    if _distributed_post_enabled and _post_actors:
        # A remote failure can follow successful request delivery. Propagate it;
        # the rollout's bounded whole-group recovery owns retries, not this layer.
        actor = _next_actor()
        if actor is not None and timeout is not None:
            return await _post_remote_with_deadline(
                actor,
                url,
                payload,
                max_retries,
                headers=headers,
                timeout=timeout,
                action=action,
                return_bytes=return_bytes,
                decode_routed_experts=decode_routed_experts,
                compact_token_logprobs=compact_token_logprobs,
            )
        if actor is not None:
            ref = actor.do_post.remote(
                url,
                payload,
                max_retries,
                action=action,
                headers=headers,
                return_bytes=return_bytes,
                decode_routed_experts=decode_routed_experts,
                compact_token_logprobs=compact_token_logprobs,
            )
            try:
                result = await ref
            except asyncio.CancelledError:
                # Cancelling the local await does not stop the actor call. Cancel it
                # too: a call still queued never dispatches, and a running one closes
                # its connection, which aborts the request in SGLang.
                _cancel_remote_post(ref)
                raise
            if isinstance(result, HTTPPostFailure):
                raise result.exception()
            return result

    async def local():
        response = await _post(
            _rollout_client(),
            url,
            payload,
            max_retries,
            action=action,
            headers=headers,
            return_bytes=return_bytes,
        )
        if return_bytes:
            return response
        if decode_routed_experts:
            response = decode_response_routes(response)
        if compact_token_logprobs:
            response = compact_token_logprobs_response(response)
        return response

    # In-process, the response is delivered when the call returns.
    return await local() if timeout is None else await asyncio.wait_for(local(), timeout)


async def _post_remote_with_deadline(actor, url, payload, max_retries, *, headers, timeout, **options):
    """Judge the deadline on the worker's finished call; then fetch its response unbounded."""
    key = uuid.uuid4().hex
    # The worker deadline starts when the actor runs the call. Time queued for one of the
    # actor's concurrency slots counts only against this status backstop.
    backstop = timeout + _WORKER_STATUS_GRACE_SECONDS
    # Submitted first, so the response leaves the worker as soon as generation ends.
    response = actor.take_result.remote(key, backstop + _WORKER_STATUS_GRACE_SECONDS)
    ref = actor.post_and_hold.remote(key, url, payload, max_retries, headers=headers, timeout=timeout, **options)
    try:
        status = await asyncio.wait_for(_await_ref(ref), backstop)
    except BaseException as error:
        # Cancelled, or the worker never reported: stop the call (a queued call never
        # dispatches, a running one closes its connection) and release the take.
        _cancel_remote_post(ref)
        _cancel_remote_post(response)
        _discard_remote_result(actor, key)
        if isinstance(error, asyncio.TimeoutError):
            raise WorkerStatusTimeout(
                f"No HTTP worker status within {backstop:g}s; the call may have waited for an actor "
                "slot or the worker was lost (not a worker-reported generation timeout)"
            ) from error
        raise
    # A failed or timed-out call has already released its take on the worker.
    if "failure" in status:
        raise status["failure"].exception()
    if status.get("timed_out"):
        raise TimeoutError(f"HTTP worker deadline {timeout:g}s passed after {status['elapsed_seconds']:.1f}s")
    # Delivery: the generation already finished in time. Do not count transfer
    # or caller backpressure against the deadline. Actor death still raises.
    result = await _await_ref(response)
    if result is None:
        raise WorkerResponseLost(f"HTTP worker no longer held the response for {key} when it was taken")
    return result


def _discard_remote_result(actor, key) -> None:
    try:
        actor.discard_result.remote(key)
    except Exception as error:  # the caller is already unwinding
        logger.warning("Could not discard abandoned distributed HTTP result: %s", error)


async def _await_ref(ref):
    return await ref


def _cancel_remote_post(ref) -> None:
    import ray

    try:
        ray.cancel(ref)
    except Exception as error:  # the caller is already unwinding a cancellation
        logger.warning("Could not cancel abandoned distributed HTTP call: %s", error)


# TODO unify w/ `post` to add retries and remote-execution
async def get(url):
    response = await _rollout_client().get(url)
    response.raise_for_status()
    output = response.json()
    return output
