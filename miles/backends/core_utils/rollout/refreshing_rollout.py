"""Keep unfinished single-turn generations alive across direct policy publication."""

import asyncio
import copy
import time
import uuid
from typing import cast

import httpx

from miles.backends.core_utils import infra_timeouts
from miles.backends.core_utils.publication import policy_refresh
from miles.backends.core_utils.rollout import (
    partial_groups,
    pipeline_observer,
    prompt_preparation,
    refresh_routing,
    request_abort,
    rollout_errors,
    sibling_timing,
)
from miles.backends.core_utils.rollout.async_rollout import ManagedFullyAsyncRolloutFn
from miles.backends.core_utils.rollout.errors import GenerationRequestTimeout, ResponseLost, WorkerStatusTimeout
from miles.backends.core_utils.rollout.generation_admission import GenerationAdmission
from miles.rollout.base_types import GenerateFnOutput, RolloutFnEvalOutput
from miles.rollout.generate_hub.single_turn import generate as single_turn_generate
from miles.rollout.generate_utils.generate_endpoint_utils import (
    compute_prompt_ids_from_sample,
    compute_request_payload,
    update_sample_from_response,
)
from miles.rollout.inference_rollout.inference_rollout_eval import run_eval_datasets
from miles.rollout.inference_rollout.inference_rollout_train import get_worker_urls
from miles.utils import http_utils, logger_utils
from miles.utils.http_utils import post
from miles.utils.types import Sample

logger = logger_utils.setup_logger(__name__)


class RefreshingRolloutFn(ManagedFullyAsyncRolloutFn):
    """Engine publication preserves requests; lifecycle boundaries park generation.

    SGLang owns request retraction, state invalidation and continuation. Core's
    actor publishes while source weights are fixed and reopens engines only
    after every bucket and cache flush succeeds. No CPU snapshot is involved.
    """

    def __init__(self, input):
        super().__init__(input)
        self.state.generate_function = self._generate_response
        self._generation_admission = GenerationAdmission(
            self.args.sglang_server_concurrency * self.args.rollout_num_gpus // self.args.rollout_num_gpus_per_engine
        )
        self.state.generate_fn_semaphore = self._generation_admission
        self._refreshing = False
        self._boundary_capacity = None
        self._refresh_started = None
        # Clone during construction, before generation starts. The worker never
        # reads the original tokenizer while another path may be using it.
        self._prompt_preparer = prompt_preparation.PromptPreparer(lambda: copy.deepcopy(self.state.tokenizer))
        self._prepared_prompt_ids = {}
        # Opt-in partial groups: failed members by id(sample) until their group resolves.
        self._min_group_size = partial_groups.min_group_size(self.args)
        self._failed_members = {}
        self._partial_stats = None
        if self._min_group_size is not None:
            self._partial_stats = self._errors.partial = partial_groups.PartialGroupStats()
        request_abort.check_early_abort()
        self._request_aborter = request_abort.RequestAborter(
            lambda: get_worker_urls(self.args), api_key=getattr(self.args, "sglang_api_key", None)
        )

    async def dispose(self):
        try:
            await super().dispose()
        finally:
            await self._prompt_preparer.close()

    async def begin_refresh(self):
        # Compatibility for older Core drivers. New drivers publish without
        # producer round trips and explicitly abort on terminal failure.
        if self._refreshing or self._publication_paused or self._stopping or self._interrupted():
            raise RuntimeError("Cannot start policy refresh while paused, stopping, or recovering")
        self._refreshing = True
        self._refresh_started = time.monotonic()
        self._producer_resumed.clear()
        # Do not join/cancel active requests or requeue their prompts. The actor
        # pauses engines at the scheduler boundary after this acknowledgement.
        logger.info("Policy refresh admission closed: owned_groups=%d", len(self._producing_groups))

    async def end_refresh(self):
        if not self._refreshing or self._interrupted():
            raise RuntimeError("Cannot reopen policy refresh before successful publication")
        self._refreshing = False
        self._resume_if_buffer_allows()
        logger.info(
            "Policy refresh admission reopened: seconds=%.3f owned_groups=%d",
            time.monotonic() - cast(float, self._refresh_started),
            len(self._producing_groups),
        )

    async def _generate_group(self, prompt_group):
        if any(s.generate_function_path or s.response_length or s.multimodal_inputs for s in prompt_group):
            raise ValueError("Policy refresh supports fresh, single-turn text requests without custom generators")
        observed = getattr(self.args.olmo_core, "pipeline_observation_interval", 0) > 0
        records = sibling_timing.start_group(prompt_group) if observed else None
        outcome = "completed"
        failure = None
        try:
            if all(isinstance(sample.prompt, str) for sample in prompt_group):
                started = time.monotonic()
                prepared = await self._prompt_preparer.prepare(sample.prompt for sample in prompt_group)
                self._prepared_prompt_ids.update((id(sample), prepared[sample.prompt]) for sample in prompt_group)
                if records is not None:
                    for record in records:
                        record["prompt_preparation_seconds"] = time.monotonic() - started
            entry = await super()._generate_group(prompt_group)
            if getattr(self, "_partial_stats", None) is not None:
                entry.group = partial_groups.resolve(
                    entry.group, self._failed_members, min_size=self._min_group_size, stats=self._partial_stats
                )
            return entry
        except BaseException as error:
            failure = error
            outcome = type(error).__name__
            raise
        finally:
            for sample in prompt_group:
                self._prepared_prompt_ids.pop(id(sample), None)
                getattr(self, "_failed_members", {}).pop(id(sample), None)
            if records is not None:
                try:
                    await sibling_timing.write_group(self, records, outcome)
                except asyncio.CancelledError:
                    # A concurrent shutdown must not replace a serving failure
                    # with diagnostic-admission cancellation in retry accounting.
                    if failure is None:
                        raise

    async def _generate_response(self, input):
        sibling_timing.admitted(input.sample)
        outcome = "completed"
        try:
            return await self._generate_response_impl(input)
        except BaseException as error:
            outcome = type(error).__name__
            if getattr(self, "_partial_stats", None) is None or not partial_groups.droppable(error):
                raise
            # Siblings continue; _generate_group swaps this member for a masked
            # dummy, or requeues the group when too few members succeed.
            input.sample.status = Sample.Status.ABORTED
            self._failed_members[id(input.sample)] = error
            return GenerateFnOutput(samples=input.sample)
        finally:
            sibling_timing.finished(input.sample, outcome)

    async def _generate_response_impl(self, input):
        sample = input.sample
        prepared = getattr(self, "_prepared_prompt_ids", {}).get(id(sample))
        payload, halt = compute_request_payload(
            input.args,
            # Responses own their mutable token lists; the prepared prefix is
            # immutable. Unrendered/direct generation paths stay unchanged.
            input_ids=list(prepared) if prepared is not None else compute_prompt_ids_from_sample(input.state, sample),
            sampling_params=input.sampling_params,
        )
        if payload is None:
            raise ValueError(f"Policy refresh prompt has no response-token budget ({halt}); increase context length")
        payload["rid"] = uuid.uuid4().hex
        timing = sibling_timing.sample_record(sample)
        if timing is not None:
            timing["request_id"] = payload["rid"]
        # With the pinned Rust or MILES router the complete response metadata survives.
        # Do not retry a request in place. On recognized transport loss, the
        # producer discards the whole group and requeues its pristine prompts,
        # unless core.refresh_min_group_size lets the group keep the others.
        url = f"http://{input.args.sglang_router_ip}:{input.args.sglang_router_port}/generate"
        timeout = self.args.olmo_core.refresh_request_timeout
        started = time.monotonic()
        logger.info(
            "Policy refresh request submitted: request=%s group=%s sample=%s url=%s prompt_tokens=%d",
            payload["rid"],
            sample.group_index,
            sample.index,
            url,
            len(payload.get("input_ids", [])),
        )
        try:
            # Long generations are normal. Per-request 30s watchdog logs scale
            # with fleet concurrency and compete with response delivery. Keep
            # the deadline; driver/queue diagnostics report aggregate progress.
            # Keep MILES' parsed-response contract: distributed HTTP actors own
            # JSON decoding, routing-blob decoding and per-token logprob
            # compaction. Ray transports flat arrays; the producer retains
            # shape and policy-provenance checks without rebuilding one
            # Python list per generated token.
            # The deadline covers the request while it is outstanding at the
            # HTTP worker (router queue, generation, refresh pauses), not the
            # transfer of a finished response to this producer: when the
            # completed queue backs up, delivery can lag by many minutes.
            output = await post(
                url,
                payload,
                max_retries=1,
                headers=refresh_routing.request_headers(input.args, sample, payload["rid"]),
                decode_routed_experts=payload.get("return_routed_experts", False),
                compact_token_logprobs=True,
                timeout=infra_timeouts.seconds(timeout),
            )
            if timing is not None:
                timing["response_decoded_ready_unix"] = time.time()
        except asyncio.CancelledError:
            # A failed sibling or shutdown cancelled the await, not the engine request.
            self._abort_abandoned_request(payload["rid"])
            raise
        except httpx.HTTPError as error:
            logger.exception(
                "Policy refresh HTTP failure: request=%s group=%s sample=%s url=%s elapsed_seconds=%.3f detail=%s attempts=1 delivery=unknown; correlate request with router/engine logs. No HTTP-level retry; passing failure to the producer for bounded group recovery.",
                payload["rid"],
                sample.group_index,
                sample.index,
                url,
                time.monotonic() - started,
                rollout_errors.failure_description(error),
            )
            raise
        except http_utils.WorkerResponseLost as error:
            raise ResponseLost(
                f"Policy refresh request {payload['rid']}: {error}. The HTTP worker's delivery calls were "
                "saturated past the response grace; the prompt group is retried."
            ) from error
        except http_utils.WorkerStatusTimeout as error:
            self._abort_abandoned_request(payload["rid"])
            raise WorkerStatusTimeout(
                f"Policy refresh request {payload['rid']}: {error}. Check HTTP worker saturation "
                "(http_post_actors_per_node / concurrency) and worker health; this is not an engine "
                "generation timeout."
            ) from error
        except TimeoutError as error:
            # The deadline cancels the await; the engine would keep decoding to the end.
            self._abort_abandoned_request(payload["rid"])
            raise GenerationRequestTimeout(
                f"Policy refresh request {payload['rid']} exceeded core.refresh_request_timeout={timeout:g}s. "
                "This covers serving queue time, generation and refresh pauses, not delivery of a finished response. "
                "Check engine progress and "
                "admission pressure; increase the request timeout for deliberately long responses. "
                "core.engine_drain_timeout only controls eval/export/shutdown draining."
            ) from error
        sibling_timing.response_received(sample, payload["rid"], output.get("meta_info", {}))
        if output.get("meta_info", {}).get("finish_reason", {}).get("type") not in ("stop", "length"):
            raise RuntimeError("Policy refresh request did not finish; refusing a partial training sample")
        conversion_start = time.monotonic()
        await update_sample_from_response(input.args, sample, payload, output)
        record = policy_refresh.record_response(sample, output["meta_info"])
        if timing is not None:
            timing["sample_conversion_seconds"] = time.monotonic() - conversion_start
        logger.info(
            "Policy refresh response: request=%s tokens=%d spans=%s replay_version=%d",
            payload["rid"],
            sample.response_length,
            record["spans"],
            record["replay_version"],
        )
        return GenerateFnOutput(samples=sample)

    def _abort_abandoned_request(self, request_id):
        # Constructor-less test doubles call _generate_response_impl directly.
        aborter = getattr(self, "_request_aborter", None)
        if aborter is not None:
            aborter.abort(request_id)

    async def prepare_publication(self):
        """Park calls not yet admitted; finish only active generation for engine reuse."""
        if self._refreshing:
            raise RuntimeError("Policy refresh did not finish; engines must not be reused")
        self._producer_resumed.clear()
        self._publication_paused = True
        self._generation_admission.pause()
        if (pacer := getattr(self, "_jit_pacer", None)) is not None:
            pacer.on_pause()
        logger.info(
            "Generation admission paused: active=%d waiting=%d owned_groups=%d",
            self._generation_admission.active,
            self._generation_admission.waiting,
            len(self._producing_groups),
        )
        if self._output is not None and self._boundary_capacity is None:
            self._boundary_capacity = await self._output.reserve_drain_capacity(len(self._producing_groups))
        if self._worker is not None:
            await infra_timeouts.wait_for(
                self._wait_for_generation_idle(),
                self.args.olmo_core.engine_drain_timeout,
                operation="refresh generation drain",
            )
        await pipeline_observer.write_lifecycle(self, "generation_paused")
        return []

    async def _wait_for_generation_idle(self):
        idle = asyncio.create_task(self._generation_admission.wait_idle())
        try:
            while True:
                done, _ = await asyncio.wait(
                    {idle, cast(asyncio.Task, self._worker)}, timeout=30, return_when=asyncio.FIRST_COMPLETED
                )
                if self._worker in done:
                    self._worker.result()
                    raise RuntimeError("Async producer exited while waiting for generation to pause")
                if idle in done:
                    return
                logger.info(
                    "Waiting for active generation: active=%d parked=%d",
                    self._generation_admission.active,
                    self._generation_admission.waiting,
                )
        finally:
            idle.cancel()
            await asyncio.gather(idle, return_exceptions=True)

    async def finish_publication(self):
        if self._refreshing or self._stopping or self._interrupted():
            raise RuntimeError("Cannot resume generation before successful publication")
        if self._worker is not None and self._worker.done():
            self._worker.result()
            raise RuntimeError("Async producer exited while generation was paused")
        if self._boundary_capacity is not None:
            await self._output.restore_capacity(self._boundary_capacity)
            self._boundary_capacity = None
        self._publication_paused = False
        self._generation_admission.resume()
        self._resume_if_buffer_allows()
        await pipeline_observer.write_lifecycle(self, "generation_resumed")

    def _resume_if_buffer_allows(self):
        if self._publication_paused or self._refreshing or self._stopping:
            return
        delegate = self._output._delegate if self._output is not None else None
        if delegate is None or len(delegate._buffer) <= delegate._capacity:
            self._producer_resumed.set()

    async def _next_group(self, current_version, trainer_model_id=None):
        # Discarding an over-age completion also frees capacity, so poll while
        # the delegate waits for a replacement after a lifecycle drain.
        pending = asyncio.create_task(super()._next_group(current_version, trainer_model_id=trainer_model_id))
        try:
            while not pending.done():
                self._resume_if_buffer_allows()
                await asyncio.wait({pending}, timeout=0.25)
            result = pending.result()
            self._resume_if_buffer_allows()
            return result
        finally:
            if not pending.done():
                pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)

    async def _call_eval(self, input):
        await self.prepare_publication()
        # Queued training tasks retain their own generator/state. Evaluation
        # gets independent admission while the training gate remains closed.
        state = copy.copy(self.state)
        state.generate_function = single_turn_generate
        state.generate_fn_semaphore = GenerationAdmission(self._generation_admission.capacity)
        try:
            results = await run_eval_datasets(state, self._eval_prompt_dataset_cache)
        except BaseException:
            # The pinned evaluator spawns child tasks. Retire its generation and
            # reward callers before driver teardown; never reopen training here.
            await state.generate_fn_semaphore.abort()
            raise
        await self.finish_publication()
        return RolloutFnEvalOutput(data=results)

    async def shutdown(self, *, abort=False):
        if self._shutdown_complete:
            return
        quiesced = False
        try:
            await pipeline_observer.write_lifecycle(self, "shutdown_start")
            if not abort:
                await self.prepare_publication()
                quiesced = True
        finally:
            # On failed publication, cancel HTTP ownership without reopening any
            # engine. Driver teardown terminates servers after transport cleanup.
            self._stopping = True
            self._publication_paused = True
            self._producer_resumed.clear()
            self._generation_admission.pause()
            self._stop_requested.set()
            if self._worker is not None:
                self._worker.cancel()
                await asyncio.gather(self._worker, return_exceptions=True)
            # Cancelling the producer queues aborts; send them before engine teardown.
            aborter = getattr(self, "_request_aborter", None)
            if aborter is not None:
                await aborter.close()
            self._shutdown_complete = True
            outcome = "shutdown_aborted" if abort else "shutdown_complete" if quiesced else "shutdown_incomplete"
            await pipeline_observer.write_lifecycle(self, outcome)
