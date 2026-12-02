"""Token-budget never_give_up: unsolved groups continue their cut-off responses under policy refresh."""

import asyncio
from argparse import Namespace
from types import SimpleNamespace

import pytest

from miles.backends.core_utils.publication import policy_refresh
from miles.backends.core_utils.rollout import refreshing_rollout
from miles.backends.core_utils.rollout.async_buffer import RefreshPolicyDataBuffer
from miles.rollout.base_types import GenerateFnInput
from miles.rollout.data_source import RolloutDataSourceWithBuffer
from miles.rollout.filter_hub.base_types import FilterOutput
from miles.rollout.fully_async_data_buffer import DataBufferConstructorInput, DataBufferInput
from miles.rollout.generate_utils.generate_endpoint_utils import apply_sample_max_response_len
from miles.rollout.never_give_up_tokens import TOKEN_ROUNDS_KEY, TokenNeverGiveUp, is_continuation
from miles.rollout.unused_samples import make_unused_samples_handler
from miles.utils import arguments
from miles.utils.types import Sample

N = 4
PER_ROUND = 3
MAX_LEN = 9
PROMPT = [1, 2]
DONE, CUT = Sample.Status.COMPLETED, Sample.Status.TRUNCATED


def nonzero_std(_args, group, **_kwargs):
    keep = len({sample.reward for sample in group}) > 1
    return FilterOutput(keep=keep, reason=None if keep else "zero_std")


def make_args(**overrides):
    defaults = dict(
        rollout_global_dataset=False,
        rollout_batch_size=2,
        n_samples_per_prompt=N,
        global_batch_size=2 * N,
        buffer_filter_path=None,
        rollout_seed=0,
        reward_key=None,
        async_unused_samples_handler="never_give_up",
        ngu_budget_unit="tokens",
        ngu_response_len_per_round=PER_ROUND,
        ngu_requeue_probability=None,
        ngu_max_budget=None,
        ngu_solved_reward=1.0,
        rollout_max_response_len=MAX_LEN,
        dynamic_sampling_filter_path=f"{__name__}.nonzero_std",
        async_data_buffer_capacity_factor=2,
        max_weight_staleness=4,
        olmo_core=Namespace(publication_mode="refresh"),
    )
    return Namespace(**{**defaults, **overrides})


def setup(**overrides):
    args = make_args(**overrides)
    source = RolloutDataSourceWithBuffer(args)
    handler = make_unused_samples_handler(args, source)
    buffer = RefreshPolicyDataBuffer(DataBufferConstructorInput(args=args, unused_handler_fn=handler))
    return source, handler, buffer


def respond(sample, *, length, version, status, reward=0.0):
    """Generate ``length`` more response tokens at ``version``, as the refresh generator records them."""
    prefix = policy_refresh.response_prefix(sample)
    if not sample.tokens:
        sample.tokens = list(PROMPT)
    start = sample.response_length
    new = [100 + sample.index * 10 + start + i for i in range(length)]
    sample.tokens = sample.tokens + new
    sample.response += "x" * length
    sample.response_length += length
    sample.rollout_log_probs = (sample.rollout_log_probs or []) + [-0.5] * length
    sample.status, sample.reward = status, reward
    policy_refresh.record_response(
        sample,
        dict(
            weight_version=str(version),
            weight_versions=[dict(version=version, start=0, end=length)],
            output_token_logprobs=[[-0.5, token] for token in new],
        ),
        prefix=prefix,
    )
    return sample


def first_round(handler, specs, *, version=1):
    group = [Sample(group_index=7, index=i, prompt="prompt") for i in range(N)]
    handler.prepare_group(group)
    for sample, (length, status, reward) in zip(group, specs, strict=True):
        respond(sample, length=length, version=version, status=status, reward=reward)
    return group


def provenance(group):
    return policy_refresh.validate_batch(
        dict(
            metadata=[s.train_metadata for s in group],
            response_lengths=[s.response_length for s in group],
            weight_versions=[s.weight_versions for s in group],
        )
    )


def test_handler_is_selected_by_the_budget_unit():
    source = RolloutDataSourceWithBuffer(make_args())
    assert isinstance(make_unused_samples_handler(make_args(), source), TokenNeverGiveUp)
    assert not isinstance(make_unused_samples_handler(make_args(ngu_budget_unit="samples"), source), TokenNeverGiveUp)


def test_barrier_publication_is_rejected():
    source = RolloutDataSourceWithBuffer(make_args())
    with pytest.raises(ValueError, match="refresh"):
        TokenNeverGiveUp(make_args(olmo_core=Namespace(publication_mode="barrier")), data_source=source)


def test_fresh_round_is_capped_and_a_continuation_keeps_its_caps():
    _, handler, _ = setup()
    fresh = [Sample(index=i, prompt="p", metadata={TOKEN_ROUNDS_KEY: 2}) for i in range(N)]
    handler.prepare_group(fresh)
    assert [s.max_response_len for s in fresh] == [PER_ROUND] * N
    assert not is_continuation(fresh)

    resumed = Sample(
        index=0, prompt="p", response_length=PER_ROUND, max_response_len=6, metadata={TOKEN_ROUNDS_KEY: 1}
    )
    handler.prepare_group([resumed])
    assert resumed.max_response_len == 6 and resumed.metadata[TOKEN_ROUNDS_KEY] == 1


def test_unsolved_group_continues_only_its_cut_off_responses_and_trains_whole():
    async def run():
        source, handler, buffer = setup()
        group = first_round(handler, [(2, DONE, 0.0), (PER_ROUND, CUT, 0.0), (1, DONE, 0.0), (PER_ROUND, CUT, 0.0)])
        assert await buffer.put(DataBufferInput(prompt_group=group, group=group)) is False

        [continuation] = source.get_samples(1)
        assert is_continuation(continuation) and len(continuation) == N
        for i in (0, 2):  # finished: resubmitted untouched, so generation skips them
            assert continuation[i].status == DONE and continuation[i].reward == 0.0
        for i in (1, 3):  # cut off: resumable with the next round's budget
            sample = continuation[i]
            assert sample.status == Sample.Status.ABORTED and sample.reward is None
            assert sample.max_response_len == 2 * PER_ROUND and sample.metadata[TOKEN_ROUNDS_KEY] == 1
        assert group[1].status == CUT  # the filtered round itself is not edited

        handler.prepare_group(continuation)
        assert continuation[1].max_response_len == 2 * PER_ROUND
        respond(continuation[1], length=2, version=3, status=DONE, reward=1.0)
        respond(continuation[3], length=PER_ROUND, version=3, status=CUT)
        assert await buffer.put(DataBufferInput(prompt_group=continuation, group=continuation)) is True
        entry = await buffer.get(current_version=4)
        return entry.group, handler.collect_metrics()

    group, metrics = asyncio.run(run())
    assert len(group) == N  # no merged attempts: a fixed global batch size holds
    spans = provenance(group)
    assert spans[1] == [dict(version=1, start=0, end=PER_ROUND), dict(version=3, start=PER_ROUND, end=PER_ROUND + 2)]
    assert group[1].response_length == PER_ROUND + 2 and len(group[1].rollout_log_probs) == PER_ROUND + 2
    assert spans[0] == [dict(version=1, start=0, end=2)]
    assert metrics["rollout/ngu_tokens/continued_groups"] == 1
    assert metrics["rollout/ngu_tokens/continued_responses"] == 2
    assert metrics["rollout/ngu_tokens/kept_continued_groups"] == 1


@pytest.mark.parametrize(
    "specs,metric",
    [
        ([(1, DONE, 1.0)] * N, "solved_filtered_groups"),
        ([(1, DONE, 0.0)] * N, "finished_filtered_groups"),
    ],
)
def test_solved_or_finished_groups_are_dropped(specs, metric):
    async def run():
        source, handler, buffer = setup()
        group = first_round(handler, specs)
        assert await buffer.put(DataBufferInput(prompt_group=group, group=group)) is False
        assert not source.buffer
        return handler.collect_metrics()

    assert asyncio.run(run())[f"rollout/ngu_tokens/{metric}"] == 1


def test_responses_at_the_total_budget_are_exhausted():
    _, handler, _ = setup()
    group = [
        Sample(index=i, prompt="p", response_length=MAX_LEN, status=CUT, reward=0.0, tokens=[1] * (MAX_LEN + 1))
        for i in range(N)
    ]
    source = handler._data_source
    handler(group, group=group, reason="zero_std")
    assert not source.buffer
    assert handler.collect_metrics()["rollout/ngu_tokens/exhausted_groups"] == 1


def test_a_continuation_never_exceeds_the_total_budget():
    _, handler, _ = setup(ngu_response_len_per_round=4, rollout_max_response_len=6)
    group = [Sample(index=i, prompt="p", response_length=4, status=CUT, reward=0.0) for i in range(N)]
    handler(group, group=group, reason="zero_std")
    [continuation] = handler._data_source.buffer
    assert [s.max_response_len for s in continuation] == [6] * N


@pytest.mark.parametrize("reason", ["group_has_aborted", "stale"])
def test_failed_rounds_restart_from_scratch(reason):
    _, handler, _ = setup()
    group = first_round(handler, [(PER_ROUND, CUT, 0.0)] * N)
    group[0].metadata[TOKEN_ROUNDS_KEY] = 1
    handler(group, group=group, reason=reason)
    [restart] = handler._data_source.buffer
    assert all(s.response_length == 0 and not s.tokens and TOKEN_ROUNDS_KEY not in s.metadata for s in restart)
    assert group[0].response_length == PER_ROUND
    assert handler.collect_metrics()["rollout/ngu_tokens/restarted_groups"] == 1


def test_refresh_generator_resumes_a_cut_off_response(monkeypatch):
    requests = []

    async def fake_post(url, payload, **_kwargs):
        requests.append(payload)
        new = [500, 501]
        return dict(
            text="yy",
            meta_info=dict(
                finish_reason=dict(type="stop"),
                weight_version="5",
                weight_versions=[dict(version=5, start=0, end=2)],
                output_token_logprobs=[[-0.25, token] for token in new],
            ),
        )

    monkeypatch.setattr(refreshing_rollout, "post", fake_post)
    monkeypatch.setattr(refreshing_rollout.refresh_routing, "request_headers", lambda *a: {})
    args = SimpleNamespace(
        olmo_core=SimpleNamespace(refresh_request_timeout=30),
        sglang_router_ip="127.0.0.1",
        sglang_router_port=1,
        rollout_max_response_len=MAX_LEN,
        rollout_max_context_len=None,
        use_sampling_support_replay=False,
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        rollout_top_logprobs_num=0,
        sglang_speculative_algorithm=None,
    )
    sample = Sample(index=0, group_index=7, prompt="prompt")
    respond(sample, length=PER_ROUND, version=2, status=CUT)
    tokens_before = list(sample.tokens)
    sample.status, sample.max_response_len = Sample.Status.ABORTED, 2 * PER_ROUND
    sampling_params = apply_sample_max_response_len({"max_new_tokens": MAX_LEN}, sample)

    async def generate():
        return await refreshing_rollout.RefreshingRolloutFn._generate_response_impl(
            SimpleNamespace(args=args), GenerateFnInput(SimpleNamespace(args=args), sample, sampling_params, False)
        )

    asyncio.run(generate())
    [payload] = requests
    assert payload["input_ids"] == tokens_before
    assert payload["sampling_params"]["max_new_tokens"] == PER_ROUND
    assert sample.tokens == tokens_before + [500, 501] and sample.status == DONE
    assert sample.rollout_log_probs == [-0.5] * PER_ROUND + [-0.25] * 2
    assert provenance([sample]) == [
        [dict(version=2, start=0, end=PER_ROUND), dict(version=5, start=PER_ROUND, end=PER_ROUND + 2)]
    ]


def test_sample_max_response_len_only_lowers_the_run_budget():
    sample = Sample(index=0, max_response_len=4)
    params = {"max_new_tokens": 8, "temperature": 1.0}
    assert apply_sample_max_response_len(params, sample) == {"max_new_tokens": 4, "temperature": 1.0}
    assert params["max_new_tokens"] == 8
    assert apply_sample_max_response_len(params, Sample(index=0)) is params
    with pytest.raises(ValueError):
        apply_sample_max_response_len(params, Sample(index=0, max_response_len=9))


def validate(**overrides):
    defaults = dict(
        fully_async=True,
        partial_rollout=False,
        custom_async_data_buffer_path=arguments._CORE_REFRESH_DATA_BUFFER_PATH,
        custom_async_data_buffer_path_per_model=None,
        custom_generate_function_path=None,
        train_backend="olmo_core",
        use_dynamic_global_batch_size=False,
    )
    arguments._validate_never_give_up_args(make_args(**{**defaults, **overrides}))


def test_token_budget_args():
    validate()
    with pytest.raises(AssertionError, match="refresh"):
        validate(
            custom_async_data_buffer_path=arguments._CORE_HOMOGENEOUS_DATA_BUFFER_PATH,
            olmo_core=Namespace(publication_mode="barrier"),
        )
    with pytest.raises(AssertionError, match="ngu-response-len-per-round"):
        validate(ngu_response_len_per_round=MAX_LEN)
    with pytest.raises(AssertionError, match="count attempts"):
        validate(ngu_max_budget=2)
    with pytest.raises(AssertionError, match="needs --ngu-budget-unit tokens"):
        validate(ngu_budget_unit="samples")
