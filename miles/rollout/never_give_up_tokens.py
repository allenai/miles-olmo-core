"""Never Give Up on a token budget: continue an unsolved group's cut-off responses instead of resampling.

Selected with ``--async-unused-samples-handler never_give_up --ngu-budget-unit tokens`` under
``--fully-async``. Sample-budget NGU (:mod:`miles.rollout.never_give_up`) answers an unsolved prompt
with another attempt of fresh responses; here the budget is response tokens. Every group starts with
each response capped at ``--ngu-response-len-per-round`` tokens. When the dynamic sampling filter
rejects a group and no response is correct, its responses that ran out of tokens continue from where
they stopped, another ``--ngu-response-len-per-round`` tokens each, up to
``--rollout-max-response-len``. Responses that finished keep their text and reward, so the group is
resubmitted as is and only the cut-off responses generate. A group that solves the prompt, or whose
responses all finished or used the whole budget, is dropped as plain dynamic sampling drops it.

A continued response is the same trajectory, sampled in two or more calls, so the group still holds
``--n-samples-per-prompt`` samples and trains as an ordinary GRPO group. Every collection therefore
holds exactly ``rollout_batch_size * n_samples_per_prompt`` completions: token NGU needs neither
``--use-dynamic-global-batch-size`` nor the budget trim of ``rollout_budget.py``. Only the token
count of a step varies, which the trainer's token-normalized loss already absorbs.

A continued response's tokens may come from several weight versions; staleness counts from the
oldest, as for any response. Under the Core trainer that needs ``publication_mode=refresh``, whose
buffer accepts per-token policy spans. A round that fails (aborted or stale) restarts from scratch,
as under ``retry``.
"""

import copy
from collections import Counter

from miles.rollout.filter_hub.base_types import UnusedSamplesHandler
from miles.rollout.filter_hub.common_filters import FilterReason
from miles.utils.types import Sample

# Number of continuations a response has had, on ``Sample.metadata``.
TOKEN_ROUNDS_KEY = "ngu_token_rounds"

_RESTARTED = (FilterReason.aborted, FilterReason.stale)


def is_continuation(group: list[Sample]) -> bool:
    """Whether ``group`` is a token-NGU continuation: some of its responses resume, the rest are done."""
    return any(sample.metadata.get(TOKEN_ROUNDS_KEY, 0) > 0 for sample in group)


def pristine_prompt_group(group: list[Sample]) -> list[Sample]:
    """A copy of ``group`` with every generated output dropped, so the prompt regenerates from scratch."""
    pristine = copy.deepcopy(group)
    for sample in pristine:
        if sample.response_length or sample.tokens or TOKEN_ROUNDS_KEY in sample.metadata:
            sample.reset_for_retry()
            sample.metadata.pop(TOKEN_ROUNDS_KEY, None)
    return pristine


class TokenNeverGiveUp(UnusedSamplesHandler):
    """The ``never_give_up`` unused-samples handler with ``--ngu-budget-unit tokens``."""

    def __init__(self, args, *, data_source):
        mode = getattr(getattr(args, "olmo_core", None), "publication_mode", None)
        if mode not in (None, "refresh"):
            raise ValueError(f"never_give_up with --ngu-budget-unit tokens needs refresh publication, not {mode}")
        self._args = args
        self._data_source = data_source
        self._per_round = args.ngu_response_len_per_round
        self._max_len = args.rollout_max_response_len
        self._metrics = Counter()

    def prepare_group(self, group: list[Sample]) -> None:
        """A fresh round stops its responses at the per-round budget; a continuation keeps its own caps."""
        for sample in group:
            if sample.response_length == 0:
                sample.max_response_len = self._per_round
                sample.metadata.pop(TOKEN_ROUNDS_KEY, None)

    def __call__(self, prompt_group: list[Sample], *, group: list[Sample], reason: str | None) -> None:
        if reason == FilterReason.kept:
            self._metrics["kept_groups"] += 1
            self._metrics["kept_continued_groups"] += is_continuation(group)
        elif reason in _RESTARTED:
            # Nothing trains from a failed round; its prompt regenerates from scratch, as under retry.
            self._metrics["restarted_groups"] += 1
            self._data_source.add_samples([pristine_prompt_group(prompt_group)])
        elif reason == FilterReason.missing_reward:
            self._metrics["missing_reward_groups"] += 1
        else:
            self._continue_or_drop(group)

    def collect_metrics(self) -> dict[str, float]:
        counts, self._metrics = self._metrics, Counter()
        names = (
            "kept_groups",
            "kept_continued_groups",
            "continued_groups",
            "continued_responses",
            "solved_filtered_groups",
            "exhausted_groups",
            "finished_filtered_groups",
            "restarted_groups",
            "missing_reward_groups",
        )
        metrics: dict[str, float] = {name: counts[name] for name in names}
        metrics["continued_responses_per_group"] = counts["continued_responses"] / max(1, counts["continued_groups"])
        metrics["kept_continued_fraction"] = counts["kept_continued_groups"] / max(1, counts["kept_groups"])
        return {f"rollout/ngu_tokens/{name}": value for name, value in metrics.items()}

    def _continue_or_drop(self, group: list[Sample]) -> None:
        if max(sample.get_reward_value(self._args) for sample in group) >= self._args.ngu_solved_reward:
            self._metrics["solved_filtered_groups"] += 1
            return
        cut_off = [i for i, sample in enumerate(group) if self._can_continue(sample)]
        if not cut_off:
            truncated = any(sample.status == Sample.Status.TRUNCATED for sample in group)
            self._metrics["exhausted_groups" if truncated else "finished_filtered_groups"] += 1
            return
        self._metrics["continued_groups"] += 1
        self._metrics["continued_responses"] += len(cut_off)
        self._data_source.add_samples([continuation(group, cut_off, per_round=self._per_round, max_len=self._max_len)])

    def _can_continue(self, sample: Sample) -> bool:
        return sample.status == Sample.Status.TRUNCATED and sample.response_length < self._max_len


def continuation(group: list[Sample], cut_off: list[int], *, per_round: int, max_len: int) -> list[Sample]:
    """A copy of ``group`` whose ``cut_off`` responses resume, ``per_round`` more tokens each."""
    group = copy.deepcopy(group)
    for i in cut_off:
        sample = group[i]
        sample.status = Sample.Status.ABORTED  # resumable: generation continues from sample.tokens
        sample.reward = None
        sample.max_response_len = min(sample.response_length + per_round, max_len)
        sample.metadata[TOKEN_ROUNDS_KEY] = sample.metadata.get(TOKEN_ROUNDS_KEY, 0) + 1
    return group
