"""Generation lifecycle errors shared by Core rollout workers."""

# Application providers supported by the finite-drain and training-feedback protocol.
FINITE_POOL_PROVIDERS = ("pools",)
# Drop handlers notify feedback providers before retiring recovery ownership.
EXPLICIT_DISCARD_FEEDBACK = True


class GenerationInterrupted(RuntimeError):
    """A producer must quiesce before resuming under a new policy."""


class GenerationRequestTimeout(TimeoutError):
    """One generation exceeded its deadline; its entire prompt group can retry."""


class WorkerStatusTimeout(GenerationRequestTimeout):
    """The distributed HTTP worker never reported a status (no actor slot, or lost);
    retried like a generation timeout but diagnosed separately."""


class PromptPoolExhausted(RuntimeError):
    """All finite prompt pools are drained; no complete training batch remains."""


class ResponseLost(GenerationRequestTimeout):
    """The distributed HTTP worker finished a generation but no longer held its response
    when the producer took it; retried like a generation timeout, diagnosed separately."""
