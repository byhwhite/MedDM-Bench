"""Bounded retry for sends the gateway refused to admit.

Two things can happen to a send, and they are not the same thing:

============================  ==================  ==========================================
What happened                 Reached the model?  What the caller must do
============================  ==================  ==========================================
429, 5xx, transport failure   Provably not        Send again under backoff, and write **no
                                                  attempt row** -- the ordinal stays
                                                  recoverable for a later run
any response at all           Yes                 Write the attempt row, and never send this
(2xx, a 4xx refusal, an                           ordinal again
undecodable body)
============================  ==================  ==========================================

"Provably not" is what makes re-sending the same frozen bytes safe rather than a second
draw: no answer was produced, so no answer is being selected among. The judgement is read
off ``ProviderError.retryable`` -- set in exactly one place, the transport, which is the
only layer that knows -- and is never re-derived here from a status code.

Both runners call ``post_json`` with ``max_attempts=1``, so one call is exactly one send
and this module owns the decision to send again. That keeps a single auditable place where
a request can leave twice, instead of two nested retry loops that multiply.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import random
import threading
import time
from typing import Any, Callable

from .providers.http import ProviderError

# A module constant rather than ``Admission.max_sends``: on a slots dataclass the class
# attribute is the slot descriptor, so reading the default off the class gives the
# descriptor instead of the number.
ADMISSION_MAX_SENDS = 6


@dataclass(frozen=True, slots=True)
class Admission:
    """How hard to try before giving an ordinal back to a later run.

    Deliberately not ``providers.http.RetryPolicy``: that policy governs one ``post_json``
    call, this one governs the runner's decision to issue another. Keeping them apart is
    what makes ``max_attempts=1`` meaningful all the way down.
    """

    max_sends: int = ADMISSION_MAX_SENDS
    base_delay: float = 2.0
    max_delay: float = 60.0
    jitter: float = 0.5

    def __post_init__(self) -> None:
        if self.max_sends < 1:
            raise ValueError("max_sends must be positive")


class GatewayThrottle:
    """Cooldown shared by every worker in a run.

    A 429 is a statement about the account, not about one request, so a per-worker backoff
    would leave the other workers hammering the same limit. Penalties are published to a
    shared deadline that every worker waits on, and the streak resets as soon as any
    request is admitted.
    """

    def __init__(self, policy: Admission, *, sleep=time.sleep, clock=time.monotonic,
                 random_value=random.random) -> None:
        self._policy = policy
        self._sleep = sleep
        self._clock = clock
        self._random = random_value
        self._lock = threading.Lock()
        self._until = 0.0
        self._streak = 0

    def wait(self) -> None:
        while True:
            with self._lock:
                delay = self._until - self._clock()
            if delay <= 0:
                return
            self._sleep(min(delay, 1.0))

    def penalise(self) -> float:
        with self._lock:
            self._streak += 1
            delay = min(self._policy.max_delay,
                        self._policy.base_delay * (2 ** (self._streak - 1)))
            delay += self._policy.jitter * self._random()
            self._until = max(self._until, self._clock() + delay)
            return delay

    def relax(self) -> None:
        with self._lock:
            self._streak = 0

    @property
    def max_delay(self) -> float:
        return self._policy.max_delay


@dataclass(frozen=True, slots=True)
class Received:
    """A response that reached the model, in whatever shape it came back.

    ``state`` is ``done`` when an answer was extracted and ``provider_error`` when the body
    arrived but could not be used. Both are observations of a model that ran, so both spend
    the ordinal.
    """

    state: str
    receipt: dict[str, Any] | None
    error_code: str | None = None

    def __post_init__(self) -> None:
        if self.state not in ("done", "provider_error"):
            raise ValueError(f"Received.state must be done|provider_error, got {self.state!r}")


@dataclass(slots=True)
class SendOutcome:
    """Result of one ordinal's sends, ready to be committed by the caller."""

    ordinal: int
    state: str                      # done | provider_error | http_error | not_admitted
    http_status: int | None = None
    error_code: str | None = None
    receipt: dict[str, Any] | None = None
    sends: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def admitted(self) -> bool:
        """True once any send reached the model, so the ordinal is spent either way."""
        return self.state != "not_admitted"


def admission_event(ordinal: int, item_id: str, index: int, status: int | None,
                    code: str | None, retryable: bool, waited: float,
                    outcome: str) -> dict[str, Any]:
    """One row for the ``admissions`` audit table: a send, and what became of it."""
    return {"ordinal": ordinal, "item_id": item_id, "send_index": index, "http_status": status,
            "error_code": code, "retryable": retryable, "waited": waited, "outcome": outcome}


def attempt_ordinal(*, ordinal: int, item_id: str, send: Callable[[], Received],
                    policy: Admission, throttle: GatewayThrottle) -> SendOutcome:
    """Send one frozen request until the model answers it or the send budget runs out.

    ``send`` performs exactly one send: it returns a :class:`Received` when a response came
    back, and raises ``ProviderError`` when none did. Returns state ``not_admitted`` when
    every send was refused before the model ran -- the caller must then write **no attempt
    row**, so the ordinal stays recoverable and a later run sends the identical bytes.
    """
    outcome = SendOutcome(ordinal=ordinal, state="not_admitted")
    for index in range(1, policy.max_sends + 1):
        outcome.sends = index
        throttle.wait()
        try:
            received = send()
        except ProviderError as exc:
            if not exc.retryable:
                # A response came back -- a deterministic refusal, or a body we could not
                # decode. That is an observation, so it is committed as this ordinal's one
                # attempt and never re-sent.
                outcome.state = "http_error" if exc.status_code is not None else "provider_error"
                outcome.http_status, outcome.error_code = exc.status_code, exc.error_code
                outcome.events.append(admission_event(ordinal, item_id, index, exc.status_code,
                                                      exc.error_code, False, 0.0, "refused"))
                return outcome
            exhausted = index >= policy.max_sends
            waited = 0.0 if exhausted else throttle.penalise()
            outcome.events.append(admission_event(ordinal, item_id, index, exc.status_code,
                                                  exc.error_code, True, waited,
                                                  "exhausted" if exhausted else "retried"))
            if exhausted:
                return outcome
            continue
        throttle.relax()
        outcome.state = received.state
        outcome.error_code = received.error_code
        outcome.receipt = received.receipt
        outcome.events.append(admission_event(ordinal, item_id, index, None, None, False,
                                              0.0, "answered"))
        return outcome
    return outcome
