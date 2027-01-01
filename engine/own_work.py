"""What a finder session that does not see earlier work is shown of the ledger: only its own.

Whether a session is one is decided when it starts (engine/agents/fresh_eyes.py) and stands in its run record under
`fresh_eyes`. The tools of such a run read the ledger through `OwnWork`. The engine still compares every signal with
the whole ledger, for the card. What the session is told of that comparison, which is how the signal compares with its own
earlier ones, is kept beside it under `told`, on the test's line in the trial log and on the card.
"""
from __future__ import annotations

from collections.abc import Mapping

from .ledger import Ledger, LedgerError, _run_of_trial

# what a finder's tools write, and code by its content hash. Anything else that is not below is refused, so that a
# tool which comes to read more of the ledger fails here and does not show it
PASSED_ON = ("append_trial", "write_run", "write_signal", "write_stock_signal", "write_nothing_found", "write_tool_request", "read_code")
OWNERS_ONLY = ("fresh_eyes", "told", "web", "features")      # on a card, never in a reply


def sees_record(run: Mapping) -> bool:
    """Whether a run sees earlier work. Every run does whose record says nothing of it."""
    return (run.get("fresh_eyes") or {}).get("sees_record", True)


def as_told(record: dict) -> dict:
    """A test or a card as its session was told of it: compared with that session's own signals alone. Any other
    session was told what the record says."""
    told = dict(record.get("told") or {})
    out = {k: v for k, v in record.items() if k not in OWNERS_ONLY}
    if "registered" in told:
        out["measurements"] = {**out["measurements"], "registered": told.pop("registered")}
    return {**out, **told}


def copied_unseen(card: Mapping) -> str | None:
    """The signal of another session that this card repeats without its own session having seen it, or None. Such a
    card is for the owner: no developer is offered it beside the signal it repeats."""
    if "told" not in card or card.get("duplicate_of") == card["told"]["duplicate_of"]:
        return None
    return card["duplicate_of"]


class OwnWork:
    """The ledger of one run, as far as that run made it."""

    def __init__(self, ledger: Ledger, run_id: str):
        self._ledger, self._run_id = ledger, run_id

    def __getattr__(self, name: str):
        if name not in PASSED_ON:
            raise AttributeError(f"a session that does not see earlier work has no {name!r} of the ledger")
        return getattr(self._ledger, name)

    def _own(self, records: list[dict]) -> list[dict]:
        return [r for r in records if r.get("run") == self._run_id]

    def _is_own(self, run_id: str) -> None:
        if run_id != self._run_id:
            raise LedgerError(f"no such run: {run_id}")

    # ----- its own signals, reports and calls -----

    def signals(self) -> list[dict]:
        return [as_told(card) for card in self._own(self._ledger.signals())]

    def read_signal(self, signal_id: str) -> dict:
        card = self._ledger.read_signal(signal_id)
        if card.get("run") != self._run_id:
            raise LedgerError(f"no such signal: {signal_id}")
        return as_told(card)

    def stock_signals(self) -> list[dict]:
        return [as_told(card) for card in self._own(self._ledger.stock_signals())]

    def _registered_here(self, signal_id: str) -> None:
        if signal_id not in {card["signal_id"] for card in (*self.signals(), *self.stock_signals())}:
            raise LedgerError(f"no such signal: {signal_id}")

    def trials_behind_signal(self, signal_id: str) -> dict:
        self._registered_here(signal_id)
        return self._ledger.trials_behind_signal(signal_id)

    def add_correction(self, signal_id: str, text: str, most: int) -> int | None:
        self._registered_here(signal_id)
        return self._ledger.add_correction(signal_id, text, most)

    def nothing_found(self) -> list[dict]:
        return self._own(self._ledger.nothing_found())

    def strategies(self) -> list[dict]:
        return self._own(self._ledger.strategies())

    def declines(self) -> list[dict]:
        return self._own(self._ledger.declines())

    def read_run(self, run_id: str) -> dict:
        self._is_own(run_id)
        return self._ledger.read_run(run_id)

    def run_totals(self, run_id: str) -> dict:
        self._is_own(run_id)
        return self._ledger.run_totals(run_id)

    def trials(self, run_id: str) -> list[dict]:
        self._is_own(run_id)
        return self._ledger.trials(run_id)

    def find_trial(self, trial_id: str) -> dict | None:
        return self._ledger.find_trial(trial_id) if _run_of_trial(trial_id) == self._run_id else None
