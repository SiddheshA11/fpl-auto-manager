"""
A pinned chip schedule overrides the planner.

On 19 Dec 2026 three first-half chips had four gameweeks left. The planner,
valuing each week against its own window, wanted Free Hit in GW16 for +1.9
xP; a joint allocation across GW16-19 put Triple Captain in GW16, Free Hit
in GW18 and Bench Boost in GW19, +25.4 xP in all. FPL_CHIP_SCHEDULE pins
such a plan so the bot cannot improvise around it.
"""
from __future__ import annotations

import sys

import pytest

import chips
import manager
from test_pipeline import StubClient, _snapshot
from test_recovery_paths import _squad_and_costs

PLANNER = chips.ChipDecision("freehit", 1.9, "best gameweek in the window")
ALL = {"freehit", "bboost", "3xc"}


# ------------------------------------------------------------------ parsing

def test_a_schedule_parses():
    assert chips.parse_schedule("17:none, 18:freehit,19:BBOOST") == {
        17: None, 18: "freehit", 19: "bboost"}
    assert chips.parse_schedule("") == {}


@pytest.mark.parametrize("bad", ["18freehit", "x:bboost", "18:benchboost",
                                 "18:freehit,18:bboost", "18:freehit,19:freehit"])
def test_anything_unreadable_is_refused(bad):
    with pytest.raises(ValueError):
        chips.parse_schedule(bad)


# ---------------------------------------------------------------- applying

def test_a_pinned_week_plays_the_pinned_chip():
    d = chips.apply_schedule(PLANNER, 19, {18: "freehit", 19: "bboost"}, ALL)
    assert d.chip == "bboost"


def test_a_pinned_none_overrides_the_planner():
    """GW17: no chip, whatever the planner thinks."""
    d = chips.apply_schedule(PLANNER, 17, {17: None, 18: "freehit"}, ALL)
    assert d.chip is None


def test_an_unnamed_week_inside_the_schedule_plays_nothing():
    d = chips.apply_schedule(PLANNER, 17, {18: "freehit"}, ALL)
    assert d.chip is None


def test_after_the_schedule_the_planner_is_back_in_charge():
    assert chips.apply_schedule(PLANNER, 20, {18: "freehit", 19: "bboost"}, ALL) is PLANNER


def test_a_pinned_chip_that_is_not_available_plays_nothing():
    d = chips.apply_schedule(PLANNER, 18, {18: "freehit"}, {"bboost"})
    assert d.chip is None


def test_no_schedule_changes_nothing():
    assert chips.apply_schedule(PLANNER, 17, {}, ALL) is PLANNER


# -------------------------------------------------------------- end to end

class _Sent:
    def __init__(self):
        self.messages = []

    def send(self, text):
        self.messages.append(text)
        return True


@pytest.fixture(scope="module")
def game_state():
    return _snapshot("bootstrap-static"), _snapshot("fixtures")


def _run(game_state, monkeypatch, schedule):
    """
    The planner's answer is fixed at Bench Boost: on this snapshot it plays
    nothing of its own accord, which would leave "a pin overrides it"
    untested. Everything after the decision - transfers, lineup, the chip on
    the submitted picks - runs for real.
    """
    monkeypatch.setattr(chips.ChipEngine, "evaluate",
                        lambda self, *a, **k: chips.ChipDecision("bboost", 9.9, "planner"))
    bootstrap, fixtures = game_state
    owned, costs = _squad_and_costs(bootstrap, fixtures)
    client = StubClient(bootstrap, fixtures, owned, costs)
    sent = _Sent()
    monkeypatch.setattr(manager, "FPLClient", lambda: client)
    monkeypatch.setattr(manager, "_github", lambda: None)
    monkeypatch.setattr(manager, "CHIP_SCHEDULE", schedule)
    monkeypatch.setattr(manager.notify, "from_env", lambda: sent)
    result = manager.run_weekly_cycle(dry_run=False)
    return result, client, sent


def test_without_a_schedule_the_planners_chip_is_played(game_state, monkeypatch):
    """The case discriminates: unpinned, the chip goes in."""
    result, client, _ = _run(game_state, monkeypatch, "")
    assert result["chip"] == "bboost"
    assert client.submitted_lineup["chip"] == "bboost"


def test_a_pinned_none_reaches_the_submission(game_state, monkeypatch):
    event = next(e["id"] for e in game_state[0]["events"] if not e.get("finished"))
    result, client, _ = _run(game_state, monkeypatch, f"{event}:none")
    assert result["chip"] is None
    assert client.submitted_lineup["chip"] is None


def test_a_pinned_chip_reaches_the_submission(game_state, monkeypatch):
    event = next(e["id"] for e in game_state[0]["events"] if not e.get("finished"))
    result, client, _ = _run(game_state, monkeypatch, f"{event}:3xc")
    assert result["chip"] == "3xc"
    assert client.submitted_lineup["chip"] == "3xc"


def test_an_unreadable_schedule_plays_nothing_and_alerts(game_state, monkeypatch):
    result, client, sent = _run(game_state, monkeypatch, "18:benchboost")
    assert result["chip"] is None
    assert client.submitted_lineup["chip"] is None
    assert any("FPL_CHIP_SCHEDULE" in m for m in sent.messages)
