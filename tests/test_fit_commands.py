"""The historic language appendix must match the paired physical trials."""

from collections import Counter

import pytest

from scripts.fit_commands import HISTORY, rows, summarize


def test_prior_commands_and_mismatched_evidence():
    trials = list(rows(HISTORY / "trials.csv"))
    matches = list(rows(HISTORY / "matches.csv"))
    commands, stop = summarize(trials, matches)
    assert stop == 32 and len(commands) == 16
    assert sum(commands.values(), Counter()) == Counter(
        n=320, selected=240, held=76, combined=146
    )
    for change in [{"image_sha256": "wrong"}, {"bc_success": "False"}]:
        with pytest.raises(ValueError):
            summarize(trials, [matches[0] | change, *matches[1:]])
    with pytest.raises(ValueError):
        summarize(trials, matches[1:])
