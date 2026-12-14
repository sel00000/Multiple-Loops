"""The offline review must present the scored runs and reject malformed records."""

import json

import pytest

from assembly import fit_review as review


def test_published_page_matches_logs():
    html = review.render()
    assert html == review.TARGET.read_text(encoding="utf-8")
    data = json.loads(html.split('id="records">', 1)[1].split("</script>", 1)[0])
    assert data["times"] == [6.72, 16.60, 25.16]
    assert [r[0] for r in data["trials"]] == list(review.TEST)
    assert len(data["sets"]) == 21
    assert data["sets"][0][2:] == [[0, 10, 0, 0], [10, 0, 0, 0]]
    assert data["sets"][2][2:] == [[110, 40, 30, 0], [40, 0, 0, 140]]
    for series in (2, 3):
        categories = zip(*(r[series] for r in data["sets"][3:]), strict=True)
        assert [sum(group) for group in categories] == data["sets"][2][series]


def test_reject_duplicate_or_unpaired_trial():
    trials, summary = review.read("trials"), review.read("summary")
    with pytest.raises(ValueError, match="duplicate"):
        review.trials(trials[:-1] + trials[:1], summary)
    trials[0]["layout"][0][0] += 0.001
    with pytest.raises(ValueError, match="unmatched"):
        review.trials(trials, summary)


def test_reject_inconsistent_timing_or_skipped_rejection():
    clip = review.read("comparison")
    with pytest.raises(ValueError, match="timing"):
        review.chapter_times(clip | {"frames": clip["frames"] + 1})
    pose = review.read("pose")
    counts = pose["summary"]["aligned"]
    with pytest.raises(ValueError, match="outcomes"):
        review.score(pose["rows"], "aligned", counts | {"n": counts["ok"]})
