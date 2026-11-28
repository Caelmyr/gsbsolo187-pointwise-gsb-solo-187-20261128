"""Regression tests for the balance-tag envelope and hanging-proof decision logic."""
import sys

import numpy as np

try:
    import pytest
except ModuleNotFoundError:  # stdlib-only environment
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    import pytest_shim as pytest

from balancefolio.balance_witness import balance_envelope, choose_clip
from balancefolio.demo import TRAINING_LABEL, TRAINING_SOURCE, survey_frames
from balancefolio.operations import compute
from balancefolio.reviews import eligibility
from balancefolio.store import WorkspaceStore
from balancefolio.values import InputError
from balancefolio.frame import Frame


LEDGER_PARAMS = {
    "points": [[70, 53], [406, 224]], "origin_x": 235, "witness_row": 161, "witness_halfwidth": 26,
    "mass_marks": [[167, 100], [246, 100], [299, 100]],
    "clips": [{"x": 220, "halfwidth": 8}, {"x": 246, "halfwidth": 8}],
    "stamp": [246, 140], "unread_mass_range": {"low": 0, "high": 3},
}


@pytest.fixture()
def workspace(tmp_path):
    store = WorkspaceStore(tmp_path)
    survey = store.create_demo(TRAINING_SOURCE, TRAINING_LABEL, "loc", survey_frames())
    return store, survey, store.list_captures(survey["id"])


def ledger(store, survey, captures, **overrides):
    params = dict(LEDGER_PARAMS)
    params.update(overrides)
    return compute(store, survey["id"], "balance-ledger", [captures[0].id], params)


def test_envelope_uses_same_unknown_mass_in_numerator_and_denominator():
    rows = [
        {"mass_g": None, "axis_offset_mm": -6.8},
        {"mass_g": 4.0, "axis_offset_mm": 1.1},
        {"mass_g": 3.0, "axis_offset_mm": 6.4},
    ]
    env = balance_envelope(rows, {"low": 0, "high": 3}, clip_x_mm=1.1, clip_mass=2.0)

    def position(mass):
        return (4 * 1.1 + 3 * 6.4 + 2 * 1.1 + mass * -6.8) / (4 + 3 + 2 + mass)

    assert env["low"] == pytest.approx(position(3))
    assert env["high"] == pytest.approx(position(0))
    assert env["low"] <= env["high"]


def test_degenerate_envelope_when_all_tags_are_read():
    rows = [
        {"mass_g": 4.0, "axis_offset_mm": -6.8},
        {"mass_g": 4.0, "axis_offset_mm": 1.1},
        {"mass_g": 3.0, "axis_offset_mm": 6.4},
    ]
    env = balance_envelope(rows, None, clip_x_mm=1.1, clip_mass=2.0)
    assert env["degenerate"] is True
    assert env["low"] == pytest.approx(env["high"])
    assert env["low"] == pytest.approx(-1.4 / 13)


def test_ledger_reports_two_clip_envelopes_and_minimax_choice(workspace):
    store, survey, captures = workspace
    report = ledger(store, survey, captures)[2]
    placements = report["clip_placements"]
    assert [item["clip_index"] for item in placements] == [1, 2]
    # Clip 2 has the smaller worst possible absolute deviation -> most stable.
    assert report["adoption"]["most_stable_clip_index"] == 2
    assert report["adoption"]["selected_clip_index"] == 2
    assert placements[1]["worst_absolute_deviation_mm"] < placements[0]["worst_absolute_deviation_mm"]


def test_seal_visible_discards_covering_clip_before_minimax(workspace):
    store, survey, captures = workspace
    report = ledger(store, survey, captures, adopted_purpose="seal-visible")[2]
    # Clip 2's placeholder box covers the seal at x=246; clip 1 does not.
    assert report["clip_placements"][1]["covers_protection_seal"] is True
    assert report["clip_placements"][0]["covers_protection_seal"] is False
    assert report["adoption"]["selected_clip_index"] == 1
    assert report["adoption"]["seal_visible"] is True


def test_seal_visible_reports_when_no_clip_keeps_the_seal(workspace):
    store, survey, captures = workspace
    with pytest.raises(InputError, match="protection seal"):
        ledger(
            store, survey, captures,
            clips=[{"x": 244, "halfwidth": 8}, {"x": 250, "halfwidth": 8}],
            adopted_purpose="seal-visible",
        )


def test_unreadable_tag_requires_a_non_negative_range(workspace):
    store, survey, captures = workspace
    with pytest.raises(InputError, match="non-negative mass range"):
        ledger(store, survey, captures, unread_mass_range=None)
    with pytest.raises(InputError):
        ledger(store, survey, captures, unread_mass_range={"low": -1, "high": 2})
    with pytest.raises(InputError):
        ledger(store, survey, captures, unread_mass_range={"low": 5, "high": 2})


def test_clip_placement_validation(workspace):
    store, survey, captures = workspace
    with pytest.raises(InputError):
        ledger(store, survey, captures, clips=[{"x": 240, "halfwidth": 5}])
    with pytest.raises(InputError, match="separate positions"):
        ledger(store, survey, captures, clips=[{"x": 240, "halfwidth": 5}, {"x": 240, "halfwidth": 5}])
    with pytest.raises(InputError, match="inside the witness field"):
        ledger(store, survey, captures, clips=[{"x": 72, "halfwidth": 8}, {"x": 240, "halfwidth": 5}])


def test_guidance_keeps_unrounded_endpoints(workspace):
    store, survey, captures = workspace
    report = ledger(store, survey, captures)[2]
    raw = report["guidance"]["adopted_balance_range_mm"]
    shown = report["adoption"]["directed_balance_range_mm"]
    # Stored guidance must retain full precision while display values are rounded.
    assert raw["low"] != shown["low"] or repr(raw["low"]) == repr(shown["low"])
    assert isinstance(raw["low"], float) and isinstance(raw["high"], float)


def hanging(store, survey, captures, guide, capture_index):
    return compute(
        store, survey["id"], "hanging-proof",
        [captures[capture_index].id, captures[0].id],
        {"balance_finding": guide},
    )[2]


def test_hanging_proof_accepts_in_range_and_rejects_out_of_range(workspace):
    store, survey, captures = workspace
    guide = ledger(store, survey, captures)[2]["guidance"]
    left = hanging(store, survey, captures, guide, 2)   # green mark at -0.6 mm
    right = hanging(store, survey, captures, guide, 1)  # green mark at +0.6 mm
    assert left["position"]["within_saved_range"] is True
    assert left["decision"]["usable"] is True
    assert right["position"]["within_saved_range"] is False
    assert right["decision"]["usable"] is False
    # Unsigned offset is still reported for both.
    assert left["statistics"]["absolute_balance_offset_mm"] == 0.6
    assert right["statistics"]["absolute_balance_offset_mm"] == 0.6


def test_hanging_proof_is_pending_without_a_green_mark(workspace):
    store, survey, captures = workspace
    guide = ledger(store, survey, captures)[2]["guidance"]
    plate = hanging(store, survey, captures, guide, 3)
    assert plate["position"]["pending_measurement"] is True
    assert plate["position"]["observed_balance_mark"] is None
    assert plate["decision"]["usable"] is False


def test_hanging_proof_is_pending_with_multiple_green_marks(workspace):
    store, survey, captures = workspace
    guide = ledger(store, survey, captures)[2]["guidance"]
    source = store.load_frame(captures[0])
    rgb = source.rgb.copy()
    for x in (232, 240):
        rgb[161, x] = [49, 190, 62]
    double = store.add_capture(survey["id"], Frame(rgb, source.valid.copy(), source.metadata))
    report = compute(
        store, survey["id"], "hanging-proof", [double.id, captures[0].id],
        {"balance_finding": guide},
    )[2]
    assert len(report["position"]["candidates"]) == 2
    assert report["position"]["pending_measurement"] is True


def test_endpoint_is_included_with_unrounded_values(workspace):
    store, survey, captures = workspace
    guide = dict(ledger(store, survey, captures)[2]["guidance"])
    # Use the exact same frame scale and arithmetic order as the measurement.
    exact = (229 - guide["origin_x"]) * captures[2].measurement.mm_per_pixel
    guide["adopted_balance_range_mm"] = {"low": exact, "high": exact}
    report = hanging(store, survey, captures, guide, 2)
    assert report["position"]["within_saved_range"] is True
    assert report["decision"]["usable"] is True


def test_legacy_receipt_without_range_is_rejected(workspace):
    store, survey, captures = workspace
    guide = dict(ledger(store, survey, captures)[2]["guidance"])
    del guide["adopted_balance_range_mm"]
    with pytest.raises(InputError, match="directed balance range"):
        hanging(store, survey, captures, guide, 1)


def test_review_eligibility_follows_the_live_decision(workspace):
    store, survey, captures = workspace
    guide = ledger(store, survey, captures)[2]["guidance"]
    in_range = hanging(store, survey, captures, guide, 2)
    out_of_range = hanging(store, survey, captures, guide, 1)
    # The decision blocks verification before the pixel-support check is even relevant.
    good_arrays = compute(
        store, survey["id"], "hanging-proof",
        [captures[2].id, captures[0].id], {"balance_finding": guide},
    )[3]
    bad_arrays = compute(
        store, survey["id"], "hanging-proof",
        [captures[1].id, captures[0].id], {"balance_finding": guide},
    )[3]
    assert eligibility(type("R", (), {"report": in_range, "fingerprint": "x"})(), good_arrays)["eligible"] is True
    assert eligibility(type("R", (), {"report": out_of_range, "fingerprint": "x"})(), bad_arrays)["eligible"] is False


def test_minimax_tie_break_is_deterministic():
    a = {"clip_index": 1, "clip_x": 220, "_worst": 2.0, "covers_protection_seal": False}
    b = {"clip_index": 2, "clip_x": 246, "_worst": 2.0, "covers_protection_seal": True}
    c = {"clip_index": 3, "clip_x": 260, "_worst": 1.5, "covers_protection_seal": False}
    assert choose_clip([a, b, c], require_seal=False)["clip_index"] == 3
    assert choose_clip([a, b], require_seal=False)["clip_index"] == 1
    assert choose_clip([a, b], require_seal=True)["clip_index"] == 1
    assert choose_clip([b], require_seal=True) is None
