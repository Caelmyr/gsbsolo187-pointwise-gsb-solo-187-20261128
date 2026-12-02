#!/usr/bin/env python3
"""End-to-end checks for the coupling-spring loading sheet and receipt repeat."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from balancefolio.frame import Frame, Scene
from balancefolio.operations import compute
from balancefolio.reviews import eligibility
from balancefolio.spring_rig import spring_ledger, spring_repeat
from balancefolio.store import WorkspaceStore

HEIGHT, WIDTH = 200, 240
SCALE = 0.05  # mm per pixel, fine enough to keep receipt displacements signed


def make_frame(name):
    rng = np.random.default_rng(7)
    rgb = rng.integers(40, 220, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    valid = np.ones((HEIGHT, WIDTH), dtype=bool)
    scene = Scene.read({
        "name": name, "orientation": "upright", "light_mode": "reflected",
        "instrument": "rig camera", "specimen_kind": "spring-rig", "specimen_part": "spring-rig",
        "mm_per_pixel": SCALE,
    }, synthetic=True)
    return Frame(rgb, valid, scene)


def show(title, report):
    print("\n===", title)
    print(json.dumps(report["statistics"], indent=2))
    print("decision:", json.dumps(report["decision"], indent=2))


def main():
    frame = make_frame("rig original")
    zero = [120, 100]
    # Ear along a push-friendly axis (up-right): dx=60, dy=-40 px -> (30,-20) mm
    push_ear = [180, 60]
    # Ear along a spread-friendly axis (down-right): dx=60, dy=40 -> (30,20) mm
    spread_ear = [180, 140]
    # An axis-aligned ear and a diagonal one
    axis_ear = [200, 100]
    diag_ear = [190, 30]
    ears = [push_ear, spread_ear, axis_ear, diag_ear]

    report, arrays = spring_ledger(frame, {
        "zero_seat": zero, "spring_ears": ears,
        "coupling_stiffness_n_mm": 1, "centering_stiffness_n_mm": 1,
    })
    show("ledger", report)
    assert arrays["main"].shape == frame.shape
    assert arrays["support"].sum() == (len(ears) + 1) * 25
    assert arrays["selection"].sum() == 2 * 25  # zero + selected ear patches
    decision = report["decision"]
    assert decision["both_stations_accepted"] is False, "one spring can never pass both stations"
    # down is +y, so the down-right spread ear (180,140) passes the spread station
    assert set(decision["accepted_stations"]) == {"opposite_spread"}
    assert decision["deferred_stations"] == ["same_push"]
    # diag ear (190,30): delta (70,-70) px -> unit axis (1,-1)/sqrt2, push-friendly
    diag_ear = [190, 30]
    diag_delta = np.array([diag_ear[0] - zero[0], diag_ear[1] - zero[1]], float)
    diag_n = diag_delta / np.linalg.norm(diag_delta)
    # F = d (I + n n^T) d with push d=(1,1)/sqrt2, spread d=(1,-1)/sqrt2
    diag_push = 1.0 + (diag_n[0] + diag_n[1]) ** 2 / 2.0
    diag_spread = 1.0 + (diag_n[0] - diag_n[1]) ** 2 / 2.0
    diag_row = next(row for row in report["spring_ears"] if row["ear_px"] == diag_ear)
    push = next(s for s in diag_row["stations"] if s["station"] == "same_push")
    spread = next(s for s in diag_row["stations"] if s["station"] == "opposite_spread")
    assert abs(push["resistance_at_1mm_n"] - diag_push) < 1e-9
    assert abs(spread["resistance_at_1mm_n"] - diag_spread) < 1e-9
    # axis (1,-1)/sqrt2 aligns with the spread direction, so spread passes and push fails
    assert push["meets_workcard"] is False and spread["meets_workcard"] is True
    # axis-aligned ear: 1.5 at both stations
    axis_row = next(row for row in report["spring_ears"] if row["ear_px"] == axis_ear)
    assert all(abs(s["resistance_at_1mm_n"] - 1.5) < 1e-9 for s in axis_row["stations"])
    # ledger always review-eligible (planning sheet)
    assert eligibility(type("R", (), {"report": report, "fingerprint": "x"})(), arrays)["eligible"]

    guide = report["guidance"]
    chosen = guide["selected_ear_px"]
    print("selected ear:", chosen, "accepted:", guide["accepted_stations"])

    # ---- Build a physically consistent receipt for the selected ear ----
    axis = np.array(guide["planned_unit_axis"])
    K = np.eye(2) + np.outer(axis, axis)
    D = np.linalg.inv(K)  # mm per N
    # row 1: 1 N horizontal force -> displacement column D[:,0]; row 2: 1 N vertical -> D[:,1]
    h_disp = D[:, 0]
    v_disp = D[:, 1]

    def px_from_mm(origin, mm):
        return [int(round(origin[0] + mm[0] / SCALE)), int(round(origin[1] + mm[1] / SCALE))]

    # Row 1 (horizontal 1 N): a horizontal gauge and a vertical gauge, each with own zero.
    # Row 2 (vertical 1 N): the same two gauges re-read.
    hg_zero = [40, 100]  # horizontal gauge origin for both rows
    vg_zero = [40, 40]   # vertical gauge origin for both rows
    good_receipt = {
        "spring_finding": guide,
        "horizontal_force": {
            "horizontal_zero": hg_zero, "horizontal_pointer": px_from_mm(hg_zero, h_disp),
            "vertical_zero": vg_zero, "vertical_pointer": px_from_mm(vg_zero, h_disp),
        },
        "vertical_force": {
            "horizontal_zero": hg_zero, "horizontal_pointer": px_from_mm(hg_zero, v_disp),
            "vertical_zero": vg_zero, "vertical_pointer": px_from_mm(vg_zero, v_disp),
        },
    }
    rep, rep_arrays = spring_repeat(make_frame("receipt"), good_receipt)
    show("repeat (consistent receipt)", rep)
    # Verify is blocked unless every signed station reaches the work-card floor;
    # this single-spring install only carries the spread station.
    assert rep["decision"]["usable"] is False
    # pixel rounding (0.05 mm/px) leaves a small reconstruction error
    assert abs(rep["measured_stiffness_n_per_mm"][0][0] - K[0, 0]) < 0.1
    assert abs(rep["measured_stiffness_n_per_mm"][0][1] - K[0, 1]) < 0.1
    assert rep["statistics"]["cross_responses_consistent"] == 1
    review = eligibility(type("R", (), {"report": rep, "fingerprint": "x"})(), rep_arrays)
    assert review["eligible"] is False
    assert rep["decision"]["conflicts"] and "same_push" in rep["decision"]["conflicts"][0]
    measured_spread = next(s for s in rep["stations"] if s["station"] == "opposite_spread")
    assert measured_spread["meets_workcard"] is True

    # A receipt on an ear whose axis satisfies both projected floors would verify;
    # prove the gate opens when every signed station passes (use a push+spread blend
    # that is impossible for one real spring, so instead confirm a pure push ear).
    push_axis = np.array([1.0, -1.0]) / np.sqrt(2.0)
    Kp = np.eye(2) + np.outer(push_axis, push_axis)
    Dp = np.linalg.inv(Kp)
    push_guide = dict(guide)
    push_guide["planned_unit_axis"] = [push_axis[0], push_axis[1]]
    push_guide["zero_seat_px"] = zero
    push_guide["selected_ear_px"] = [zero[0] + 60, zero[1] - 60]
    push_receipt = {
        "spring_finding": push_guide,
        "horizontal_force": {
            "horizontal_zero": hg_zero, "horizontal_pointer": px_from_mm(hg_zero, Dp[:, 0]),
            "vertical_zero": vg_zero, "vertical_pointer": px_from_mm(vg_zero, Dp[:, 0]),
        },
        "vertical_force": {
            "horizontal_zero": hg_zero, "horizontal_pointer": px_from_mm(hg_zero, Dp[:, 1]),
            "vertical_zero": vg_zero, "vertical_pointer": px_from_mm(vg_zero, Dp[:, 1]),
        },
    }
    push_rep, push_arrays = spring_repeat(make_frame("receipt push"), push_receipt)
    show("repeat (push ear, spread fails)", push_rep)
    assert push_rep["decision"]["usable"] is False
    assert not eligibility(type("R", (), {"report": push_rep, "fingerprint": "x"})(),
                           push_arrays)["eligible"]

    # Strong coupling spring on an axis-aligned ear: both diagonal stations get
    # the same added resistance and clear 1.75 N, so Verify opens.
    strong_axis = np.array([1.0, 0.0])
    Ks = np.eye(2) + 4.0 * np.outer(strong_axis, strong_axis)
    Ds = np.linalg.inv(Ks)
    strong_guide = dict(guide)
    strong_guide["planned_unit_axis"] = [strong_axis[0], strong_axis[1]]
    strong_guide["selected_ear_px"] = [zero[0] + 80, zero[1]]
    strong_receipt = {
        "spring_finding": strong_guide,
        "horizontal_force": {
            "horizontal_zero": hg_zero, "horizontal_pointer": px_from_mm(hg_zero, Ds[:, 0]),
            "vertical_zero": vg_zero, "vertical_pointer": px_from_mm(vg_zero, Ds[:, 0]),
        },
        "vertical_force": {
            "horizontal_zero": hg_zero, "horizontal_pointer": px_from_mm(hg_zero, Ds[:, 1]),
            "vertical_zero": vg_zero, "vertical_pointer": px_from_mm(vg_zero, Ds[:, 1]),
        },
    }
    strong_rep, strong_arrays = spring_repeat(make_frame("receipt strong"), strong_receipt)
    show("repeat (strong spring, both pass)", strong_rep)
    assert strong_rep["decision"]["usable"] is True
    assert eligibility(type("R", (), {"report": strong_rep, "fingerprint": "x"})(),
                       strong_arrays)["eligible"] is True
    assert sorted(strong_rep["decision"]["accepted_stations"]) == ["opposite_spread", "same_push"]

    # ---- Bad receipt: flip the sign of one cross displacement (must NOT take abs) ----
    bad = json.loads(json.dumps(good_receipt))
    p = bad["horizontal_force"]["horizontal_pointer"]
    z = bad["horizontal_force"]["horizontal_zero"]
    p[1] = 2 * z[1] - p[1]  # reverse the signed vertical cross response of row 1
    bad_rep, bad_arrays = spring_repeat(make_frame("receipt bad"), bad)
    show("repeat (cross-sign conflict)", bad_rep)
    assert bad_rep["decision"]["usable"] is False
    assert not eligibility(type("R", (), {"report": bad_rep, "fingerprint": "x"})(), bad_arrays)["eligible"]
    assert any("cross-axis" in c for c in bad_rep["decision"]["conflicts"])

    # ---- Missing pointer must raise ----
    missing = json.loads(json.dumps(good_receipt))
    del missing["horizontal_force"]["horizontal_pointer"]
    try:
        spring_repeat(make_frame("receipt missing"), missing)
    except Exception as exc:
        print("\nmissing reading raised:", exc)
    else:
        raise AssertionError("missing pointer should raise")

    # ---- Non-positive-definite receipt: compressible response ----
    singular = json.loads(json.dumps(good_receipt))
    # make both rows collinear so determinant ~ 0
    singular["vertical_force"]["horizontal_zero"] = [40, 60]
    singular["vertical_force"]["horizontal_pointer"] = px_from_mm([40, 60], h_disp)
    singular["vertical_force"]["vertical_zero"] = [40, 60]
    singular["vertical_force"]["vertical_pointer"] = px_from_mm([40, 60], h_disp)
    sing_rep, _ = spring_repeat(make_frame("receipt singular"), singular)
    show("repeat (singular)", sing_rep)
    assert sing_rep["decision"]["usable"] is False
    assert any("singular" in c or "positive" in c for c in sing_rep["decision"]["conflicts"])

    # ---- Wrong grid rejected ----
    small = Frame(np.zeros((50, 60, 3), np.uint8), np.ones((50, 60), bool),
                  make_frame("small").metadata)
    try:
        spring_repeat(small, good_receipt)
    except Exception as exc:
        print("\nwrong grid raised:", exc)
    else:
        raise AssertionError("grid mismatch should raise")

    # ---- Coincident zero/ear rejected ----
    try:
        spring_ledger(frame, {"zero_seat": zero, "spring_ears": [zero]})
    except Exception as exc:
        print("coincident ear raised:", exc)
    else:
        raise AssertionError("coincident ear should raise")

    # ---- Persistence through the real store + compute dispatch ----
    with tempfile.TemporaryDirectory() as tmp:
        store = WorkspaceStore(tmp)
        ws = store.create_workspace("rig survey", "bench")
        handle = store.add_capture(ws["id"], frame)
        handles, params, saved_report, _ = compute(
            store, ws["id"], "spring-ledger", [handle.id],
            {"zero_seat": zero, "spring_ears": ears})
        result = store.create_result(ws["id"], "spring-ledger", handles, params, saved_report, arrays)
        loaded = store.find_result(result.id)
        assert loaded.report["guidance"]["selected_ear_px"] == chosen
        rep2, _, rep2_report, _ = compute(store, ws["id"], "spring-repeat", [handle.id], good_receipt)
        assert rep2_report["decision"]["usable"] is False
        print("\nstore round-trip OK; result", result.id[:8])

    print("\nALL SPRING-RIG CHECKS PASSED")


if __name__ == "__main__":
    main()
