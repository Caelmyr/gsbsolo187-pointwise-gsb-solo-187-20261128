"""Two-slider coupling-spring loading sheet and signed receipt recheck.

The fixture has two sliders that move only along the ruler horizontal and
vertical axes, each held by a 1 N/mm centring spring.  A single coupling
spring joins a fixed zero seat to one actual spring ear marked on the original
photo.  Right and down are the positive ruler directions.

The ledger turns the marked ear geometry into the planar stiffness matrix and
checks the two work-card stations (equal same-direction push and equal
opposite-direction spread, each with a 1 mm resultant displacement).  The
repeat operation reads two independent 1 N load records from a separately
photographed receipt and reconstructs the real, signed biaxial response.
"""
import numpy as np

from .colour import luminance_from_frame
from .spatial import image_points
from .values import InputError, rounded, sequence, value_range

CENTERING_STIFFNESS = 1.0
WORKCARD_RESULTANT_MM = 1.0
RESISTANCE_FLOOR_N = 1.75
CROSS_SYMMETRY_TOLERANCE_MM = 0.1
AXIS_ALIGNMENT_TOLERANCE_DEG = 15.0

PUSH_DIRECTION = np.array([1.0, 1.0]) / np.sqrt(2.0)
SPREAD_DIRECTION = np.array([1.0, -1.0]) / np.sqrt(2.0)


def _bounded_point(raw, frame, label):
    points = image_points([raw], frame.shape, label, 1, 1)
    x, y = (int(round(value)) for value in points[0])
    return [x, y]


def _number(options, key, label, low, high, default):
    return value_range(options.get(key, default), label, low, high)


def _markers(options, frame):
    zero = _bounded_point(options.get("zero_seat"), frame, "Zero seat")
    raw_ears = sequence(options.get("spring_ears"), "Actual spring ears", 1, 24)
    ears = []
    seen = set()
    for index, item in enumerate(raw_ears):
        ear = _bounded_point(item, frame, f"Spring ear {index + 1}")
        if tuple(ear) == tuple(zero):
            raise InputError("Each spring ear must be separate from the fixed zero seat.")
        if tuple(ear) in seen:
            raise InputError("Mark each actual spring ear only once.")
        seen.add(tuple(ear))
        ears.append(ear)
    return zero, ears


def _unit_axis(zero, ear, scale):
    delta = np.array([ear[0] - zero[0], ear[1] - zero[1]], dtype=float) * scale
    length = float(np.linalg.norm(delta))
    if length < 1e-9:
        raise InputError("Each spring ear needs a nonzero distance from the zero seat.")
    return delta / length, length


def _station_rows(stiffness):
    rows = []
    for name, direction in (("same_push", PUSH_DIRECTION), ("opposite_spread", SPREAD_DIRECTION)):
        resistance = float(direction @ stiffness @ direction)
        rows.append({
            "station": name,
            "unit_displacement_mm": [rounded(direction[0], 6), rounded(direction[1], 6)],
            "resistance_n_per_mm": rounded(resistance, 6),
            "resistance_at_1mm_n": rounded(resistance * WORKCARD_RESULTANT_MM, 6),
            "required_n": RESISTANCE_FLOOR_N,
            "meets_workcard": bool(resistance >= RESISTANCE_FLOOR_N),
        })
    return rows


def _stamp(plane, point_xy, frame, radius=2):
    height, width = frame.shape
    x0 = max(0, point_xy[0] - radius)
    x1 = min(width - 1, point_xy[0] + radius)
    y0 = max(0, point_xy[1] - radius)
    y1 = min(height - 1, point_xy[1] + radius)
    plane[y0:y1 + 1, x0:x1 + 1] = True


def _plane_marks(frame, zero, ears, selected):
    light, valid = luminance_from_frame(frame)
    support = np.zeros(frame.shape, dtype=bool)
    chosen = np.zeros(frame.shape, dtype=bool)
    _stamp(support, zero, frame)
    _stamp(chosen, zero, frame)
    for ear in ears:
        _stamp(support, ear, frame)
        if ear == selected:
            _stamp(chosen, ear, frame)
    support &= valid
    chosen &= valid
    main = np.where(valid, light, np.nan)
    return {"main": main, "support": support, "selection": chosen}


def spring_ledger(frame, options):
    """Plan the single coupling spring from the marked zero seat and ears."""
    zero, ears = _markers(options, frame)
    scale = frame.metadata.mm_per_pixel
    coupling = _number(options, "coupling_stiffness_n_mm", "Coupling spring stiffness", 0.001, 1000.0, 1.0)
    centering = _number(options, "centering_stiffness_n_mm", "Centring spring stiffness", 0.001, 1000.0,
                        CENTERING_STIFFNESS)
    candidates = []
    for ear in ears:
        axis, length_mm = _unit_axis(zero, ear, scale)
        stiffness = centering * np.eye(2) + coupling * np.outer(axis, axis)
        stations = _station_rows(stiffness)
        passes = sum(1 for row in stations if row["meets_workcard"])
        minimum_resistance = min(row["resistance_n_per_mm"] for row in stations)
        candidates.append({
            "ear_px": ear,
            "ear_offset_mm": [rounded((ear[0] - zero[0]) * scale, 6), rounded((ear[1] - zero[1]) * scale, 6)],
            "spring_length_mm": rounded(length_mm, 6),
            "unit_axis": [rounded(axis[0], 6), rounded(axis[1], 6)],
            "stiffness_matrix_n_mm": [[rounded(stiffness[0, 0], 6), rounded(stiffness[0, 1], 6)],
                                      [rounded(stiffness[1, 0], 6), rounded(stiffness[1, 1], 6)]],
            "stations": stations,
            "workcard_stations_passed": passes,
            "minimum_resistance_n_per_mm": rounded(minimum_resistance, 6),
        })
    ranked = sorted(candidates, key=lambda item: (-item["workcard_stations_passed"],
                                                   -item["minimum_resistance_n_per_mm"],
                                                   item["ear_px"]))
    best = ranked[0]
    selected_ear = best["ear_px"]
    accepted = [row["station"] for row in best["stations"] if row["meets_workcard"]]
    deferred = [row["station"] for row in best["stations"] if not row["meets_workcard"]]
    both_pass = best["workcard_stations_passed"] == 2
    decision = {
        "usable": True,
        "selected_ear_px": selected_ear,
        "both_stations_accepted": both_pass,
        "accepted_stations": accepted,
        "deferred_stations": deferred,
        "reason": ("One ear cannot carry both stations: push needs |nx+ny|>=1 and spread needs |nx-ny|>=1, "
                   "which cannot hold for a unit axis. Install the highest-passing ear and schedule the "
                   "deferred station on another rig.") if not both_pass else
                  "The selected ear gives at least the work-card resistance at every signed station.",
    }
    guidance = {
        "grid": list(frame.shape),
        "orientation": frame.metadata.orientation,
        "scale_mm": frame.metadata.mm_per_pixel,
        "zero_seat_px": zero,
        "selected_ear_px": selected_ear,
        "coupling_stiffness_n_mm": coupling,
        "centering_stiffness_n_mm": centering,
        "planned_unit_axis": best["unit_axis"],
        "planned_stiffness_matrix_n_mm": best["stiffness_matrix_n_mm"],
        "accepted_stations": accepted,
        "workcard_resultant_mm": WORKCARD_RESULTANT_MM,
        "resistance_floor_n": RESISTANCE_FLOOR_N,
    }
    report = {
        "title": "Display plate ledger",
        "annotation": [zero, *ears],
        "statistics": {
            "candidate_ears": len(candidates),
            "selected_ear_x_px": selected_ear[0],
            "selected_ear_y_px": selected_ear[1],
            "coupling_stiffness_n_mm": coupling,
            "push_resistance_n": next(row["resistance_at_1mm_n"] for row in best["stations"]
                                      if row["station"] == "same_push"),
            "spread_resistance_n": next(row["resistance_at_1mm_n"] for row in best["stations"]
                                        if row["station"] == "opposite_spread"),
            "stations_accepted": len(accepted),
            "both_stations_accepted": int(both_pass),
        },
        "spring_ears": candidates,
        "decision": decision,
        "guidance": guidance,
        "legend": ("Plans the single coupling spring from actual marked ear geometry. Resistance is the "
                   "stiffness projection along each 1 mm work-card displacement, with signed axes."),
    }
    return report, _plane_marks(frame, zero, ears, selected_ear)


def _receipt_row(options, frame, key, label):
    raw = options.get(key)
    if not isinstance(raw, dict):
        raise InputError(f"Provide the {label} receipt zero and pointer readings for both axes.")
    try:
        zero_h = _bounded_point(raw.get("horizontal_zero"), frame, f"{label} horizontal zero")
        pointer_h = _bounded_point(raw.get("horizontal_pointer"), frame, f"{label} horizontal pointer")
        zero_v = _bounded_point(raw.get("vertical_zero"), frame, f"{label} vertical zero")
        pointer_v = _bounded_point(raw.get("vertical_pointer"), frame, f"{label} vertical pointer")
    except InputError:
        raise InputError(f"The {label} receipt is missing a ruler origin or pointer; supplement the reading.")
    scale = frame.metadata.mm_per_pixel
    dx = (pointer_h[0] - zero_h[0]) * scale
    dy = (pointer_h[1] - zero_h[1]) * scale
    vx = (pointer_v[0] - zero_v[0]) * scale
    vy = (pointer_v[1] - zero_v[1]) * scale
    return {"label": label,
            "horizontal_displacement_mm": [rounded(dx, 6), rounded(dy, 6)],
            "vertical_displacement_mm": [rounded(vx, 6), rounded(vy, 6)]}


def _measured_matrices(rows):
    # Each receipt row is a 1 N force along that row's axis, read on a horizontal
    # and a vertical ruler.  The on-axis gauges give the compliance columns;
    # the off-axis gauges are the two signed cross responses that must agree.
    horizontal_gauge = np.array(rows[0]["horizontal_displacement_mm"], dtype=float)
    vertical_gauge = np.array(rows[1]["vertical_displacement_mm"], dtype=float)
    cross_a = horizontal_gauge[1]   # vertical response to the horizontal 1 N force
    cross_b = vertical_gauge[0]     # horizontal response to the vertical 1 N force
    cross_consistent = abs(cross_a - cross_b) <= CROSS_SYMMETRY_TOLERANCE_MM
    compliance = np.column_stack([horizontal_gauge, vertical_gauge])
    determinant = float(np.linalg.det(compliance))
    return compliance, determinant, cross_a, cross_b, cross_consistent


def spring_repeat(frame, options):
    """Recheck the installed spring against two signed 1 N receipt records."""
    guide = options.get("spring_finding")
    if not isinstance(guide, dict):
        raise InputError("Choose the saved Display plate ledger loading sheet to repeat.")
    if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Use the receipt photographed on the same detector grid and axis direction.")
    if abs(frame.metadata.mm_per_pixel / float(guide["scale_mm"]) - 1.0) > 0.005:
        raise InputError("Use the same calibrated ruler spacing for the receipt.")
    zero = [int(value) for value in guide["zero_seat_px"]]
    selected_ear = [int(value) for value in guide["selected_ear_px"]]
    rows = [
        _receipt_row(options, frame, "horizontal_force", "horizontal 1 N"),
        _receipt_row(options, frame, "vertical_force", "vertical 1 N"),
    ]
    compliance, determinant, cross_a, cross_b, cross_consistent = _measured_matrices(rows)
    conflicts = []
    if not cross_consistent:
        conflicts.append(
            f"The two cross-axis responses disagree ({rounded(cross_a, 4)} mm versus {rounded(cross_b, 4)} mm); "
            "the signed readings must be consistent and cannot be replaced by the planned ear or absolute values.")
    if abs(determinant) < 1e-9:
        conflicts.append("The measured compliance matrix is singular; the receipt does not describe a biaxial spring.")
        stiffness = None
        eigenvalues = (None, None, None)
    else:
        stiffness = np.linalg.inv(compliance)
        eigen = np.linalg.eigvalsh(stiffness)
        eigenvalues = (rounded(float(eigen[0]), 6), rounded(float(eigen[1]), 6),
                       rounded(float(np.trace(stiffness)), 6))
        if eigen[0] <= 0.0:
            conflicts.append("The measured stiffness is not positive along every nonzero displacement direction.")
    planned_axis = np.array(guide["planned_unit_axis"], dtype=float)
    actual_axis, actual_length = _unit_axis(zero, selected_ear, frame.metadata.mm_per_pixel)
    alignment_deg = float(np.degrees(np.arccos(np.clip(np.dot(planned_axis, actual_axis), -1.0, 1.0))))
    if alignment_deg > AXIS_ALIGNMENT_TOLERANCE_DEG:
        conflicts.append(f"The installed spring axis differs from the loading sheet by {rounded(alignment_deg, 3)}°.")
    stations = []
    if stiffness is not None:
        stations = _station_rows(stiffness)
        for row in stations:
            if not row["meets_workcard"]:
                conflicts.append(
                    f"Signed station {row['station']} only resists {row['resistance_at_1mm_n']} N at 1 mm, "
                    f"below the {RESISTANCE_FLOOR_N:g} N work-card floor.")
    usable = not conflicts
    report = {
        "title": "Display plate repeat",
        "annotation": [zero, selected_ear],
        "statistics": {
            "measured_determinant_mm2_per_n2": rounded(determinant, 8),
            "cross_response_a_mm": rounded(cross_a, 6),
            "cross_response_b_mm": rounded(cross_b, 6),
            "cross_responses_consistent": int(cross_consistent),
            "axis_misalignment_deg": rounded(alignment_deg, 4),
            "minimum_eigenvalue_n_per_mm": eigenvalues[0],
            "stations_passed": sum(1 for row in stations if row["meets_workcard"]),
        },
        "receipt_rows": rows,
        "measured_compliance_mm_per_n": [[rounded(compliance[0, 0], 6), rounded(compliance[0, 1], 6)],
                                         [rounded(compliance[1, 0], 6), rounded(compliance[1, 1], 6)]],
        "measured_stiffness_n_per_mm": (
            [[rounded(stiffness[0, 0], 6), rounded(stiffness[0, 1], 6)],
             [rounded(stiffness[1, 0], 6), rounded(stiffness[1, 1], 6)]] if stiffness is not None else None),
        "actual_spring_axis": [rounded(actual_axis[0], 6), rounded(actual_axis[1], 6)],
        "actual_spring_length_mm": rounded(actual_length, 6),
        "stations": stations,
        "decision": {
            "usable": usable,
            "accepted_stations": [row["station"] for row in stations if row["meets_workcard"]] if usable else [],
            "conflicts": conflicts,
            "reason": "Every signed station reaches the work-card resistance and the receipt is internally consistent."
            if usable else " ".join(conflicts),
        },
        "legend": ("Reads the real signed biaxial receipt displacements, inverts them to stiffness, and projects "
                   "the actual resistance along each 1 mm work-card direction."),
    }
    planes = _plane_marks(frame, zero, [selected_ear], selected_ear)
    return report, planes
