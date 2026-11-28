"""Native instrument mass-label readings, clip-position envelopes and live balance proofs."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points, rectangle
from .values import InputError, integer, rounded, sequence, value_range


# Decisions are compared on the unrounded computed values; stored endpoints keep this precision.
RANGE_DIGITS = 8


def box_for(frame, options):
    height, width = frame.shape
    ys, xs = rectangle(options.get("points") or [[width*.17, height*.18], [width*.83, height*.82]], frame.shape)
    return [int(xs.start), int(ys.start), int(xs.stop)-1, int(ys.stop)-1]


def box_members(shape, bounds):
    left, top, right, bottom = bounds
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom+1, left:right+1] = True
    return mask, [[left, top], [right, top], [right, bottom], [left, bottom]]


def checked_box(frame, raw):
    left, top, right, bottom = sequence(raw, "Saved balance-strip bounds", 4, 4)
    height, width = frame.shape
    left = integer(left, "Original left", 0, width-1)
    top = integer(top, "Original top", 0, height-1)
    right = integer(right, "Original right", left, width-1)
    bottom = integer(bottom, "Original bottom", top, height-1)
    return [left, top, right, bottom]


def same_grid(current, source):
    if current.shape != source.shape or current.metadata.orientation != source.metadata.orientation:
        raise InputError("Use the same detector raster and axis direction for the balance witness.")
    if abs(current.metadata.mm_per_pixel/source.metadata.mm_per_pixel-1) > .005:
        raise InputError("Use the same calibrated ruler spacing in both acquisitions.")


def marker_points(frame, bounds, raw, label, count):
    points = np.rint(image_points(raw, frame.shape, label, count, count)).astype(int).tolist()
    left, top, right, bottom = bounds
    if len({tuple(p) for p in points}) != len(points):
        raise InputError("Use separate original instrument marks.")
    if any(not left <= x <= right or not top <= y <= bottom for x, y in points):
        raise InputError("Keep each witness in the marked native instrument field.")
    return points


def native_value(frame, light, x, y):
    keep = bool(frame.valid[y, x])
    return {"x": x, "y": y, "original": keep, "rgb": frame.rgb[y, x].astype(int).tolist() if keep else None,
            "linear_light": float(light[y, x]) if keep else None}


def mass_sites(frame, bounds, options):
    left, top, right, bottom = bounds
    span = right-left
    y = round(top+(bottom-top)*.22)
    marks = options.get("mass_marks") or [[left+span*q, y] for q in (.19, .57, .79)]
    return marker_points(frame, bounds, marks, "Original mass code sites", 3)


def area_planes(frame, bounds, points):
    scope, outline = box_members(frame.shape, bounds)
    light, valid = luminance_from_frame(frame)
    actual = scope & valid
    witness = np.zeros(frame.shape, dtype=bool)
    for x, y in points:
        witness[y, x] = actual[y, x]
    return outline, {"window_pixels": int(scope.sum()), "observed_pixels": int(actual.sum()),
                     "original_coverage": share(actual.sum(), scope.sum())}, {
        "main": np.where(actual, light, np.nan), "support": actual, "selection": witness, "uncertain": scope & ~valid}


def axis_fields(frame, bounds, options):
    left, top, right, bottom = bounds
    origin = integer(options.get("origin_x", round((left+right)/2)), "Balance datum x", left, right)
    row = integer(options.get("witness_row", round(top+(bottom-top)*.81)), "Original marked ruler row", top, bottom)
    width = integer(options.get("witness_halfwidth", 10), "Original ruler half-span", 1, 300)
    if origin-width < left or origin+width > right:
        raise InputError("The complete ruler window needs to lie inside the witness field.")
    return origin, row, width


def label_values(frame, sites, origin, zero, step):
    light, _ = luminance_from_frame(frame)
    ruler = frame.metadata.mm_per_pixel
    data = []
    for x, y in sites:
        observed = native_value(frame, light, x, y)
        mass = (observed["rgb"][0]-zero)/step if observed["original"] else None
        if mass is not None and mass < 0:
            raise InputError("The observed mass code is below the instrument zero.")
        data.append({**observed, "axis_offset_mm": (x-origin)*ruler, "mass_g": mass})
    return data


def clip_placements(frame, bounds, options):
    """Parse the two given clip positions and their original-image placeholder boxes."""
    left, _, right, _ = bounds
    raw = options.get("clips")
    if raw is None and "clip_x" in options:
        raise InputError("Provide the two given clip placements as clips with placeholder boxes.")
    if raw is None:
        raw = [{"x": left+(right-left)//3, "halfwidth": max(1, round((right-left)*.02))},
               {"x": left+2*(right-left)//3, "halfwidth": max(1, round((right-left)*.02))}]
    entries = sequence(raw, "Given clip placements", 2, 2)
    clips = []
    seen = set()
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise InputError("Each clip placement must be an object.")
        centre = integer(entry.get("x"), f"Clip {index} center", left, right)
        if centre in seen:
            raise InputError("Use separate positions for the two given clips.")
        seen.add(centre)
        half = integer(entry.get("halfwidth", max(1, round((right-left)*.02))),
                       f"Clip {index} placeholder half-width", 1, 300)
        if centre-half < left or centre+half > right:
            raise InputError(f"Keep clip {index}'s original placeholder box inside the witness field.")
        clips.append({"index": index, "clip_x": centre, "clip_halfwidth": half,
                      "box_xyxy": [centre-half, bounds[1], centre+half, bounds[3]]})
    clips.sort(key=lambda item: item["clip_x"])
    for order, item in enumerate(clips, start=1):
        item["index"] = order
    return clips


def unread_mass_range(options, unread_count):
    """At most one mass tag may be unread; its real mass is supplied as a non-negative range."""
    if unread_count == 0:
        return None
    if unread_count > 1:
        raise InputError("At most one mass tag may be unreadable. Re-measure the native field.")
    raw = options.get("unread_mass_range")
    if raw is None:
        raise InputError("Provide the actual non-negative mass range for the unreadable mass tag.")
    if not isinstance(raw, dict):
        raise InputError("The unreadable tag mass range must be an object with low and high grams.")
    low = value_range(raw.get("low"), "Unreadable tag minimum mass", 0, 100000)
    high = value_range(raw.get("high"), "Unreadable tag maximum mass", 0, 100000)
    if high < low:
        raise InputError("The unreadable tag mass maximum cannot be below its minimum.")
    return {"low": low, "high": high}


def balance_envelope(rows, unread, clip_x_mm, clip_mass):
    """Directed balance-position range over the unknown tag mass, same mass in numerator and denominator."""
    fixed_numerator = 0.0
    fixed_denominator = float(clip_mass)
    unknown_offset = None
    for rec in rows:
        if rec["mass_g"] is None:
            unknown_offset = float(rec["axis_offset_mm"])
        else:
            fixed_numerator += float(rec["mass_g"]) * float(rec["axis_offset_mm"])
            fixed_denominator += float(rec["mass_g"])
    clip_numerator = float(clip_mass) * float(clip_x_mm)
    if unread is None:
        if fixed_denominator <= 0:
            raise InputError("The total hanging mass must be positive; check the clip and measured tag masses.")
        position = (fixed_numerator+clip_numerator)/fixed_denominator
        return {"low": position, "high": position, "degenerate": True}
    low_mass, high_mass = unread["low"], unread["high"]

    def position(mass):
        denominator = fixed_denominator+mass
        if denominator <= 0:
            raise InputError("The total hanging mass must be positive; check the clip mass and unreadable tag range.")
        return (fixed_numerator+clip_numerator+mass*unknown_offset)/denominator

    low_end, high_end = position(low_mass), position(high_mass)
    if low_end <= high_end:
        lower, upper = low_end, high_end
    else:
        lower, upper = high_end, low_end
    return {"low": lower, "high": upper, "degenerate": high_mass == low_mass}


def clip_assessment(rows, unread, stamp, clip, clip_mass, origin, scale):
    clip_x = clip["clip_x"]
    clip_x_mm = (clip_x-origin)*scale
    envelope = balance_envelope(rows, unread, clip_x_mm, clip_mass)
    stamp_x, stamp_y = stamp
    covers_stamp = bool(clip["box_xyxy"][0] <= stamp_x <= clip["box_xyxy"][2]
                        and clip["box_xyxy"][1] <= stamp_y <= clip["box_xyxy"][3])
    # Maximum possible absolute deviation of the balance point from the ruler datum.
    worst = max(abs(envelope["low"]), abs(envelope["high"]))
    return {
        "clip_index": clip["index"], "clip_x": clip_x, "clip_halfwidth": clip["clip_halfwidth"],
        "clip_box_xyxy": clip["box_xyxy"], "clip_offset_mm": (clip_x-origin)*scale,
        "covers_protection_seal": covers_stamp,
        "balance_range_mm": {"low": rounded(envelope["low"], RANGE_DIGITS),
                             "high": rounded(envelope["high"], RANGE_DIGITS)},
        "worst_absolute_deviation_mm": rounded(worst, RANGE_DIGITS),
        "_envelope": envelope, "_worst": worst,
    }


def choose_clip(assessments, *, require_seal):
    pool = [item for item in assessments if not (require_seal and item["covers_protection_seal"])]
    if not pool:
        return None
    pool.sort(key=lambda item: (item["_worst"], item["clip_x"]))
    return pool[0]


def balance_ledger(frame, options):
    bounds = box_for(frame, options)
    origin, row, width = axis_fields(frame, bounds, options)
    markers = mass_sites(frame, bounds, options)
    code_zero = integer(options.get("mass_code_zero", 20), "Mass-code zero", 0, 254)
    code_step = value_range(options.get("mass_code_step", 30), "Native channel units per gram", .01, 255.)
    clip_mass = value_range(options.get("clip_mass", 2), "Clip mass in grams", 0, 600)
    stamp = marker_points(frame, bounds, [options.get("stamp") or [origin, row-1]], "Original seal point", 1)[0]
    clips = clip_placements(frame, bounds, options)
    rows = label_values(frame, markers, origin, code_zero, code_step)
    unread = unread_mass_range(options, sum(not rec["original"] for rec in rows))
    scale = frame.metadata.mm_per_pixel
    assessments = [clip_assessment(rows, unread, stamp, clip, clip_mass, origin, scale) for clip in clips]

    known = [rec for rec in rows if rec["mass_g"] is not None]
    represented = sum(rec["mass_g"] for rec in known)
    moment = sum(rec["mass_g"]*rec["axis_offset_mm"] for rec in known)
    nominal = ((moment+(clips[0]["clip_x"]-origin)*scale*clip_mass)/(represented+clip_mass)
               if represented+clip_mass > 0 else None)

    stable = choose_clip(assessments, require_seal=False)
    seal_safe = choose_clip(assessments, require_seal=True)
    purpose = text_option(options.get("adopted_purpose"), "Adopted purpose",
                          ("most-stable", "seal-visible"), default="most-stable")
    if purpose == "seal-visible" and seal_safe is None:
        raise InputError("No given clip keeps the original protection seal visible. Choose another purpose or placement.")
    adopted = seal_safe if purpose == "seal-visible" else stable

    outline, coverage, planes = area_planes(
        frame, bounds, [*markers, stamp, [origin, row]] + [[c["clip_x"], row] for c in clips])
    public_clips = [{key: value for key, value in item.items() if not key.startswith("_")} for item in assessments]
    # The guidance is reused by the hanging proof; keep unrounded endpoints so the
    # verification decision is made on the original computed values.
    raw_range = {"low": adopted["_envelope"]["low"], "high": adopted["_envelope"]["high"]}
    return {
        "title": "Balance tag ledger", "annotation": outline, "original_mass_tags": rows,
        "clip_placements": public_clips,
        "adoption": {
            "purpose": purpose,
            "selected_clip_index": adopted["clip_index"],
            "selected_clip_x": adopted["clip_x"],
            "ruler_origin_x": origin,
            "directed_balance_range_mm": adopted["balance_range_mm"],
            "worst_absolute_deviation_mm": adopted["worst_absolute_deviation_mm"],
            "seal_visible": not adopted["covers_protection_seal"],
            "most_stable_clip_index": stable["clip_index"],
            "seal_visible_clip_index": seal_safe["clip_index"] if seal_safe is not None else None,
        },
        "statistics": {**coverage, "known_mass_g": rounded(represented, 8), "known_moment_g_mm": rounded(moment, 8),
                       "unread_mass_tags": sum(not rec["original"] for rec in rows),
                       "unread_mass_low_g": rounded(unread["low"], 8) if unread else None,
                       "unread_mass_high_g": rounded(unread["high"], 8) if unread else None,
                       "nominal_known_center_mm": rounded(nominal, 8) if nominal is not None else None},
        "guidance": {"bounds_xyxy": bounds, "grid": list(frame.shape), "orientation": frame.metadata.orientation,
                     "scale_mm": frame.metadata.mm_per_pixel, "mass_marks": markers, "origin_x": origin,
                     "witness_row": row, "witness_halfwidth": width,
                     "clip_x": clips[0]["clip_x"], "clip_mass": clip_mass, "stamp": stamp,
                     "clips": [{"x": c["clip_x"], "halfwidth": c["clip_halfwidth"]} for c in clips],
                     "unread_mass_range": unread,
                     "mass_code_zero": code_zero, "mass_code_step": code_step,
                     "adopted_purpose": purpose,
                     "adopted_clip_index": adopted["clip_index"],
                     "adopted_balance_range_mm": raw_range},
        "legend": "Records actual original mass codes and the directed balance envelope for each given clip.",
    }, planes


def text_option(value, label, choices, *, default):
    if value is None:
        return default
    if not isinstance(value, str) or value not in choices:
        raise InputError(f"{label} must be one of {', '.join(choices)}.")
    return value


def hanging_witness(current, source, options):
    same_grid(current, source)
    guide = options.get("balance_finding")
    bounds = box_for(source, options) if guide is None else checked_box(source, guide.get("bounds_xyxy"))
    if guide is not None and (guide.get("grid") != list(source.shape) or guide.get("orientation") != source.metadata.orientation):
        raise InputError("Choose the saved balance ruler of this original grid.")
    origin, row, width = axis_fields(source, bounds, guide or options)
    minimum = integer(options.get("green_gap", 44), "Minimum live witness color separation", 1, 240)
    light, _ = luminance_from_frame(current)
    candidates = []
    for x in range(origin-width, origin+width+1):
        if current.valid[row, x]:
            r, g, b = map(int, current.rgb[row, x])
            if g-max(r, b) >= minimum:
                candidates.append(native_value(current, light, x, row))
    winner = candidates[0] if len(candidates) == 1 else None
    scale = current.metadata.mm_per_pixel
    directed = (winner["x"]-origin)*scale if winner is not None else None
    saved_range = guide.get("adopted_balance_range_mm") if isinstance(guide, dict) else None
    if saved_range is None or not isinstance(saved_range, dict) or "low" not in saved_range or "high" not in saved_range:
        raise InputError("Choose a saved balance receipt that records its directed balance range.")
    low = value_range(saved_range.get("low"), "Saved directed range lower bound", -100000, 100000)
    high = value_range(saved_range.get("high"), "Saved directed range upper bound", -100000, 100000)
    if high < low:
        raise InputError("The saved directed balance range is reversed.")
    within_range = bool(winner is not None and low <= directed <= high)
    pending = winner is None
    decision = {
        "usable": within_range,
        "reason": ("The live green mark is unreadable or not unique; the hanging proof stays pending and cannot "
                   "use the original photograph as a measurement." if pending else
                   "The calibrated green mark lies inside the saved directed balance range, endpoints included."
                   if within_range else
                   "The calibrated green mark lies outside the saved directed balance range; this finding cannot be verified."),
    }
    outline, coverage, planes = area_planes(current, bounds, [(x, row) for x in range(origin-width, origin+width+1)])
    return {
        "title": "Hanging proof", "annotation": outline,
        "position": {"original_origin_x": origin, "row": row, "observed_balance_mark": winner,
                     "candidates": candidates, "directed_balance_mm": rounded(directed, RANGE_DIGITS) if directed is not None else None,
                     "saved_directed_range_mm": {"low": rounded(low, RANGE_DIGITS), "high": rounded(high, RANGE_DIGITS)},
                     "within_saved_range": within_range, "pending_measurement": pending},
        "decision": decision,
        "statistics": {**coverage, "observed_marks": len(candidates),
                       "native_ruler_pixels": int(current.valid[row, origin-width:origin+width+1].sum()),
                       "absolute_balance_offset_mm": rounded(abs(directed), 8) if directed is not None else None,
                       "directed_balance_mm": rounded(directed, 8) if directed is not None else None,
                       "saved_range_low_mm": rounded(low, 8), "saved_range_high_mm": rounded(high, 8),
                       "within_saved_range": within_range},
        "legend": "Reports the actual live green balance mark against the saved directed balance envelope.",
    }, planes


def native_balance_row(frame, options):
    bounds = box_for(frame, options)
    left, top, right, bottom = bounds
    row = integer(options.get("row", int(round((top+bottom)/2))), "Original native balance row", top, bottom)
    light, _ = luminance_from_frame(frame)
    pix = [native_value(frame, light, x, row) for x in range(left, right+1)]
    outline, coverage, planes = area_planes(frame, [left, row, right, row], [(x, row) for x in range(left, right+1)])
    return {"title": "Native balance row", "annotation": outline, "profile": pix, "statistics": coverage,
            "legend": "Reads each independent source position and original acquisition support."}, planes
