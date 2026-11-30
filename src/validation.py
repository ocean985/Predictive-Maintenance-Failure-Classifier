"""
CS 480 Final Project - Predictive Maintenance Failure Classifier
Plausibility checks for the sensor readings before they reach the model.

Why this exists:
A Random Forest cannot extrapolate. Asked about conditions it never saw during
training it does not fail loudly, it just reuses the nearest leaf it was grown
from and returns a confident looking probability anyway. The web form currently
accepts an air temperature anywhere from 250 K to 400 K, while every one of the
10,000 training rows sits between 295.3 K and 304.5 K. A 400 K reading (127 C,
a machine well past melting) comes back as an 18% failure probability, which the
page then presents as a reassuring "No Failure Detected".

So this module answers one question for the caller: is this set of readings
something the model may reasonably be asked about? Three answers are possible -
the readings are normal, they are outside the trained envelope and the answer
should be qualified, or they break a physical constraint and no prediction
should be offered at all.

The refusal tier checks signs, finiteness and the ordering of the two
temperatures. It deliberately sets no upper limits of its own, because the only
defensible ceiling is "further from the data than the model can speak to", and
the caution tier already measures that. So an absurd-but-correctly-signed
reading comes back as a flagged prediction rather than a refusal.
"""

import math

# ── Observed training ranges ─────────────────────────────────────────────────
# Full min/max over all 10,000 rows of data/ai4i2020.csv, the same file
# train_model.py fits on. Deliberately the outright extremes rather than
# percentiles: anything outside these is a value the model has genuinely never
# been shown, which is exactly the condition we want to flag.
# tests/test_validation.py recomputes these from the CSV and fails if the
# numbers here ever drift away from the dataset.
TRAINING_RANGES = {
    "air_temp":     (295.3, 304.5),
    "process_temp": (305.7, 313.8),
    "rpm":          (1168.0, 2886.0),
    "torque":       (3.8, 76.6),
    "tool_wear":    (0.0, 253.0),
}

# The process temperature is the workpiece, heated by the cutting itself, so it
# always runs hotter than the surrounding air. Across all 10,000 rows this gap
# stays inside the window below and never once comes close to zero, so a
# non-positive gap is a sign the two fields were swapped or mistyped.
TEMP_DELTA_RANGE = (7.6, 12.1)

# Checking the five readings one at a time is not enough, because torque and
# speed trade off against each other (they correlate at -0.875 in the dataset).
# That leaves the corners of the box empty: 76.6 Nm at 2886 rpm is inside both
# individual ranges, yet it is 23,150 W of mechanical power, 2.2 times anything
# the model has ever seen.
#
# Power is also how the dataset itself defines one of its failure modes - the
# PWF column - so it is the natural second cross-field check alongside the
# temperature gap. Bounds are the observed extremes (1148.4 - 10469.9 W) rounded
# outward to whole watts, so that no real training row sits outside them.
POWER_RANGE = (1148.0, 10470.0)

MACHINE_TYPES = ("L", "M", "H")

# Same wording the form uses, so a warning names the field the operator filled in.
LABELS = {
    "air_temp":     "Air temperature",
    "process_temp": "Process temperature",
    "rpm":          "Rotational speed",
    "torque":       "Torque",
    "tool_wear":    "Tool wear",
}

UNITS = {
    "air_temp":     "K",
    "process_temp": "K",
    "rpm":          "rpm",
    "torque":       "Nm",
    "tool_wear":    "min",
}


def check_inputs(values):
    """
    Decide whether the model can be trusted on these readings.

    values: dict with key "type" plus the five numeric feature names.

    Returns a dict with:
        status    "ok"           inside every observed training range
                  "caution"      possible, but outside what the model was trained on
                  "implausible"  cannot describe a real running machine
        messages  list of plain English strings explaining the status
    """
    refusals = _implausible_reasons(values)
    if refusals:
        return {"status": "implausible", "messages": refusals}

    warnings = _out_of_range_warnings(values)
    if warnings:
        return {"status": "caution", "messages": warnings}

    return {"status": "ok", "messages": []}


def _implausible_reasons(values):
    """Hard violations: readings that no working machine could produce."""
    reasons = []

    if values.get("type") not in MACHINE_TYPES:
        reasons.append(f"Machine type must be one of {', '.join(MACHINE_TYPES)}.")

    # Collected separately because the cross-field checks further down can only
    # run on readings that are present and numeric.
    readings = {}
    for name in TRAINING_RANGES:
        raw = values.get(name)
        if raw is None:
            reasons.append(f"{LABELS[name]} is missing.")
            continue
        try:
            reading = float(raw)
        except (TypeError, ValueError):
            reasons.append(f"{LABELS[name]} must be a number.")
            continue
        if not math.isfinite(reading):
            reasons.append(f"{LABELS[name]} must be a finite number.")
            continue
        readings[name] = reading

    # Kelvin is measured from absolute zero, so a reading at or below 0 is not a
    # temperature at all.
    for name in ("air_temp", "process_temp"):
        if name in readings and readings[name] <= 0:
            reasons.append(f"{LABELS[name]} must be above absolute zero.")

    # Torque and elapsed tool wear are magnitudes; a negative one is a typo.
    for name in ("torque", "tool_wear"):
        if name in readings and readings[name] < 0:
            reasons.append(f"{LABELS[name]} cannot be negative.")

    # A stopped spindle has no cutting process to fail. Every training row was
    # recorded while the machine was turning, the slowest at 1168 rpm, so the
    # model has no basis for an answer here.
    if "rpm" in readings and readings["rpm"] <= 0:
        reasons.append(
            "Rotational speed must be above zero; a stopped machine has no "
            "cutting process to assess."
        )

    # Rounded to sensor precision for the same reason as the gap check below:
    # without it a 0.04 K difference counts as "hotter" and escapes this refusal,
    # even though both sensors would have reported the same 0.1 K reading.
    if "air_temp" in readings and "process_temp" in readings:
        if round(readings["process_temp"] - readings["air_temp"], 1) <= 0:
            reasons.append(
                "Process temperature must be higher than air temperature; the "
                "workpiece is heated by the machine, so it is never cooler than "
                "the surrounding air."
            )

    return reasons


def _out_of_range_warnings(values):
    """
    Readings that are physically possible but were never seen in training.

    Only called once _implausible_reasons has come back empty, so every reading
    is known to be present, numeric and finite.
    """
    warnings = []

    for name, (low, high) in TRAINING_RANGES.items():
        reading = float(values[name])
        if reading < low or reading > high:
            warnings.append(
                f"{LABELS[name]} of {_tidy(reading)} {UNITS[name]} is outside the "
                f"range the model was trained on "
                f"({_tidy(low)}-{_tidy(high)} {UNITS[name]})."
            )

    # Both temperatures are recorded to one decimal place, and subtracting two
    # such floats leaves noise in the last bits. Nine real rows of the dataset
    # come out at 7.59999999999996 rather than 7.6, which without this rounding
    # get reported as "7.6 K gap is outside the trained range (7.6-12.1 K)".
    # Rounding to the precision the sensors actually report drops that noise. It
    # does also let a genuine 7.56 K gap through, but 0.05 K is finer than these
    # sensors resolve, so there is no real reading in that margin to miss.
    delta = round(float(values["process_temp"]) - float(values["air_temp"]), 1)
    low, high = TEMP_DELTA_RANGE
    if delta < low or delta > high:
        warnings.append(
            f"The {_tidy(delta)} K gap between process and air temperature is "
            f"outside the trained range ({_tidy(low)}-{_tidy(high)} K)."
        )

    # Mechanical power, the other quantity that only exists across two fields.
    # Torque is in Nm and speed in rpm, so rpm converts to radians per second
    # before multiplying: P = torque * 2*pi*rpm/60.
    power = float(values["torque"]) * 2 * math.pi * float(values["rpm"]) / 60
    low, high = POWER_RANGE
    if power < low or power > high:
        warnings.append(
            f"The combination of {_tidy(float(values['torque']))} Nm at "
            f"{_tidy(float(values['rpm']))} rpm is {power:,.0f} W of power, "
            f"outside the trained range ({low:,.0f}-{high:,.0f} W), even though "
            f"each reading on its own is in range."
        )

    return warnings


def _tidy(number):
    # A warning aimed at an operator reads better as "1168 rpm" than "1168.0 rpm",
    # and :g also hides the float noise in subtractions like 308.6 - 298.1.
    return f"{number:g}"
