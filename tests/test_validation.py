"""
CS 480 Final Project - Predictive Maintenance Failure Classifier
Tests for src/validation.py.

Uses only the standard library so the suite adds nothing to requirements.txt.

Run from the project root:
    python -m unittest discover -s tests
"""

import math
import sys
import unittest
from pathlib import Path

# The project is a set of plain scripts rather than an installed package, so the
# src folder has to go on the path before validation can be imported.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import validation

DATA_FILE = ROOT / "data" / "ai4i2020.csv"

# A row from the middle of the dataset: every reading sits inside its trained
# range and the two temperatures are 10.5 K apart, which is the normal gap.
NORMAL = {
    "type":         "L",
    "air_temp":     298.1,
    "process_temp": 308.6,
    "rpm":          1551.0,
    "torque":       42.8,
    "tool_wear":    108.0,
}


def readings(**overrides):
    """A copy of NORMAL with specific fields replaced."""
    values = dict(NORMAL)
    values.update(overrides)
    return values


class NormalReadings(unittest.TestCase):

    def test_realistic_row_is_ok(self):
        result = validation.check_inputs(NORMAL)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["messages"], [])

    def test_every_machine_type_is_accepted(self):
        for machine_type in ("L", "M", "H"):
            with self.subTest(machine_type=machine_type):
                result = validation.check_inputs(readings(type=machine_type))
                self.assertEqual(result["status"], "ok")

    def test_readings_exactly_on_the_lower_bound_are_ok(self):
        # Boundaries are inclusive, so the recorded minimum must still pass.
        # Minimum torque and minimum speed are left out for the same reason the
        # upper-bound test leaves out their maxima: together they are 465 W and
        # no such machine appears in the data.
        result = validation.check_inputs(readings(
            air_temp=295.3, process_temp=305.7, tool_wear=0.0,
        ))
        self.assertEqual(result["status"], "ok", result["messages"])

    def test_minimum_speed_at_a_realistic_torque_is_ok(self):
        result = validation.check_inputs(readings(rpm=1168.0, torque=20.0))
        self.assertEqual(result["status"], "ok", result["messages"])

    def test_the_real_minimum_power_row_is_ok(self):
        # The dataset's lowest torque, 3.8 Nm, occurs on exactly one row and is
        # paired with its highest speed, 2886 rpm. That row is the 1148.4 W
        # minimum the POWER_RANGE floor is taken from, so it must pass.
        result = validation.check_inputs(readings(rpm=2886.0, torque=3.8))
        self.assertEqual(result["status"], "ok", result["messages"])

    def test_readings_exactly_on_the_upper_bound_are_ok(self):
        # Maximum torque and maximum speed are deliberately NOT tested together:
        # they trade off, so that corner is 23 kW and does not occur in the data.
        # OutsideTrainedRange covers it as the power warning it should produce.
        result = validation.check_inputs(readings(
            air_temp=304.5, process_temp=313.8, tool_wear=253.0,
        ))
        self.assertEqual(result["status"], "ok", result["messages"])

    def test_maximum_speed_at_a_realistic_torque_is_ok(self):
        result = validation.check_inputs(readings(rpm=2886.0, torque=20.0))
        self.assertEqual(result["status"], "ok", result["messages"])

    def test_maximum_torque_at_a_realistic_speed_is_ok(self):
        # 10,428 W, just inside the 10,470 W ceiling.
        result = validation.check_inputs(readings(rpm=1300.0, torque=76.6))
        self.assertEqual(result["status"], "ok", result["messages"])


class OutsideTrainedRange(unittest.TestCase):
    """
    Physically possible readings the model has never seen. These must warn
    rather than refuse, because the machine could really be in this state.
    """

    def test_rpm_above_trained_range_warns(self):
        result = validation.check_inputs(readings(rpm=4000.0))
        self.assertEqual(result["status"], "caution")
        self.assertIn("Rotational speed", " ".join(result["messages"]))

    def test_rpm_below_trained_range_warns(self):
        result = validation.check_inputs(readings(rpm=500.0))
        self.assertEqual(result["status"], "caution")

    def test_torque_above_trained_range_warns(self):
        result = validation.check_inputs(readings(torque=200.0))
        self.assertEqual(result["status"], "caution")
        self.assertIn("Torque", " ".join(result["messages"]))

    def test_zero_torque_warns_rather_than_refusing(self):
        # An unloaded spindle is possible, just never recorded in training, and
        # it is the case the unguarded model called a 46% failure risk.
        result = validation.check_inputs(readings(torque=0.0))
        self.assertEqual(result["status"], "caution")

    def test_tool_wear_above_trained_range_warns(self):
        result = validation.check_inputs(readings(tool_wear=400.0))
        self.assertEqual(result["status"], "caution")
        self.assertIn("Tool wear", " ".join(result["messages"]))

    def test_overheated_machine_warns(self):
        # The headline case: 400 K air is 96 K past anything in training, and the
        # unguarded model answered "no failure" at 18%. Process temperature is
        # raised with it so this trips the range check, not the physics check.
        result = validation.check_inputs(readings(air_temp=400.0, process_temp=410.0))
        self.assertEqual(result["status"], "caution")
        self.assertIn("Air temperature", " ".join(result["messages"]))

    def test_temperature_gap_too_wide_warns(self):
        # Both temperatures are individually in range; only their 13.9 K gap is not.
        result = validation.check_inputs(readings(air_temp=298.1, process_temp=312.0))
        self.assertEqual(result["status"], "caution")
        self.assertIn("gap", " ".join(result["messages"]))

    def test_gap_check_keeps_sensor_level_precision(self):
        # A 12.4 K gap is only 0.3 K past the bound, so it survives rounding to
        # one decimal but would be erased by rounding to whole kelvin. Pins the
        # precision of the round() in the gap check, not just its noise handling.
        result = validation.check_inputs(readings(air_temp=298.0, process_temp=310.4))
        self.assertEqual(result["status"], "caution")
        self.assertIn("12.4", " ".join(result["messages"]))

    def test_temperature_gap_too_narrow_warns(self):
        result = validation.check_inputs(readings(air_temp=304.0, process_temp=306.0))
        self.assertEqual(result["status"], "caution")
        self.assertIn("gap", " ".join(result["messages"]))

    def test_temperature_gap_at_the_float_boundary_is_not_flagged(self):
        # Regression, using a real dataset row: 310.2 - 302.6 evaluates to
        # 7.59999999999996, a hair under the 7.6 bound, so this pair used to be
        # flagged with the self-contradictory message "7.6 K gap is outside the
        # trained range (7.6-12.1 K)".
        result = validation.check_inputs(readings(air_temp=302.6, process_temp=310.2))
        self.assertEqual(result["status"], "ok", result["messages"])

    def test_widest_real_temperature_gap_is_not_flagged(self):
        # The same problem at the top end: 310.0 - 297.9 evaluates to
        # 12.10000000000002, a hair over the 12.1 bound.
        result = validation.check_inputs(readings(air_temp=297.9, process_temp=310.0))
        self.assertEqual(result["status"], "ok", result["messages"])

    def test_impossible_torque_and_speed_pairing_warns(self):
        # Both readings are individually at their trained maximum, but together
        # they are 23,150 W against a trained ceiling of 10,470 W. Without the
        # power check this combination passed as "ok" with no message at all.
        result = validation.check_inputs(readings(rpm=2886.0, torque=76.6))
        self.assertEqual(result["status"], "caution")
        message = " ".join(result["messages"])
        self.assertIn("power", message)
        self.assertIn("23,150", message)
        # Each reading must be reported against its own unit, otherwise the two
        # could be swapped into "2886 Nm at 76.6 rpm" without a test noticing.
        self.assertIn("76.6 Nm", message)
        self.assertIn("2886 rpm", message)

    def test_power_below_trained_range_warns(self):
        # 3.8 Nm at 1168 rpm is 465 W, under the 1,148 W floor, though both
        # readings are exactly the dataset minimum.
        result = validation.check_inputs(readings(rpm=1168.0, torque=3.8))
        self.assertEqual(result["status"], "caution")
        self.assertIn("power", " ".join(result["messages"]))

    def test_air_temperature_alone_out_of_range_names_air_temperature(self):
        # Air out of range while process and the gap stay inside theirs, so only
        # one message is produced. Without this, a swap of the two temperature
        # labels would go unnoticed - every other case moves both together.
        result = validation.check_inputs(readings(air_temp=295.0, process_temp=306.0))
        self.assertEqual(result["status"], "caution")
        self.assertEqual(len(result["messages"]), 1, result["messages"])
        self.assertIn("Air temperature", result["messages"][0])

    def test_process_temperature_alone_out_of_range_names_process_temperature(self):
        result = validation.check_inputs(readings(air_temp=304.0, process_temp=314.0))
        self.assertEqual(result["status"], "caution")
        self.assertEqual(len(result["messages"]), 1, result["messages"])
        self.assertIn("Process temperature", result["messages"][0])

    def test_every_violation_is_reported_not_just_the_first(self):
        # Pins the "list of messages" contract: three independent features are
        # out of range, so all three must be named for the operator.
        result = validation.check_inputs(readings(rpm=4000.0, torque=200.0, tool_wear=400.0))
        self.assertEqual(result["status"], "caution")
        message = " ".join(result["messages"])
        for label in ("Rotational speed", "Torque", "Tool wear"):
            self.assertIn(label, message)

    def test_warning_text_names_the_trained_range(self):
        result = validation.check_inputs(readings(tool_wear=400.0))
        message = " ".join(result["messages"])
        self.assertIn("400", message)
        self.assertIn("253", message)


class ImpossibleReadings(unittest.TestCase):
    """Readings no running machine could produce; no prediction should follow."""

    def test_stopped_machine_is_refused(self):
        result = validation.check_inputs(readings(rpm=0.0))
        self.assertEqual(result["status"], "implausible")
        self.assertIn("Rotational speed", " ".join(result["messages"]))

    def test_negative_rpm_is_refused(self):
        result = validation.check_inputs(readings(rpm=-100.0))
        self.assertEqual(result["status"], "implausible")

    def test_negative_torque_is_refused(self):
        result = validation.check_inputs(readings(torque=-5.0))
        self.assertEqual(result["status"], "implausible")

    def test_negative_tool_wear_is_refused(self):
        result = validation.check_inputs(readings(tool_wear=-1.0))
        self.assertEqual(result["status"], "implausible")

    def test_process_cooler_than_air_is_refused(self):
        result = validation.check_inputs(readings(air_temp=350.0, process_temp=250.0))
        self.assertEqual(result["status"], "implausible")
        self.assertIn("Process temperature", " ".join(result["messages"]))

    def test_equal_temperatures_are_refused(self):
        # The gap is never zero in the data, so equality means swapped fields.
        result = validation.check_inputs(readings(air_temp=300.0, process_temp=300.0))
        self.assertEqual(result["status"], "implausible")

    def test_temperature_difference_below_sensor_precision_is_refused(self):
        # 0.04 K is finer than these sensors resolve, so both would have read
        # 300.0. Treating it as "process is hotter" would let it escape the
        # refusal on a rounding artefact.
        result = validation.check_inputs(readings(air_temp=300.0, process_temp=300.04))
        self.assertEqual(result["status"], "implausible")
        self.assertIn("Process temperature", " ".join(result["messages"]))

    def test_every_refusal_is_reported_not_just_the_first(self):
        # Same contract as the caution tier: two unrelated hard violations must
        # both be named.
        result = validation.check_inputs(readings(type="X", rpm=0.0))
        self.assertEqual(result["status"], "implausible")
        message = " ".join(result["messages"])
        self.assertIn("Machine type", message)
        self.assertIn("Rotational speed", message)

    def test_temperature_at_absolute_zero_is_refused(self):
        result = validation.check_inputs(readings(air_temp=0.0, process_temp=10.0))
        self.assertEqual(result["status"], "implausible")

    def test_unknown_machine_type_is_refused(self):
        result = validation.check_inputs(readings(type="X"))
        self.assertEqual(result["status"], "implausible")

    def test_lowercase_machine_type_is_refused(self):
        # app.py upper-cases the form value before calling, so reaching here
        # lowercase means the caller skipped that step.
        result = validation.check_inputs(readings(type="l"))
        self.assertEqual(result["status"], "implausible")

    def test_not_a_number_is_refused(self):
        result = validation.check_inputs(readings(torque="abc"))
        self.assertEqual(result["status"], "implausible")
        self.assertIn("must be a number", " ".join(result["messages"]))

    def test_nan_is_refused(self):
        result = validation.check_inputs(readings(torque=float("nan")))
        self.assertEqual(result["status"], "implausible")

    def test_infinity_is_refused(self):
        result = validation.check_inputs(readings(rpm=math.inf))
        self.assertEqual(result["status"], "implausible")

    def test_missing_reading_is_refused(self):
        values = dict(NORMAL)
        del values["torque"]
        result = validation.check_inputs(values)
        self.assertEqual(result["status"], "implausible")
        self.assertIn("missing", " ".join(result["messages"]))

    def test_empty_dict_is_refused_without_crashing(self):
        # Only a dict is contemplated; app.py always builds one. A non-dict such
        # as None raises AttributeError rather than being refused, which is left
        # as-is rather than defended against a caller that cannot occur.
        result = validation.check_inputs({})
        self.assertEqual(result["status"], "implausible")

    def test_impossible_beats_merely_unseen(self):
        # Both problems at once: the refusal must win so the caller never shows
        # a probability for a machine that cannot exist.
        result = validation.check_inputs(readings(air_temp=390.0, process_temp=250.0))
        self.assertEqual(result["status"], "implausible")


@unittest.skipUnless(DATA_FILE.exists(), "data/ai4i2020.csv is not present")
class RangesMatchTheDataset(unittest.TestCase):
    """
    The bounds in validation.py are written out as constants so that serving a
    prediction does not mean re-reading a 10,000 row CSV. This test is what keeps
    those constants honest: it recomputes them from the dataset train_model.py
    fits on, so the two can never quietly disagree.
    """

    @classmethod
    def setUpClass(cls):
        import pandas as pd

        cls.df = pd.read_csv(DATA_FILE).rename(columns={
            "Air temperature [K]":     "air_temp",
            "Process temperature [K]": "process_temp",
            "Rotational speed [rpm]":  "rpm",
            "Torque [Nm]":             "torque",
            "Tool wear [min]":         "tool_wear",
            "Type":                    "type",
        })

    def test_feature_bounds_match_the_csv(self):
        for name, (low, high) in validation.TRAINING_RANGES.items():
            with self.subTest(feature=name):
                self.assertAlmostEqual(low, self.df[name].min(), places=1)
                self.assertAlmostEqual(high, self.df[name].max(), places=1)

    def test_temperature_gap_bounds_match_the_csv(self):
        gap = self.df["process_temp"] - self.df["air_temp"]
        low, high = validation.TEMP_DELTA_RANGE
        self.assertAlmostEqual(low, gap.min(), places=1)
        self.assertAlmostEqual(high, gap.max(), places=1)

    def test_power_bounds_bracket_the_csv(self):
        # Rounded outward to whole watts, so these are asserted as bounds rather
        # than as the exact extremes: the real span is 1148.4 - 10469.9 W.
        power = self.df["torque"] * 2 * math.pi * self.df["rpm"] / 60
        low, high = validation.POWER_RANGE
        self.assertLessEqual(low, power.min())
        self.assertGreaterEqual(high, power.max())
        # Still tight: loose bounds would defeat the point of the check.
        self.assertAlmostEqual(low, power.min(), delta=1.0)
        self.assertAlmostEqual(high, power.max(), delta=1.0)

    def test_machine_types_match_the_csv(self):
        self.assertEqual(set(validation.MACHINE_TYPES), set(self.df["type"].unique()))

    def test_no_training_row_would_be_flagged(self):
        # Every row the model was fitted on must pass the guard, otherwise the
        # bounds are wrong. Sweeping all 10,000 rather than a sample is what
        # caught the floating point error in the temperature gap check, which
        # only affected 9 of them.
        for row in self.df.to_dict("records"):
            result = validation.check_inputs(row)
            if result["status"] != "ok":
                self.fail(
                    f"training row was flagged as {result['status']}: "
                    f"{result['messages']}"
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
