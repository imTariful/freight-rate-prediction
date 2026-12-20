"""Integration checks, run after python run.py from the repository root."""
import unittest

import numpy as np
import pandas as pd

from model import FreightModel
from run import DATA, read_loads


class SubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = FreightModel().fit(read_loads("train_test.csv"))
        cls.future = read_loads("validation.csv")

    def test_template_alignment(self):
        template = pd.read_csv(DATA / "validation_predictions_template.csv")
        actual = pd.read_csv("validation_predictions.csv")
        self.assertEqual(list(actual.columns), ["load_id", "predicted_rate"])
        self.assertEqual(len(actual), 12000)
        self.assertTrue(actual.load_id.is_unique)
        pd.testing.assert_series_equal(actual.load_id, template.load_id)
        shuffled = self.future.sample(frac=1, random_state=42)
        by_id = pd.Series(self.model.predict(shuffled), index=shuffled.load_id)
        np.testing.assert_allclose(actual.predicted_rate, actual.load_id.map(by_id).round(2))

    def test_chart_uses_same_estimator(self):
        chart = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])
        rates = self.model.predict(chart.drop(columns="predicted_rate"))
        self.assertEqual(len(chart), 31)
        np.testing.assert_allclose(chart.predicted_rate, rates.round(2))

    def test_missing_values_and_unknown_city(self):
        sample = self.future.head(3).copy()
        sample["pickup"] = "Unknown"
        sample["weight"] = [np.nan, -30000, 0]
        sample["market_index"] = np.nan
        rates = self.model.predict(sample)
        self.assertTrue((np.isfinite(rates) & (rates > 0)).all())
        sample["quote_signal"] = 999
        sample["load_id"] = "Ignored"
        sample["weight"] = sample.weight.abs()
        np.testing.assert_allclose(rates, self.model.predict(sample))


if __name__ == "__main__":
    unittest.main()
