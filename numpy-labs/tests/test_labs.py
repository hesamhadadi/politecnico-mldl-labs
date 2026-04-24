import unittest
from pathlib import Path

from Lab1.lab1_linear_regression import run_lab1
from Lab2.lab2_logistic_regression import run_lab2


class LabsTestCase(unittest.TestCase):
    def test_lab1_regression_outputs(self):
        result = run_lab1(output_dir="outputs/tests")
        self.assertLess(result.mse, 0.2)
        plot_path = Path(result.plot_path)
        self.assertTrue(plot_path.exists())
        plot_path.unlink()

    def test_lab2_classification_outputs(self):
        result = run_lab2(output_dir="outputs/tests")
        self.assertGreater(result.accuracy, 0.9)
        plot_path = Path(result.plot_path)
        self.assertTrue(plot_path.exists())
        plot_path.unlink()


if __name__ == "__main__":
    unittest.main()
