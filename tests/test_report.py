import os
import subprocess
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)


class CommandLineTest(unittest.TestCase):
    def run_main(self, *args):
        completed = subprocess.run(
            [sys.executable, "main.py", *args],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        return completed.stdout

    def test_report_contains_decision_and_matrices(self):
        output = self.run_main()
        self.assertIn("H0 RED edilir", output)
        self.assertIn("Λ = |W| / |B + W| = 0.084026", output)
        self.assertIn("S_pooled", output)
        self.assertIn("Farklılığa neden olan karakteristik(ler): x1, x2", output)

    def test_alpha_option_changes_critical_value(self):
        self.assertIn("F_tablo(α = 0.01) = 4.3134", self.run_main("--alpha", "0.01"))


if __name__ == "__main__":
    unittest.main()
