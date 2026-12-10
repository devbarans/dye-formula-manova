import os
import unittest

from manova import analysis, linalg
from manova.dataset import load_groups
from tests.test_linalg import assert_matrix_close

DATA_PATH = os.path.join(os.path.dirname(__file__), os.pardir, "data", "dye_formulas.csv")


class DatasetTest(unittest.TestCase):
    def test_loads_three_groups_of_five(self):
        variables, groups = load_groups(DATA_PATH)
        self.assertEqual(variables, ["x1", "x2"])
        self.assertEqual(list(groups), ["A", "B", "C"])
        self.assertEqual([len(rows) for rows in groups.values()], [5, 5, 5])

    def test_column_totals_match_the_notes(self):
        _, groups = load_groups(DATA_PATH)
        totals = {label: [sum(col) for col in zip(*rows)] for label, rows in groups.items()}
        self.assertEqual(totals, {"A": [37, 97], "B": [27, 74], "C": [47, 125]})


class DyeFormulaManovaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, groups = load_groups(DATA_PATH)
        cls.result = analysis.run_manova(groups, alpha=0.05)

    def test_group_and_grand_means(self):
        assert_matrix_close(self, self.result.means, [[7.4, 19.4], [5.4, 14.8], [9.4, 25.0]])
        assert_matrix_close(self, [self.result.grand_mean], [[7.4, 296 / 15]])

    def test_between_matrix(self):
        assert_matrix_close(self, self.result.between, [[40.0, 102.0], [102.0, 3914 / 15]])

    def test_within_matrix(self):
        assert_matrix_close(self, self.result.within, [[31.6, -15.4], [-15.4, 46.0]])

    def test_total_equals_sscp_around_grand_mean(self):
        _, groups = load_groups(DATA_PATH)
        rows = [row for sample in groups.values() for row in sample]
        assert_matrix_close(self, self.result.total, analysis.sscp(rows, self.result.grand_mean))

    def test_group_covariance_matrices(self):
        expected = [
            [[4.3, -3.7], [-3.7, 4.3]],
            [[1.3, -0.15], [-0.15, 3.7]],
            [[2.3, 0.0], [0.0, 3.5]],
        ]
        for actual, wanted in zip(self.result.group_covariances, expected):
            assert_matrix_close(self, actual, wanted)

    def test_pooled_covariance_is_within_over_n_minus_g(self):
        assert_matrix_close(self, self.result.pooled_covariance, linalg.scale(self.result.within, 1 / 12))

    def test_pooled_covariance_is_weighted_group_average(self):
        weighted = linalg.zeros(2, 2)
        for size, cov in zip(self.result.sizes, self.result.group_covariances):
            weighted = linalg.add(weighted, linalg.scale(cov, (size - 1) / 12))
        assert_matrix_close(self, self.result.pooled_covariance, weighted)

    def test_determinants_and_wilks_lambda(self):
        self.assertAlmostEqual(self.result.det_within, 1216.44, places=6)
        self.assertAlmostEqual(self.result.det_total, 14476.866666667, places=6)
        self.assertAlmostEqual(self.result.wilks, 1216.44 / 14476.866666667, places=9)

    def test_exact_f_for_two_variables(self):
        root = self.result.wilks ** 0.5
        self.assertAlmostEqual(self.result.f_statistic, (1 - root) / root * 11 / 2, places=9)
        self.assertEqual((self.result.df1, self.result.df2), (4, 22.0))
        self.assertAlmostEqual(self.result.f_statistic, 13.4738, places=4)

    def test_null_hypothesis_is_rejected(self):
        self.assertGreater(self.result.f_statistic, self.result.f_critical)
        self.assertLess(self.result.p_value, 0.001)
        self.assertTrue(self.result.reject_null)

    def test_bartlett_chi_square_agrees(self):
        self.assertEqual(self.result.bartlett_df, 4)
        self.assertGreater(self.result.bartlett_chi2, self.result.chi2_critical)

    def test_both_characteristics_differ_univariately(self):
        tests = analysis.univariate_tests(self.result)
        self.assertAlmostEqual(tests[0].f_statistic, 20 / (31.6 / 12), places=9)
        self.assertAlmostEqual(tests[1].f_statistic, (3914 / 30) / (46 / 12), places=9)
        self.assertTrue(all(test.significant for test in tests))

    def test_bonferroni_intervals(self):
        intervals = analysis.bonferroni_intervals(self.result)
        self.assertEqual(len(intervals), 6)
        flagged = {(i.first, i.second, i.variable) for i in intervals if i.significant}
        self.assertEqual(flagged, {("A", "B", 1), ("A", "C", 1), ("B", "C", 0), ("B", "C", 1)})


class SyntheticManovaTest(unittest.TestCase):
    def test_identical_groups_give_lambda_of_one(self):
        sample = [[1.0, 2.0], [2.0, 1.0], [3.0, 5.0], [4.0, 3.0]]
        result = analysis.run_manova({"a": sample, "b": list(sample)})
        self.assertAlmostEqual(result.wilks, 1.0)
        self.assertAlmostEqual(result.f_statistic, 0.0)
        self.assertFalse(result.reject_null)

    def test_rao_f_is_exact_for_two_groups(self):
        f_statistic, df1, df2 = analysis.rao_f(0.5, p=3, g=2, n_total=20)
        self.assertEqual((df1, df2), (3, 16.0))
        self.assertAlmostEqual(f_statistic, 0.5 / 0.5 * 16 / 3)

    def test_rejects_single_group(self):
        with self.assertRaises(ValueError):
            analysis.run_manova({"a": [[1.0, 2.0], [2.0, 3.0]]})

    def test_rejects_ragged_observations(self):
        with self.assertRaises(ValueError):
            analysis.run_manova({"a": [[1.0, 2.0], [2.0]], "b": [[1.0, 2.0], [3.0, 1.0]]})


if __name__ == "__main__":
    unittest.main()
