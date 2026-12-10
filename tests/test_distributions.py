import unittest

from manova import distributions as dist


class CriticalValueTest(unittest.TestCase):
    def test_f_critical_values_match_tables(self):
        self.assertAlmostEqual(dist.f_ppf(0.95, 2, 12), 3.8853, places=4)
        self.assertAlmostEqual(dist.f_ppf(0.95, 4, 22), 2.8167, places=4)
        self.assertAlmostEqual(dist.f_ppf(0.99, 4, 22), 4.3134, places=4)

    def test_t_critical_values_match_tables(self):
        self.assertAlmostEqual(dist.t_ppf(0.975, 12), 2.1788, places=4)
        self.assertAlmostEqual(dist.t_ppf(0.975, 30), 2.0423, places=4)
        self.assertAlmostEqual(dist.t_ppf(0.025, 12), -2.1788, places=4)

    def test_chi_square_critical_values_match_tables(self):
        self.assertAlmostEqual(dist.chi2_ppf(0.95, 4), 9.4877, places=4)
        self.assertAlmostEqual(dist.chi2_ppf(0.95, 1), 3.8415, places=4)


class CdfTest(unittest.TestCase):
    def test_regularized_beta_bounds_and_symmetry(self):
        self.assertEqual(dist.regularized_beta(0.0, 2, 3), 0.0)
        self.assertEqual(dist.regularized_beta(1.0, 2, 3), 1.0)
        self.assertAlmostEqual(dist.regularized_beta(0.5, 4, 4), 0.5)

    def test_regularized_beta_closed_form(self):
        x = 0.3
        self.assertAlmostEqual(dist.regularized_beta(x, 1, 1), x)
        self.assertAlmostEqual(dist.regularized_beta(x, 2, 1), x * x)

    def test_f_cdf_and_sf_sum_to_one(self):
        self.assertAlmostEqual(dist.f_cdf(2.5, 4, 22) + dist.f_sf(2.5, 4, 22), 1.0)

    def test_t_cdf_is_symmetric(self):
        self.assertAlmostEqual(dist.t_cdf(0.0, 7), 0.5)
        self.assertAlmostEqual(dist.t_cdf(1.3, 7) + dist.t_cdf(-1.3, 7), 1.0)

    def test_chi_square_with_two_df_is_exponential(self):
        self.assertAlmostEqual(dist.chi2_sf(3.0, 2), 0.22313016014842982)

    def test_invalid_probability_is_rejected(self):
        with self.assertRaises(ValueError):
            dist.f_ppf(1.0, 2, 12)


if __name__ == "__main__":
    unittest.main()
