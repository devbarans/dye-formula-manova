import unittest

from manova import linalg


def assert_matrix_close(case, actual, expected, places=9):
    case.assertEqual(linalg.shape(actual), linalg.shape(expected))
    for row_a, row_e in zip(actual, expected):
        for a, e in zip(row_a, row_e):
            case.assertAlmostEqual(a, e, places=places)


class LinalgTest(unittest.TestCase):
    def test_transpose(self):
        self.assertEqual(linalg.transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]])

    def test_add_and_subtract(self):
        a = [[1, 2], [3, 4]]
        b = [[5, 6], [7, 8]]
        self.assertEqual(linalg.add(a, b), [[6, 8], [10, 12]])
        self.assertEqual(linalg.subtract(b, a), [[4, 4], [4, 4]])

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            linalg.add([[1, 2]], [[1], [2]])

    def test_multiply(self):
        a = [[1, 2], [3, 4]]
        b = [[0, 1], [1, 0]]
        self.assertEqual(linalg.multiply(a, b), [[2, 1], [4, 3]])

    def test_outer(self):
        self.assertEqual(linalg.outer([1, 2], [3, 4]), [[3, 4], [6, 8]])

    def test_trace(self):
        self.assertEqual(linalg.trace([[2, 9], [9, 5]]), 7)

    def test_determinant_2x2(self):
        self.assertAlmostEqual(linalg.determinant([[31.6, -15.4], [-15.4, 46.0]]), 1216.44)

    def test_determinant_3x3_with_row_swap(self):
        self.assertAlmostEqual(linalg.determinant([[0, 2, 1], [1, 1, 0], [2, 0, 3]]), -8.0)

    def test_determinant_of_singular_matrix(self):
        self.assertEqual(linalg.determinant([[1, 2], [2, 4]]), 0.0)

    def test_inverse_times_matrix_is_identity(self):
        matrix = [[4, 7, 2], [3, 6, 1], [2, 5, 3]]
        product = linalg.multiply(matrix, linalg.inverse(matrix))
        assert_matrix_close(self, product, linalg.identity(3))

    def test_inverse_of_singular_matrix_raises(self):
        with self.assertRaises(ValueError):
            linalg.inverse([[1, 2], [2, 4]])


if __name__ == "__main__":
    unittest.main()
