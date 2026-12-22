import unittest
from calculator import mean


class MeanTests(unittest.TestCase):
    def test_integers(self):
        self.assertEqual(mean([2, 4, 6]), 4)

    def test_fraction(self):
        self.assertEqual(mean([1, 2]), 1.5)

    def test_negative(self):
        self.assertEqual(mean([-2, -4]), -3)

    def test_empty(self):
        with self.assertRaises(ValueError):
            mean([])


if __name__ == '__main__':
    unittest.main()
