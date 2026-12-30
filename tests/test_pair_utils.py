import unittest

from pair_utils import ordered_pair


class OrderedPairTests(unittest.TestCase):
    def test_orders_numeric_ids_not_lexicographically(self):
        self.assertEqual(ordered_pair("10", "9"), ("9", "10"))

    def test_pair_order_is_symmetric(self):
        self.assertEqual(ordered_pair("3845", "8883"), ordered_pair("8883", "3845"))

    def test_rejects_non_numeric_ids(self):
        with self.assertRaises(ValueError):
            ordered_pair("geneA", "123")


if __name__ == "__main__":
    unittest.main()
