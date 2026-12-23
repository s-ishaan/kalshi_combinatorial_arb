"""
Unit tests for book.py (OrderBook, Canonical YES mapping, price aggregation).
"""
import unittest
from book import OrderBook, ContractType, Side, BookLevel


class TestOrderBook(unittest.TestCase):
    def test_direct_yes_ask(self):
        book = OrderBook(num_outcomes=2)
        book.add_direct_yes_ask(outcome_idx=0, price=0.40, quantity=50.0)
        asks = book.get_canonical_asks()
        self.assertEqual(len(asks), 1)
        self.assertEqual(asks[0].outcome_idx, 0)
        self.assertEqual(asks[0].price, 0.40)
        self.assertEqual(asks[0].quantity, 50.0)

    def test_synthetic_no_bid_mapping(self):
        """A NO bid at 0.65 must map to a canonical YES ask at 0.35."""
        book = OrderBook(num_outcomes=2)
        book.add_synthetic_no_bid(outcome_idx=1, no_bid_price=0.65, quantity=100.0)
        asks = book.get_canonical_asks()
        self.assertEqual(len(asks), 1)
        self.assertEqual(asks[0].outcome_idx, 1)
        self.assertAlmostEqual(asks[0].price, 0.35, places=4)
        self.assertEqual(asks[0].quantity, 100.0)

    def test_same_price_aggregation(self):
        """Direct YES ask at 0.40 and synthetic NO bid at 0.60 must aggregate."""
        book = OrderBook(num_outcomes=2)
        book.add_direct_yes_ask(outcome_idx=0, price=0.40, quantity=30.0)
        book.add_order(
            outcome_idx=0,
            contract_type=ContractType.NO,
            side=Side.BID,
            price=0.60,  # 1.0 - 0.60 = 0.40
            quantity=70.0,
        )
        asks = book.get_canonical_asks()
        self.assertEqual(len(asks), 1)
        self.assertEqual(asks[0].price, 0.40)
        self.assertEqual(asks[0].quantity, 100.0)

    def test_deterministic_sorting(self):
        """Canonical asks must be sorted by outcome_idx then price."""
        book = OrderBook(num_outcomes=2)
        book.add_direct_yes_ask(outcome_idx=1, price=0.50, quantity=10.0)
        book.add_direct_yes_ask(outcome_idx=0, price=0.60, quantity=20.0)
        book.add_direct_yes_ask(outcome_idx=0, price=0.30, quantity=15.0)

        asks = book.get_canonical_asks()
        expected = [
            (0, 0.30),
            (0, 0.60),
            (1, 0.50),
        ]
        actual = [(lvl.outcome_idx, lvl.price) for lvl in asks]
        self.assertEqual(actual, expected)

    def test_validation_errors(self):
        book = OrderBook(num_outcomes=2)
        # Out-of-bounds outcome
        with self.assertRaises(ValueError):
            book.add_direct_yes_ask(outcome_idx=2, price=0.40, quantity=10.0)

        # Invalid prices (outside 0.0 .. 1.0)
        with self.assertRaises(ValueError):
            book.add_direct_yes_ask(outcome_idx=0, price=1.20, quantity=10.0)
        with self.assertRaises(ValueError):
            book.add_direct_yes_ask(outcome_idx=0, price=-0.10, quantity=10.0)

        # Invalid quantity
        with self.assertRaises(ValueError):
            book.add_direct_yes_ask(outcome_idx=0, price=0.50, quantity=-5.0)


    def test_yes_bids_become_no_asks_kept_separate(self):
        book = OrderBook(num_outcomes=2)
        book.add_synthetic_no_bid(0, 0.60, 100.0)       # YES ask 0.40
        before = book.get_canonical_asks()
        book.add_yes_bid(0, 0.35, 50.0)                  # NO ask 0.65 x 50
        book.add_yes_bid(0, 0.35, 25.0)                  # aggregates
        book.add_order(1, ContractType.YES, Side.BID, 0.10, 10.0)  # NO ask 0.90
        book.add_order(1, ContractType.NO, Side.ASK, 0.88, 5.0)    # direct NO ask
        # YES asks are unchanged by YES bids.
        self.assertEqual(book.get_canonical_asks(), before)
        no = [(l.outcome_idx, l.price, l.quantity) for l in book.get_no_asks()]
        self.assertEqual(no, [(0, 0.65, 75.0), (1, 0.88, 5.0), (1, 0.9, 10.0)])
        # A NO bid adds no NO ask.
        self.assertEqual(OrderBook(1).get_no_asks(), [])
        with self.assertRaises(ValueError):
            book.add_yes_bid(0, 1.0, 10.0)


    def test_raw_bids_kept_for_unwinding(self):
        book = OrderBook(num_outcomes=2)
        book.add_yes_bid(0, 0.20, 100.0)
        book.add_yes_bid(0, 0.25, 50.0)
        book.add_yes_bid(0, 0.20, 10.0)                  # aggregates
        book.add_synthetic_no_bid(1, 0.70, 30.0)
        book.add_direct_yes_ask(1, 0.40, 5.0)            # asks are not bids
        self.assertEqual(book.get_bids(ContractType.YES), {0: [(0.25, 50.0), (0.20, 110.0)]})
        self.assertEqual(book.get_bids(ContractType.NO), {1: [(0.70, 30.0)]})


if __name__ == "__main__":
    unittest.main()

