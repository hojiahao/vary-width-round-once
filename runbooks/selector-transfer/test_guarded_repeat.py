"""Offline regression tests for the optional identical-input q20 gate."""
import unittest

from guarded_repeat import CERTIFIED, PILOTS, choose


class RepeatedProducts(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(method=name, rep=rep, ms=ms, mismatches=0, full_mismatches=0, replayed=123)
            for rep in range(PILOTS) for name, ms in (("auto-dp", 25), (CERTIFIED, 20))
        ]

    def test_cold_or_unverified_remains_exact(self):
        self.assertEqual(choose([], "auto-dp", True), "auto-dp")
        self.assertEqual(choose(self.rows[:-1], "auto-dp", True), "auto-dp")
        self.assertEqual(choose(self.rows, "auto-dp", False), "auto-dp")

    def test_holdout_does_not_change_plan(self):
        self.rows.append(dict(method=CERTIFIED, rep=PILOTS, ms=15000))
        self.assertEqual(choose(self.rows, "auto-dp", True), CERTIFIED)

    def test_expensive_or_unstable_repair(self):
        self.rows[1]["replayed"] += 1
        self.assertEqual(choose(self.rows, "auto-dp", True), "auto-dp")
        self.rows[1]["replayed"] -= 1
        for row in self.rows:
            if row["method"] == CERTIFIED:
                row["ms"] = 42
        self.assertEqual(choose(self.rows, "auto-dp", True), "auto-dp")

    def test_mismatch_aborts(self):
        self.rows[1]["full_mismatches"] = 1
        with self.assertRaises(ArithmeticError):
            choose(self.rows, "auto-dp", True)


if __name__ == "__main__":
    unittest.main()
