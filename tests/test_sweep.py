from __future__ import annotations

import math
from pathlib import Path
import unittest

from mouse_cat.core.config import GameConfig
from mouse_cat.experiments.convergence import run_convergence
from mouse_cat.experiments.sweep import (
    SweepConfig,
    run_sweep,
    summarize_sweep,
    write_dataclass_csv,
)


class SweepTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base = GameConfig(dt=0.03, max_time=6.0)
        self.sweep = SweepConfig(
            speed_ratios=(2.0,),
            initial_radii=(0.0, 0.2),
            relative_angles=(0.0, math.pi),
            repetitions=2,
            seed=123,
            convergence_dt=(0.04, 0.02, 0.01),
        )

    def test_grid_size_and_reproducibility(self) -> None:
        first = run_sweep(self.base, self.sweep)
        second = run_sweep(self.base, self.sweep)
        self.assertEqual(len(first), 8)
        self.assertEqual(first, second)
        self.assertEqual([row.trial_id for row in first], list(range(8)))

    def test_summary_aggregates_relative_angles_and_repetitions(self) -> None:
        summary = summarize_sweep(run_sweep(self.base, self.sweep))
        self.assertEqual(len(summary), 2)
        self.assertTrue(all(row.trials == 4 for row in summary))
        self.assertTrue(all(0.0 <= row.mouse_win_rate <= 1.0 for row in summary))

    def test_csv_and_convergence_output(self) -> None:
        rows = run_convergence(self.base, self.sweep)
        self.assertEqual(len(rows), 3)
        finest = min(rows, key=lambda row: row.dt)
        self.assertEqual(finest.terminal_time_error_vs_finest, 0.0)
        # Keep this inside the writable project root. Some Windows sandbox
        # configurations cannot access the user's system temporary directory.
        path = Path("outputs") / "test" / "convergence.csv"
        write_dataclass_csv(rows, path)
        self.assertTrue(path.exists())
        self.assertIn("terminal_time", path.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
