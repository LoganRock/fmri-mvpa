"""Protocol checks for the approved nested, unbuffered block splits."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mvpa import BLOCKS, CLASSES, FOLDS, GRID, decode, read_trials


class BlockFoldTests(unittest.TestCase):
    def test_every_partition_contains_only_complete_blocks(self):
        self.assertEqual(len(FOLDS), 6)
        outer_tests = []
        for outer_train, outer_test, inner_folds in FOLDS:
            test_block = BLOCKS[outer_test[0]]
            np.testing.assert_array_equal(outer_test, np.flatnonzero(BLOCKS == test_block))
            np.testing.assert_array_equal(outer_train, np.flatnonzero(BLOCKS != test_block))
            self.assertEqual(len(inner_folds), 5)
            outer_tests.extend(outer_test)
            inner_tests = []
            for inner_train, inner_test in inner_folds:
                validation_block = BLOCKS[inner_test[0]]
                np.testing.assert_array_equal(inner_test, np.flatnonzero(BLOCKS == validation_block))
                np.testing.assert_array_equal(
                    inner_train, np.flatnonzero((BLOCKS != test_block) & (BLOCKS != validation_block))
                )
                inner_tests.extend(inner_test)
            np.testing.assert_array_equal(np.sort(inner_tests), outer_train)
        np.testing.assert_array_equal(np.sort(outer_tests), np.arange(24))

    def test_all_tasks_reuse_the_same_indices_after_reassignment(self):
        observed = np.tile(np.arange(4), 6)
        rng = np.random.default_rng(2026)
        reassigned = np.concatenate([rng.permutation(4) for _ in range(6)])
        expected = [
            (tuple(train), tuple(test))
            for outer_train, outer_test, inner in FOLDS
            for train, test in inner * len(GRID) + [(outer_train, outer_test)]
        ]
        for labels in (observed, reassigned):
            for target in (None, *range(4)):
                binary = target is not None
                y = (labels == target).astype(int) if binary else labels
                training_calls = []

                def record(assigned, train, test, c):
                    training_calls.append((tuple(train), tuple(test)))
                    per_class = len(train) // 4
                    expected_counts = [3 * per_class, per_class] if binary else [per_class] * 4
                    np.testing.assert_array_equal(np.bincount(assigned[train]), expected_counts)
                    return assigned[test]

                score, predictions, _ = decode(None, y, binary, None, cached=record)
                self.assertEqual(training_calls, expected)
                self.assertEqual(score, 1)
                np.testing.assert_array_equal(predictions, y)

    def test_trial_table_rejects_incompatible_block_schedules(self):
        rows = [(block + 1, CLASSES[i % 4]) for i, block in enumerate(BLOCKS)]
        invalid = [
            rows[:-1],
            [rows[0], (2, rows[1][1]), *rows[2:]],
            [rows[1], *rows[1:]],
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trials.tsv"
            for schedule in [rows, *invalid]:
                with path.open("w", newline="") as handle:
                    writer = csv.writer(handle, delimiter="\t")
                    writer.writerow(["block", "category"])
                    writer.writerows(schedule)
                if schedule == rows:
                    np.testing.assert_array_equal(read_trials(path), np.tile(np.arange(4), 6))
                else:
                    with self.assertRaisesRegex(ValueError, "Expected"):
                        read_trials(path)
