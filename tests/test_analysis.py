"""Run every notebook cell in a clean directory, with no GPU or data downloads."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOTEBOOK = Path(__file__).resolve().parents[1] / "analysis.ipynb"
HEADER = "commit\tval_bpb\tmemory_gb\tstatus\tdescription\n"


def run_notebook(rows=None, header=HEADER, *, namespace=None, directory=None):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    if namespace is None:
        namespace = {}
    workspace = tempfile.TemporaryDirectory() if directory is None else contextlib.nullcontext(directory)
    with workspace as folder:
        previous = Path.cwd()
        try:
            os.chdir(folder)
            if rows is not None:
                Path("results.tsv").write_text(header + rows, encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        exec("".join(cell["source"]), namespace)
            namespace["console"] = output.getvalue()
            namespace["exported"] = Path("results/progress.png").is_file()
            if Path("progress.png").exists():
                raise AssertionError("The README illustration would be replaced")
        finally:
            plt.close("all")
            os.chdir(previous)
    return namespace


class AnalysisTests(unittest.TestCase):
    def test_missing_empty_and_crashed_runs(self):
        for rows in (None, "", "aaa\t0\t0\tcrash\tOOM\n"):
            with self.subTest(rows=rows):
                result = run_notebook(rows)
                self.assertFalse(result["exported"])
                self.assertTrue(result["hits"].empty)

    def test_single_baseline(self):
        result = run_notebook("aaa\t1.2\t4\tkeep\tbaseline\n")
        self.assertEqual(result["improvement"], 0)
        self.assertTrue(result["exported"])

    def test_preserves_attempt_numbers_and_ignores_invalid_metrics(self):
        result = run_notebook(
            "0000001\t0\t0\tcrash\tOOM\n"
            "0000002\t1.2\t4\tkeep\tbaseline\n"
            "0000003\tinf\t4\tkeep\tmalformed\n"
            "0000004\t1.1\t4\tDISCARD\tabandoned\n"
            "0000005\t1.15\t4\t KEEP \tnew optimizer\n"
        )
        self.assertEqual(list(result["kept"].index), [2, 5])
        self.assertEqual(result["best_row"]["commit"], "0000005")
        self.assertAlmostEqual(result["improvement"], 0.05)
        self.assertEqual(list(result["hits"].index), [5])

    def test_discarded_only_and_bad_header(self):
        result = run_notebook("abc\t1.0\t2\tdiscard\ttrial\n")
        self.assertTrue(result["kept"].empty)
        self.assertTrue(result["exported"])
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            run_notebook("", header="commit\tstatus\n")

    def test_description_does_not_shift_scores_or_consume_the_next_attempt(self):
        result = run_notebook(
            "0000001\t1.2\t4\tkeep\tfirst\tliteral tab\n"
            '0000002\t1.1\t4\tkeep\t"quote never closed\n'
            '0000003\t1.0\t4\tkeep\t"quoted\ttext"\n'
            "0000004\t0.5\t4\tkeep",
            header="\ufeff" + HEADER,
        )
        self.assertEqual(list(result["kept"].index), [1, 2, 3])
        self.assertEqual(result["malformed"], [4])
        self.assertEqual(result["best_row"]["commit"], "0000003")
        self.assertEqual(result["best_row"]["description"], "quoted\ttext")
        self.assertEqual(result["baseline"]["description"], "first\tliteral tab")
        self.assertAlmostEqual(result["improvement"], 0.2)

    def test_short_rows_and_missing_commits_are_unscored(self):
        result = run_notebook("aaa\n\t0.1\t4\tkeep\tno commit\nbbb\t0.9\t4\tkeep\t\n")
        self.assertEqual(list(result["invalid"].index), [1, 2])
        self.assertEqual(result["baseline"].name, 3)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            run_notebook("", header=HEADER.rstrip() + "\tstatus\n")

    def test_comparisons_reset_on_rerun_in_same_kernel(self):
        session = run_notebook("aaa\t1.2\t4\tkeep\tbaseline\n")
        run_notebook("bbb\t1.0\t3\tdiscard\ttrial\n", namespace=session)
        for key in ("baseline", "best_row", "best_so_far", "improvement"):
            self.assertIsNone(session[key])
        run_notebook("", header="   \n", namespace=session)
        self.assertTrue(session["discarded"].empty)
        self.assertIsNone(session["fig"])

    def test_failed_chart_write_leaves_previous_export_intact(self):
        def fail(_figure, path, **_kwargs):
            Path(path).write_bytes(b"partial image")
            raise OSError("disk full")

        with tempfile.TemporaryDirectory() as directory:
            chart = Path(directory) / "results/progress.png"
            chart.parent.mkdir()
            chart.write_bytes(b"last complete image")
            with patch.object(plt.Figure, "savefig", fail), self.assertRaisesRegex(OSError, "disk full"):
                run_notebook("abc\t1.2\t4\tkeep\tbaseline\n", directory=directory)
            result = run_notebook("", directory=directory)
            self.assertIn("previous results", result["console"])
            self.assertEqual(chart.read_bytes(), b"last complete image")
            self.assertEqual(list(chart.parent.iterdir()), [chart])
