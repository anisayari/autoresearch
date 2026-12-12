"""Run every notebook cell in a clean directory, with no GPU or data downloads."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOTEBOOK = Path(__file__).resolve().parents[1] / "analysis.ipynb"
HEADER = "commit\tval_bpb\tmemory_gb\tstatus\tdescription\n"


def run_notebook(rows=None, header=HEADER):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {}
    with tempfile.TemporaryDirectory() as directory:
        previous = Path.cwd()
        try:
            os.chdir(directory)
            if rows is not None:
                Path("results.tsv").write_text(header + rows, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        exec("".join(cell["source"]), namespace)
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
