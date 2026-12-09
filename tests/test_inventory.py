"""Tests for scripts/inventory.py, the main one being: no cell content leaks."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inventory import is_id_like, main, mask_text, profile_column, safe_header  # noqa: E402

try:
    import openpyxl
    from openpyxl.styles import PatternFill
except ImportError:  # pragma: no cover
    openpyxl = None

SECRET_ESSAY = "Liebe Anna, ich schreibe dir wegen SECRETTOKEN42 aus Berlin."
SECRET_HEADER = "Dies ist ein langer Aufsatztext in Zeile eins ohne Kopfzeile SECRETHEAD"


class TestHelpers(unittest.TestCase):
    def test_safe_header(self):
        self.assertEqual(safe_header("rater_id", 0), "rater_id")
        self.assertEqual(safe_header(None, 2), "<col3>")
        self.assertEqual(safe_header("x" * 50, 0), "<text, 50 chars>")

    def test_mask_text(self):
        self.assertEqual(mask_text("Daten 2014"), "Daten 2014")
        self.assertEqual(mask_text("ID 1234567"), "ID <num>")
        self.assertEqual(mask_text("max.muster@example.de"), "<email>")

    def test_id_like(self):
        for name in ["rater_id", "Tester", "Country", "Centre", "candidate_id", "ID", "Prüfer"]:
            self.assertTrue(is_id_like(name), name)
        for name in ["score", "criterion", "level", "task"]:
            self.assertFalse(is_id_like(name), name)

    def test_numeric_profile(self):
        p = profile_column("f", "s", "score", [0, 2.5, 5, 5, None])
        self.assertEqual((p.kind, p.n_missing, p.n_unique), ("numeric", 1, 3))
        self.assertEqual((p.min, p.max), (0.0, 5.0))
        self.assertEqual(p.value_counts, "0:1; 2.5:1; 5:2")

    def test_id_column_has_no_values(self):
        p = profile_column("f", "s", "rater_id", [0, 101, 102, 0.0], count_values=["0"])
        self.assertIsNone(p.min)
        self.assertEqual(p.value_counts, "")
        self.assertEqual(p.count_equal, {"0": 2})

    def test_text_profile_has_lengths_only(self):
        p = profile_column("f", "s", "Text", ["abc", "abcdef"])
        self.assertEqual((p.kind, p.text_len_max, p.text_len_mean), ("text", 6, 4.5))
        self.assertNotIn("abc", repr(p))


@unittest.skipIf(openpyxl is None, "openpyxl not installed")
class TestNoLeak(unittest.TestCase):
    def test_end_to_end_no_cell_content_in_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "data", Path(tmp) / "out"
            folder = root / "Max_Mustermann"
            folder.mkdir(parents=True)
            (folder / "text_01.pdf").write_bytes(b"%PDF-1.4")

            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "scores 9876543"
            ws.append(["rater_id", "country", "criterion", "score", "a.b@example.de"])
            ws.append([0, "DE", 1, 5, SECRET_ESSAY])
            ws.append([4711, "FR", 2, 2.5, SECRET_ESSAY])
            ws["A3"].fill = PatternFill("solid", fgColor="FFFF0000")
            ws2 = wb.create_sheet("NoHeader")
            ws2.append([SECRET_HEADER])
            ws2.append([SECRET_ESSAY])
            wb.save(folder / "scores.xlsx")

            def run(*extra: str) -> tuple[str, str]:
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    main([str(root), "--out", str(out), "--file-pattern", r"text_\d+",
                          "--count-equal", "rater_id=0", *extra])
                return stdout.getvalue(), "".join(p.read_text() for p in out.iterdir())

            printed, csvs = run()
            # cell contents never appear anywhere
            for secret in ["SECRETTOKEN42", "SECRETHEAD", "Anna", "4711", "FR"]:
                self.assertNotIn(secret, printed + csvs, secret)
            # names, e-mails and long numbers never appear in the printed summary
            for secret in ["Mustermann", "scores.xlsx", "text_01", "9876543", "example.de"]:
                self.assertNotIn(secret, printed, secret)
            self.assertIn("Mustermann", csvs)  # the mapping stays in files.csv
            self.assertIn("D01/F001.xlsx [scores <num>]: 2 x 5", printed)
            self.assertIn("FFFF0000:1", printed)
            self.assertIn("D01: 2 / 1 / 1", printed)
            self.assertIn("rater_id: =0: 1", printed)
            self.assertIn("<email>", printed)

            printed, _ = run("--real-names")
            self.assertIn("Max_Mustermann/scores.xlsx", printed)
            self.assertNotIn("SECRETTOKEN42", printed)


if __name__ == "__main__":
    unittest.main()
