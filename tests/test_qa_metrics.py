import io
import json
import unittest

from qa_metrics import score_jsonl, score_ram_batches, score_qa, summarize


class QAMetricsTest(unittest.TestCase):
    def test_second_alias_matches(self):
        scores = score_qa("U.S.A.", ["United States of America", "USA"])
        self.assertEqual(scores, {"em": 1, "f1": 1.0, "subspan_em": 1, "first_ref_f1": 0.0})

    def test_long_answer_is_only_a_subspan_match(self):
        scores = score_qa("The answer is Paris.", "Paris")
        self.assertEqual(scores["em"], 0)
        self.assertEqual(scores["subspan_em"], 1)
        self.assertAlmostEqual(scores["f1"], 0.5)
        self.assertAlmostEqual(scores["first_ref_f1"], 0.5)

    def test_swapping_references_only_changes_first_reference_score(self):
        a = score_qa("New York", ["NYC", "New York"])
        b = score_qa("New York", ["New York", "NYC"])
        self.assertLess(a.pop("first_ref_f1"), b.pop("first_ref_f1"))
        self.assertEqual(a, b)

    def test_first_reference_special_answers(self):
        self.assertEqual(score_qa("Yes, definitely", "yes")["first_ref_f1"], 0)
        self.assertEqual(score_qa("No!", "NO")["first_ref_f1"], 1)

    def test_empty_normalized_alias_cannot_match_everything(self):
        self.assertEqual(score_qa("London", ["the", "Paris"])["subspan_em"], 0)
        self.assertEqual(score_qa("", ["the"])["f1"], 0.0)

    def test_no_references(self):
        with self.assertRaises(ValueError):
            score_qa("Paris", [])

    def test_saved_predictions_are_rescored_including_misses(self):
        rows = [
            {"prediction": "x", "answers": ["y", "x"], "em": 0},
            {"prediction": "z", "answers": ["y"]},
        ]
        handle = io.StringIO("\n\n".join(map(json.dumps, rows)))
        self.assertEqual(summarize(score_jsonl(handle)), {
            "total_samples": 2, "avg_em": 0.5, "avg_f1": 0.5,
            "avg_first_ref_f1": 0.0, "avg_subspan_em": 0.5,
        })

    def test_bad_row_reports_line_number(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            list(score_jsonl(io.StringIO("\n{}")))

    def test_empty_input(self):
        self.assertEqual(summarize([])["total_samples"], 0)
        self.assertEqual(summarize([])["avg_em"], 0.0)

    def test_ram_batch_order_and_dimensions(self):
        batch = {"generation": ["x", "z"], "answers": [["y", "x"], ["z"]]}
        result = summarize(score_ram_batches(io.StringIO(json.dumps([batch]))))
        self.assertEqual(result["avg_em"], 1)
        self.assertEqual(result["avg_first_ref_f1"], 0.5)
        batch["answers"].pop()
        with self.assertRaisesRegex(ValueError, "mismatched"):
            list(score_ram_batches(io.StringIO(json.dumps([batch]))))
