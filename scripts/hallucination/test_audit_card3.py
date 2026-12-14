"""Run from the project root with python -m unittest scripts.hallucination.test_audit_card3."""
import unittest
from unittest.mock import patch

from scripts.hallucination import audit_card3 as audit


class AuditTests(unittest.TestCase):
    def test_only_final_choices(self):
        for text, expected in [
            (" d. \n", "D"),
            ("Consider choice A.\nFinal Answer: C.", "C"),
            ("A. False\nFinal Answer: B\nFinal Answer: N/A", "UNKNOWN"),
            ("Option A.\nFinal Answer: None of the above", "UNKNOWN"),
            ("**C. Blue**: we can rule this out", "UNKNOWN"),
            ("", "UNKNOWN"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(audit.final_choice(text), expected)

    def test_incomplete_or_duplicate_pairs_are_rejected(self):
        samples = {"a": {}, "b": {}}
        row = {"question_id": "a"}
        for rows in ([row], [row, row], [row, {"question_id": "c"}]):
            with patch.object(audit, "read_jsonl", return_value=rows):
                with self.assertRaises(ValueError):
                    audit.load_mode("raw", samples)

    def test_published_inputs(self):
        # Keep this regression check read-only, including the derived JSON.
        with patch.object(audit, "write_json") as write:
            audit.main()
        result = write.call_args.args[1]
        self.assertEqual(result, audit.read_json(write.call_args.args[0]))
        comparisons = [
            (result["vs_raw"]["som_full"], (95, 98, 31, 28)),
            (result["local_to_self_check"], (91, 87, 34, 38)),
            (result["local_to_strict"], (91, 84, 32, 39)),
        ]
        for stats, expected in comparisons:
            self.assertEqual(stats["n"], 250)
            fields = ("before_correct", "after_correct", "wrong_to_right", "right_to_wrong")
            self.assertEqual(tuple(stats[k] for k in fields), expected)
        self.assertEqual(result["invalid_originally_credited"], ["ERQA_13", "ERQA_126", "ERQA_187"])
        self.assertEqual(len(result["invalid_final_responses"]), 37)
        self.assertEqual(result["unknown_by_mode"]["self_check"], 9)
        self.assertEqual(sum(c["n"] for c in result["raw_to_dense_by_cue_ai_preliminary"].values()), 250)
        self.assertEqual(sum(result["dense_loss_categories_ai_preliminary"]["all"].values()), 28)
