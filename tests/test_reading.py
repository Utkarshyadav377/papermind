import unittest
from unittest.mock import Mock, patch

from papermind import reading
from papermind.rag import answer_from_hits
from tests.test_rag import passage


class ReadingTests(unittest.TestCase):
    def test_multiple_claims_keep_distinct_citations(self):
        first = "The experiment used thirty samples."
        second = "The researchers measured response times."
        context = [passage("a", first), passage("b", second)]
        result = reading.check(first + " " + second, context, "Describe the experiment")
        self.assertEqual([c["chunk_id"] for c in result["citations"]], ["a", "b"])
        self.assertFalse(result["partial"])
        result = reading.check(first + " Accuracy increased by 78%.", context, "Describe the experiment")
        self.assertTrue(result["partial"])
        self.assertEqual(result["answer"], first)
        self.assertTrue(reading.check("UNKNOWN", context, "Describe the experiment")["abstained"])

    def test_independent_selection_never_reuses_the_failed_answer(self):
        quote = "Our design does not require extra memory during training."
        generator = Mock()
        generator.count.return_value = 50
        generator.generate.side_effect = ["Yes, extra memory is required.", "1"]
        scorer = Mock()
        scorer.score.return_value = [4.]
        result = answer_from_hits([passage("a", quote)], generator, "Does training use extra memory?",
                                  limit=3, budget=1024, encoder=scorer, interactive=True)
        self.assertTrue(result["evidence_retry"])
        self.assertEqual(result["answer"], quote)
        self.assertEqual(result["citations"][0]["quote"], quote)
        self.assertEqual(result["prompt_tokens"], 100)
        messages = generator.tokenizer.apply_chat_template.call_args.args[0]
        self.assertNotIn("Yes, extra memory", str(messages))

    def test_selection_rejects_ambiguous_invalid_and_weak_evidence(self):
        hit = passage("a", "We trained with adaptive learning rates.")
        question = "Which learning rates did they use?"
        scorer, generator = Mock(), Mock()
        generator.count.return_value = 30
        for score, reply in [(1., "0"), (2., "2"), (1., "invented"), (-10., "1")]:
            scorer.score.return_value = [score]
            generator.generate.return_value = reply
            self.assertIsNone(reading.recover([hit], question, generator, scorer, 100)[0])
        other = dict(hit, paper_id="unrelated")
        self.assertIsNone(reading.recover([hit, other], question, generator, scorer, 100)[0])
        self.assertIsNone(reading.recover([hit], "What telescope?", generator, scorer, 100)[0])

    @patch("papermind.reading.passages.search")
    @patch("papermind.reading.hybrid.search")
    def test_scoped_questions_promote_author_findings(self, hybrid, lexical):
        hybrid.return_value = [dict(passage("a", "Earlier systems use speech data."), section="Related Work")]
        lexical.return_value = [passage("b", "We trained on image data.")]
        scorer = Mock()
        scorer.score.return_value = [4., 3.]
        hits = reading.candidates(None, None, "What data did they use?", scorer, "cedar")
        self.assertEqual(hits[0]["chunk_id"], "b")
        self.assertEqual(lexical.call_args.kwargs["paper_id"], "cedar")

    def test_comparison_grounds_both_parts(self):
        first = "The first variation only includes user profiles, denoted as TEST-U."
        second = "The second variation only uses product information, denoted as TEST-P."
        context = [passage("a", first + " " + second)]
        result = reading.check("TEST-U uses only user profile information, while TEST-P uses "
                               "only product information.", context, "How do TEST-U and TEST-P differ?")
        self.assertEqual(result["answer"], first + " " + second)
        self.assertEqual([c["quote"] for c in result["citations"]], [first, second])

    def test_long_explanation_keeps_distinctive_phrase(self):
        quote = "Zoning makes it possible to address other research questions about document structure."
        draft = ("The authors believe this preprocessing step will make it easier to address "
                 "other research questions related to zoning.")
        result = reading.check(draft, [passage("x", quote)], "Why do zoning?")
        self.assertEqual(result["answer"], quote)
        self.assertTrue(reading.check(draft, [passage("x", quote)], "Which satellite?")["abstained"])
