import unittest
from unittest.mock import Mock

from papermind.explain import synthesize, clean
from papermind.rag import abstain


class ExplanationTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.count.return_value = 50
        self.question = "What is the method?"
        self.quote = "We train only the output layer and keep the rest of the model fixed."
        self.answer = "The method updates the output layer. The rest of the model stays fixed."
        self.source = dict(answer=self.quote, extractive=True, abstained=False, prompt_tokens=100,
                           citations=[dict(quote=self.quote, paper_id="a", version="v1", chunk_id="x")])

    def test_explanation_is_separate_from_original_evidence(self):
        self.model.generate.side_effect = [self.answer, "YES"]
        result = synthesize(self.source, self.question, self.model)
        self.assertEqual(result["answer"], self.answer)
        self.assertTrue(result["synthesized"])
        self.assertFalse(result["extractive"])
        self.assertEqual(result["citations"][0]["quote"], self.quote)
        self.assertEqual(result["prompt_tokens"], 200)
        self.assertEqual(self.source["answer"], self.quote)

    def test_unverified_outputs_retain_evidence(self):
        for reply in ("NO", "probably", "YES but the claim is wrong"):
            self.model.generate.side_effect = [self.answer, reply]
            result = synthesize(self.source, self.question, self.model)
            self.assertEqual(result["answer"], self.quote)
            self.assertTrue(result["extractive"])

    def test_block_invented_numbers_negation_and_unrelated_text(self):
        for draft in ("The output layer uses 18 parameters.", "The output layer is not fixed.",
                      "The output layer makes the model faster.",
                      "The output layer improves model accuracy.",
                      "A satellite orbits the Earth.", self.quote, "UNKNOWN"):
            self.model.generate.side_effect = [draft]
            result = synthesize(self.source, self.question, self.model)
            self.assertTrue(result["extractive"])

    def test_abstention_and_budget(self):
        result = synthesize(abstain("no_relevant_passages"), self.question, self.model)
        self.assertTrue(result["abstained"])
        self.assertTrue(synthesize(self.source, self.question, self.model, 20)["extractive"])
        self.model.generate.assert_not_called()

    def test_pdf_spacing(self):
        self.assertEqual(clean("pre- trained pa- rameters and ﬁne- tuning"),
                         "pre-trained parameters and fine-tuning")
