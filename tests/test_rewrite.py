import argparse
import unittest
from unittest.mock import Mock, patch

from benchmarks.query_rewrite import perturb, summarize
from papermind import passages, vector_cli
from papermind.rag import ask, ask_reranked
from papermind.rewrite import clean, prepare, rewrite


class RewriteTests(unittest.TestCase):
    def test_cleanup_preserves_technical_terms(self):
        original = "hey could you please tell me how LoRA reduces params in W_O thanks!"
        self.assertEqual(clean(original), "how LoRA reduces parameters in W_O")
        self.assertEqual(clean("wat datsaet does teh modle use?"), "what dataset does the model use?")
        self.assertEqual(clean("pls tell me about HI"), "tell me about HI")
        self.assertEqual(clean("HI and PLS"), "HI and PLS")
        self.assertEqual(clean("hey can u tell me wat params?"), "what parameters?")
        self.assertEqual(clean("diff b/w BERT-base and GPT-4?"), "difference between BERT-base and GPT-4?")
        question = 'Why not use "eval params" with W_O, $hw + diff$ and 3.2% in 2106.09685v2?'
        self.assertEqual(clean(question), question)
        self.assertFalse(rewrite("Does LoRA affect W_O?")["changed"])
        with self.assertRaises(ValueError):
            clean("  ")

    def test_model_grammar_edit_and_fallback(self):
        llm = Mock()
        text = "pls how LoRA reduce params"
        llm.generate.return_value = "How does LoRA reduce parameters?"
        self.assertEqual(rewrite(text, "llm", llm)["query"], llm.generate.return_value)
        for invalid in ["How does LoRA increase parameters?", "How does LoRA reduce 42 parameters?",
                        "How does LoRA not reduce parameters?", "How does LoRA reduce parameters?\nAnswer",
                        "How does LoRA reduce parameters? Why?", "", "How do parameters reduce LoRA?"]:
            llm.generate.return_value = invalid
            self.assertEqual(rewrite(text, "llm", llm)["query"], "how LoRA reduce parameters")
        llm.generate.return_value = "How does LoRA reduce parameters?"
        q = "how LoRA does not reduce parameters"
        self.assertEqual(rewrite(q, "llm", llm)["query"], q)

    def test_no_llm_for_protected_spans(self):
        llm = Mock()
        for query in ['What is "W_O"?', r"How does \(W_O\) work?", "Why x < 0?"]:
            self.assertEqual(rewrite(query, "llm", llm)["query"], query)
        llm.generate.assert_not_called()

    def test_modes_are_opt_in_across_search_commands(self):
        parser = argparse.ArgumentParser()
        commands = parser.add_subparsers(dest="command")
        passages.configure(commands)
        vector_cli.configure(commands)
        for cmd in ["search", "semantic-search", "hybrid-search", "rerank-search", "ask"]:
            args = parser.parse_args([cmd, "pls LoRA"])
            self.assertEqual(prepare(args), ("pls LoRA", None))
            args = parser.parse_args([cmd, "pls LoRA", "--rewrite"])
            query, info = prepare(args)
            self.assertEqual(query, "LoRA")
            self.assertEqual(info["original"], args.query)

    @patch("papermind.rerank.candidates")
    def test_qa_only_rewrites_retrieval(self, candidates):
        generator, index, encoder = Mock(), Mock(), Mock()
        hit = dict(title="Paper", section="Results", chunk_id="id", paper_id="p",
                   text="The optimizer is Adam.", score=1., version="v1")
        index.search.return_value = candidates.return_value = [hit]
        generator.count.return_value = 100
        generator.generate.return_value = "Adam"
        question = "pls which optimizer?"
        options = dict(retrieval_query="which optimizer?", year=2024)
        for answer in [ask(index, generator, question, **options),
                       ask_reranked(None, index, generator, question, encoder, **options)]:
            self.assertEqual(answer["question"], question)
            self.assertEqual(answer["citations"][0]["chunk_id"], "id")
        index.search.assert_called_once_with("which optimizer?", 5, year=2024)
        candidates.assert_called_once_with(None, index, "which optimizer?", encoder, year=2024)
        self.assertTrue(all(call.args[0] == question for call in generator.prompt.call_args_list))

    def test_benchmark_counts_regressions_and_unchanged_queries(self):
        self.assertEqual(perturb("Which dataset?", "123"), perturb("Which dataset?", "123"))
        def scores(value):
            return dict(recall5=value, mrr5=value)
        rows = [dict(original=scores(1), noisy=scores(a), rewritten=scores(b), changed=a != b)
                for a, b in [(1, 0), (0, 1), (1, 1)]]
        result = summarize(rows)
        self.assertEqual((result["improved"], result["regressed"], result["changed"]), (1, 1, 2))
        self.assertEqual(result["delta"]["mean"], 0)
