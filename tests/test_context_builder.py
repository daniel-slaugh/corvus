import unittest
from copy import deepcopy

from corvus.context_builder import InputBudgetError, build_context, estimate_tokens


class ContextBuilderTests(unittest.TestCase):
    def setUp(self):
        self.references = [
            {"role": "system", "content": "rule"},
            {"role": "user", "content": "file"},
        ]
        self.history = [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": "two"},
            {"role": "assistant", "content": "B"},
        ]
        self.prompt = {"role": "user", "content": "now"}

    def test_unlimited_order_and_input_isolation(self):
        original = deepcopy((self.references, self.history))
        result = build_context(self.references, self.history, "now")
        self.assertEqual(result.messages, original[0] + original[1] + [self.prompt])
        self.assertEqual(result.estimated_tokens, 35)
        self.assertEqual(result.omitted_messages, 0)
        for message in result.messages:
            message["content"] = "changed"
        self.assertEqual((self.references, self.history), original)

    def test_exact_boundaries_and_whole_turn_eviction(self):
        for budget, omitted in [(35, 0), (34, 2), (25, 2), (24, 4), (15, 4)]:
            with self.subTest(budget=budget):
                result = build_context(self.references, self.history, "now", budget)
                self.assertEqual(result.messages,
                                 self.references + self.history[omitted:] + [self.prompt])
                self.assertEqual(result.omitted_messages, omitted)
                self.assertEqual(result.estimated_tokens, 35 - 5 * omitted)

    def test_mandatory_overflow(self):
        with self.assertRaisesRegex(InputBudgetError, "15.*14.*--input-budget"):
            build_context(self.references, self.history, "now", 14)

    def test_interruption_cannot_be_split_or_skipped_for_older_turn(self):
        self.history[-1]["content"] = "partial\n[Response interrupted by user]"
        full = build_context([], self.history[2:], "now")
        kept = build_context([], self.history, "now", full.estimated_tokens)
        self.assertEqual(kept.messages, self.history[2:] + [self.prompt])
        dropped = build_context([], self.history, "now", full.estimated_tokens - 1)
        self.assertEqual(dropped.messages, [self.prompt])
        self.assertEqual(dropped.omitted_messages, 4)

    def test_unanswered_prompts_are_independent_turns(self):
        history = self.history[:1] + self.history[2:] + self.history[:1]
        for budget, omitted in [(25, 0), (20, 1), (15, 3), (10, 3), (5, 4)]:
            result = build_context([], history, "now", budget)
            self.assertEqual(result.messages, history[omitted:] + [self.prompt])

    def test_utf8_rounding_and_message_overhead(self):
        for content, tokens in [("", 4), ("abcd", 5), ("éé", 5), ("🐦", 5), ("🐦a", 6),
                                ("日本語", 7)]:
            self.assertEqual(estimate_tokens({"role": "user", "content": content}), tokens)
        self.assertEqual(build_context([], [], None).estimated_tokens, 0)
        self.assertEqual(build_context([], [], "").estimated_tokens, 4)
