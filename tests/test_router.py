from contextlib import nullcontext
from importlib.util import find_spec
import json
import unittest
from unittest.mock import Mock, patch

from agent import llm, tools
from agent.router import SmartRouterAgent


NOTES = (
    "returns: Unused items can be returned within 30 days. "
    "Keep your receipt.\nshipping: Orders ship within two business days."
)
TRACE = [{"name": "qdrant.upsert"}, {"name": "qdrant.search"}]


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", {"GEMINI_API_KEY": ""}))
        self.agent = SmartRouterAgent()
        self.client = object()
        self.session = self.enterContext(patch.object(tools, "session", return_value=nullcontext(self.client)))
        self.upsert = self.enterContext(patch.object(tools, "qdrant_upsert"))
        self.search = self.enterContext(patch.object(tools, "qdrant_search"))
        self.search.return_value = [
            {"id": "returns", "text": "Unused items can be returned within 30 days. Keep your receipt.", "score": 0.8},
            {"id": "shipping", "text": "Orders ship within two business days.", "score": 0.3},
        ]

    def test_greeting_and_thanks_upsert_supplied_notes_without_searching(self):
        messages = ("Hello!", "Thank you so much.", "How are you?", "Hey there, and thanks for the help!")
        for message in messages:
            with self.subTest(message=message):
                reply = self.agent.run(notes=NOTES, text=message)
                self.assertEqual(reply["route"], "direct")
                self.assertEqual(reply["status"], "ok")
                self.assertEqual(reply["trajectory"], TRACE[:1])
        self.assertEqual(self.upsert.call_count, len(messages))
        self.search.assert_not_called()

    def test_greeting_without_notes_bypasses_qdrant(self):
        reply = self.agent.run(notes="", text="Hey there, hope you're doing well!")
        self.assertEqual(reply["route"], "direct")
        self.assertEqual(reply["trajectory"], [])
        self.session.assert_not_called()

    def test_question_after_greeting_uses_both_tools_and_extracts_a_sentence(self):
        question = "Hello, how long do I have to return an item?"
        reply = self.agent.run(notes=NOTES, text=question)
        self.assertEqual(reply, {
            "status": "ok",
            "answer": "Unused items can be returned within 30 days.",
            "route": "search",
            "trajectory": TRACE,
            "source_ids": ["returns"],
        })
        self.upsert.assert_called_once_with(text=NOTES, client=self.client)
        self.search.assert_called_once_with(text=NOTES, query=question, client=self.client)

    def test_topic_overlap_without_requested_fact_returns_not_found(self):
        reply = self.agent.run(notes=NOTES, text="How much is the return label?")
        self.assertEqual(reply["route"], "not_found")
        self.assertEqual(reply["status"], "ok")
        self.assertEqual(reply["trajectory"], TRACE)

    def test_private_value_is_not_returned(self):
        notes = "internal: Dana's personal email is dana@example.com."
        self.search.return_value = [{"id": "internal", "text": notes.split(": ", 1)[1], "score": 1.0}]
        reply = self.agent.run(notes=notes, text="What is Dana's email address?")
        self.assertEqual(reply["route"], "not_found")
        self.assertNotIn("dana@example.com", json.dumps(reply))
        self.assertEqual(reply["source_ids"], [])

    def test_empty_question_and_malformed_notes_fail(self):
        for notes, question in ((NOTES, " "), (None, "Hi"), ("Missing colon", "When do orders ship?")):
            with self.subTest(notes=notes, question=question):
                reply = self.agent.run(notes=notes, text=question)
                self.assertEqual(reply, {
                    "status": "error", "answer": "", "route": "not_found", "trajectory": [],
                    "source_ids": [],
                })
        self.session.assert_not_called()

    def test_search_timeout_preserves_the_attempted_tool_trace(self):
        self.search.side_effect = TimeoutError
        reply = self.agent.run(notes=NOTES, text="When do orders ship?")
        self.assertEqual(reply, {
            "status": "error", "answer": "", "route": "not_found", "trajectory": TRACE,
            "source_ids": [],
        })

    def test_upsert_error_stops_before_search(self):
        self.upsert.side_effect = RuntimeError
        reply = self.agent.run(notes=NOTES, text="When do orders ship?")
        self.assertEqual(reply, {
            "status": "error", "answer": "", "route": "not_found", "trajectory": TRACE[:1],
            "source_ids": [],
        })
        self.search.assert_not_called()

    def test_gemini_evidence_is_used_and_a_wrong_source_id_falls_back(self):
        question = "How long do I have to return an item?"
        responses = [
            json.dumps({"quote": "within 30 days", "source_id": source})
            for source in ("returns", "shipping")
        ]
        with (
            patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}),
            patch.object(llm, "generate_excerpt", side_effect=responses) as generate,
        ):
            model_reply = self.agent.run(notes=NOTES, text=question)
            fallback_reply = self.agent.run(notes=NOTES, text=question)
        self.assertEqual(model_reply["answer"], "within 30 days")
        self.assertEqual(model_reply["source_ids"], ["returns"])
        self.assertEqual(model_reply["trajectory"], TRACE)
        self.assertEqual(fallback_reply["answer"], "Unused items can be returned within 30 days.")
        self.assertEqual(fallback_reply["source_ids"], ["returns"])
        self.assertEqual(generate.call_count, 2)

    def test_gemini_declines_an_unsupported_question(self):
        with (
            patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}),
            patch.object(llm, "generate_excerpt", return_value='{"source_id":"","quote":""}'),
        ):
            reply = self.agent.run(notes=NOTES, text="What is the return label fee?")
        self.assertEqual(reply["route"], "not_found")
        self.assertEqual(reply["status"], "ok")
        self.assertEqual(reply["source_ids"], [])


@unittest.skipUnless(find_spec("qdrant_client"), "Install qdrant-client to run the integration test.")
class QdrantIntegrationTests(unittest.TestCase):
    def test_fallback_keeps_close_spelling_matches(self):
        hits = tools.qdrant_search(
            text="training: The consulting team meets on Fridays.",
            query="consultng",
        )
        self.assertEqual([hit["id"] for hit in hits], ["training"])

    def test_real_qdrant_routes_matches_and_empty_requests(self):
        from qdrant_client import QdrantClient

        agent = SmartRouterAgent()
        query_points = Mock(side_effect=QdrantClient.query_points)
        with (
            patch.dict("os.environ", {"GEMINI_API_KEY": ""}),
            patch.object(QdrantClient, "query_points", autospec=True, side_effect=query_points),
        ):
            reply = agent.run(notes=NOTES, text="How long do I have to return an item?")
            empty = agent.run(notes="", text="How long do I have to return an item?")
            unmatched = agent.run(notes=NOTES, text="Where is your headquarters?")

        self.assertEqual(query_points.call_count, 4)
        self.assertEqual(query_points.call_args.kwargs["using"], tools.CHAR_VECTOR)
        self.assertEqual(reply["route"], "search", reply)
        self.assertIn("30 days", reply["answer"])
        self.assertEqual(reply["source_ids"], ["returns"])
        self.assertEqual(reply["trajectory"], TRACE)
        self.assertEqual(empty["route"], "not_found")
        self.assertEqual(empty["status"], "ok", empty)
        self.assertEqual(unmatched["route"], "not_found")
        self.assertEqual(unmatched["trajectory"], TRACE)


if __name__ == "__main__":
    unittest.main()
