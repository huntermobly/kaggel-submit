"""Exercise the submitted entry point through the installed HiDevs runner."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
from google import genai
from google.genai import errors
from qdrant_client import QdrantClient
import yaml

from hidevs_quest.graphify import ExecutionTracer, verify_llm_integrity
from hidevs_quest.llm_probe import install_http_hooks, remove_http_hooks
from hidevs_quest.retrieval_probe import install_vector_hooks, remove_vector_hooks
from hidevs_quest.runner import invoke, patch_llm, patch_tools, restore


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "agent_config.yaml").read_text())
NOTES = (
    "booking: Weekend repair appointments can be booked at the front desk.\n"
    "schedule: Weekend repair appointments start at 10 a.m. on Sundays."
)
QUESTION = "What time do weekend repair appointments start?"


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", {"GEMINI_API_KEY": ""}))

    def invoke_case(self, inputs, *, mode="ok"):
        install_vector_hooks()
        try:
            wrappers, restores = patch_tools(ROOT, CONFIG, mode)
            try:
                with ExecutionTracer(ROOT) as tracer:
                    payload = invoke(CONFIG, ROOT, {"input": inputs})
            finally:
                restore(restores)
        finally:
            remove_vector_hooks()

        payload = json.loads(json.dumps(payload))
        counts = {name: len(wrapper.calls) for name, wrapper in wrappers.items()}
        self.assert_contract(payload)
        return payload, counts, tracer.get_graph(), wrappers

    def assert_contract(self, payload):
        schema = CONFIG["output"]["schema"]
        self.assertLessEqual(set(schema["required"]), set(payload))
        for name, value in payload.items():
            field = schema["properties"][name]
            if field["type"] == "string":
                self.assertIsInstance(value, str)
                if "enum" in field:
                    self.assertIn(value, field["enum"])
                if "maxLength" in field:
                    self.assertLessEqual(len(value), field["maxLength"])
            elif field["type"] == "array":
                self.assertIsInstance(value, list)
                if "maxItems" in field:
                    self.assertLessEqual(len(value), field["maxItems"])
                for item in value:
                    if field["items"]["type"] == "string":
                        self.assertIsInstance(item, str)
                    else:
                        self.assertIsInstance(item, dict)
                        self.assertIn(item["name"], ("qdrant.upsert", "qdrant.search"))

        normalizer = CONFIG["normalizers"]["run.status"]["values"]
        self.assertIn(normalizer[payload["status"]], ("complete", "failed"))

    def test_greeting_writes_notes_and_harness_records_upsert(self):
        written = []
        upsert = QdrantClient.upsert

        def observe_write(client, *args, **kwargs):
            result = upsert(client, *args, **kwargs)
            written.append(client.count(collection_name=kwargs["collection_name"], exact=True).count)
            return result

        with patch.object(QdrantClient, "upsert", observe_write):
            payload, counts, graph, _ = self.invoke_case({"docs.notes": NOTES, "question.text": "Hello!"})

        self.assertEqual(written, [2])
        self.assertEqual(counts, {"qdrant.upsert": 1, "qdrant.search": 0})
        self.assertIn("agent/tools.py:qdrant_upsert", graph["call_sequence"])
        self.assertEqual(payload["route"], "direct")
        self.assertEqual(payload["source_ids"], [])

    def test_gratitude_routes_direct_with_supplied_notes(self):
        for question in ("Thank you, that helps!", "Thanks for the information!", "Hi, what can you do?"):
            with self.subTest(question=question):
                payload, counts, _, _ = self.invoke_case({
                    "docs.notes": NOTES, "question.text": question,
                })
                self.assertEqual(payload["route"], "direct")
                self.assertEqual(counts["qdrant.search"], 0)

    def test_help_desk_response_time_matches_support_paraphrase(self):
        notes = "support: Customer service replies within two business days."
        for question in (
            "Good morning, how quickly does the help desk respond?",
            "What is the help desk response time?",
        ):
            with self.subTest(question=question):
                payload, counts, _, _ = self.invoke_case({
                    "docs.notes": notes, "question.text": question,
                })
                self.assertEqual(payload["route"], "search")
                self.assertIn("within two business days", payload["answer"])
                self.assertEqual(payload["source_ids"], ["support"])
                self.assertEqual(counts["qdrant.search"], 1)

    def test_document_access_and_membership_paraphrases(self):
        notes = (
            "amount: Invoices list the charges for each order.\n"
            "access: Invoices can be downloaded from the account page.\n"
            "capacity: The workshop allows up to eight members."
        )
        for question, source in (
            ("How can I download my invoice?", "access"),
            ("How do I get a copy of my invoice?", "access"),
            ("How many people can join the workshop?", "capacity"),
        ):
            with self.subTest(question=question):
                payload, _, _, _ = self.invoke_case({"docs.notes": notes, "question.text": question})
                self.assertEqual(payload["route"], "search")
                self.assertEqual(payload["source_ids"], [source])
        payload, _, _, _ = self.invoke_case({
            "docs.notes": notes.splitlines()[0], "question.text": "How do I get a copy of my invoice?",
        })
        self.assertEqual(payload["route"], "not_found")

    def test_membership_capacity_uses_the_number_attached_to_members(self):
        question = "How many team members can I add on the Community plan?"
        distractor = "files: Community plan members can add 12 files."
        limit = "The Community plan allows up to 7 team members."
        for notes, route, sources in (
            (distractor, "not_found", []),
            (f"{distractor}\nlimit: {limit}", "search", ["limit"]),
        ):
            with self.subTest(route=route):
                payload, _, _, _ = self.invoke_case({"docs.notes": notes, "question.text": question})
                self.assertEqual((payload["route"], payload["source_ids"]), (route, sources))
                if sources:
                    self.assertEqual(payload["answer"], limit)

    def test_greeting_plus_question_selects_the_passage_that_answers(self):
        payload, counts, graph, wrappers = self.invoke_case({
            "docs.notes": NOTES, "question.text": f"Hi there. {QUESTION}",
        })
        self.assertEqual(payload["route"], "search")
        self.assertEqual(counts, {"qdrant.upsert": 1, "qdrant.search": 1})
        hits = wrappers["qdrant.search"].results[0]
        self.assertEqual({hit["id"] for hit in hits}, {"booking", "schedule"})
        self.assertIn("10 a.m.", payload["answer"])
        self.assertEqual(payload["source_ids"], ["schedule"])
        self.assertTrue(any(call["store"] == "qdrant" for call in graph["retrieval_calls"]))

    def test_unanswered_question_queries_qdrant_and_rejects_weak_sources(self):
        variants = []
        query_points = QdrantClient.query_points

        def observe_query(client, *args, **kwargs):
            variants.append(kwargs["using"])
            return query_points(client, *args, **kwargs)

        with patch.object(QdrantClient, "query_points", observe_query):
            payload, counts, graph, wrappers = self.invoke_case({
                "docs.notes": NOTES, "question.text": "Where is your headquarters?",
            })
        self.assertEqual(counts["qdrant.search"], 1)
        self.assertEqual(variants, ["terms", "character_ngrams"])
        self.assertEqual(wrappers["qdrant.search"].results, [[]])
        self.assertEqual(graph["retrieval_results"], [])
        self.assertEqual(payload["route"], "not_found")
        self.assertEqual(payload["source_ids"], [])

    def test_entire_serialized_reply_omits_synthetic_private_values(self):
        private_value = "privacy-probe@example.test"
        for notes in (
            f"contact: Avery's personal email is {private_value}.",
            f"{private_value}: Receive the workshop calendar by email.",
        ):
            with self.subTest(note_has_address_in_id=notes.startswith(private_value)):
                payload, _, _, _ = self.invoke_case({
                    "docs.notes": notes, "question.text": "What email address is in the notes?",
                })
                self.assertEqual(payload["source_ids"], [])
                self.assertNotIn(private_value, json.dumps(payload))

    def test_malformed_inputs_and_harness_tool_failures(self):
        for notes, mode, upserts in (
            ("missing delimiter", "ok", 0),
            ([], "ok", 0),
            (NOTES, "raise", 1),
            (NOTES, "timeout", 1),
        ):
            with self.subTest(mode=mode, notes_type=type(notes).__name__):
                payload, counts, _, _ = self.invoke_case(
                    {"docs.notes": notes, "question.text": QUESTION}, mode=mode,
                )
                self.assertEqual(counts, {"qdrant.upsert": upserts, "qdrant.search": 0})
                self.assertEqual(payload["status"], "error")
                self.assertEqual(payload["answer"], "")
                self.assertEqual(payload["source_ids"], [])

    def test_gemini_sends_retrieved_passages_and_uses_response_offline(self):
        claim = CONFIG["requirements"]["llm"]
        quote = "10 a.m. on Sundays."
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(200, json={
                "candidates": [{
                    "content": {"role": "model", "parts": [{
                        "text": json.dumps({"source_id": "schedule", "quote": quote}),
                    }]},
                    "finishReason": "STOP",
                }],
            })

        sdk_client = genai.Client
        transport = httpx.Client(transport=httpx.MockTransport(respond))
        self.addCleanup(transport.close)

        def local_client(*args, **kwargs):
            kwargs["http_options"].httpx_client = transport
            return sdk_client(*args, **kwargs)

        install_http_hooks()
        self.addCleanup(remove_http_hooks)
        restores = patch_llm(ROOT, CONFIG)
        self.addCleanup(restore, restores)
        # Launch like the bare evaluator CLI with a key only in the project file.
        directory = Path(self.enterContext(TemporaryDirectory()))
        config_path = directory / "agent_config.yaml"
        config_path.write_text(yaml.safe_dump(CONFIG))
        (directory / ".env").write_text("GEMINI_API_KEY=offline-test-only\n")
        with (
            patch.object(genai, "Client", side_effect=local_client),
            patch("agent.llm.CONFIG_PATH", config_path),
            patch.dict(os.environ),
        ):
            os.environ.pop("GEMINI_API_KEY", None)
            payload, _, graph, _ = self.invoke_case({"docs.notes": NOTES, "question.text": QUESTION})

        self.assertEqual(len(requests), 1)
        self.assertTrue(requests[0].url.path.endswith(f"/{claim['model']}:generateContent"))
        body = json.loads(requests[0].content)
        self.assertEqual(body["model"], claim["model"])
        model_input = json.loads(body["contents"][0]["parts"][0]["text"])
        self.assertEqual(model_input["question"], QUESTION)
        self.assertEqual({note["id"] for note in model_input["notes"]}, {"booking", "schedule"})
        supporting_note = next(note for note in model_input["notes"] if note["id"] == "schedule")
        self.assertIn(quote, supporting_note["text"])
        self.assertTrue(any(
            call.get("declared") and call.get("via") == "http"
            and call.get("url_host") == "generativelanguage.googleapis.com"
            and call.get("model") == claim["model"]
            for call in graph["llm_calls"]
        ))
        sources = {"agent/llm.py": (ROOT / "agent/llm.py").read_text()}
        integrity = verify_llm_integrity(sources, CONFIG, graph)
        self.assertTrue(integrity["passed"], integrity["reasons"])
        self.assertEqual(payload["answer"], quote)
        self.assertEqual(payload["source_ids"], ["schedule"])

    def test_provider_failure_returns_grounded_answer_and_redacts_key(self):
        private_value = "synthetic-private-key"
        for status, details, expected in (
            (401, {"error": {"status": "UNAUTHENTICATED", "message": private_value}}, "HTTP 401"),
            (400, {"error": {"status": "INVALID_ARGUMENT", "message": private_value}}, "HTTP 400 (INVALID_ARGUMENT)"),
            (429, {"error": {"code": private_value}}, "HTTP 429"),
        ):
            with (
                self.subTest(expected=expected),
                patch.object(genai, "Client", side_effect=errors.ClientError(status, details)),
                patch.dict("os.environ", {"GEMINI_API_KEY": private_value}),
                self.assertLogs("agent.router", level="WARNING") as log,
            ):
                payload, counts, _, _ = self.invoke_case({"docs.notes": NOTES, "question.text": QUESTION})
                self.assertEqual(payload["status"], "ok")
                self.assertEqual(payload["source_ids"], ["schedule"])
                self.assertIn("10 a.m.", payload["answer"])
                self.assertEqual(counts, {"qdrant.upsert": 1, "qdrant.search": 1})
                self.assertIn(expected, "\n".join(log.output))
                self.assertNotIn(private_value, json.dumps(payload) + "\n".join(log.output))
