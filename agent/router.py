"""Route a single question and return the evaluator's response fields."""

import logging
import re

from . import llm, tools
from .text import WORD, eligible_hits, select_answer


LOGGER = logging.getLogger(__name__)
MAX_QUESTION_LENGTH = 4_000
MAX_NOTES_LENGTH = 128_000
NOT_FOUND = "I couldn't find the answer in the provided notes."
GREETINGS = {
    "hi", "hello", "hey", "hiya", "good morning", "good afternoon", "good evening",
    "greetings", "howdy",
}
THANKS = {
    "thanks", "thank you", "thanks a lot", "thanks so much", "thank you so much",
    "many thanks", "thank you very much", "thx", "appreciate it",
    "thanks for your help", "thank you for your help", "thanks for the help",
    "thank you for the help", "thanks for helping", "thank you for helping",
    "thanks for helping me", "thank you for helping me", "thanks anyway",
    "thanks for the info", "thank you for the info", "thanks for the information",
    "thank you for the information",
}
CHECK_INS = {
    "how are you", "how are you doing", "how is it going", "how s it going", "what s up",
    "whats up", "hope you re well", "hope you re doing well", "how are you today",
    "how are you doing today", "how s your day",
}
FAREWELLS = {"bye", "goodbye", "good night", "see you", "see you later", "have a good day"}
ACKNOWLEDGMENTS = {
    "that helps", "that s all", "much appreciated", "you ve been helpful",
    "ok", "okay", "got it", "understood", "that makes sense", "sounds good",
}
ABOUT_AGENT = {
    "who are you", "what can you do", "how can you help", "how can you help me",
    "what can you help with", "what can you help me with", "can you help me",
}
SOCIAL_WORDS = GREETINGS | THANKS | CHECK_INS | FAREWELLS | ACKNOWLEDGMENTS | ABOUT_AGENT | {
    "there", "everyone", "friend", "assistant", "a ton",
}
SOCIAL_PHRASE = re.compile(
    r"\b(?:" + "|".join(sorted(SOCIAL_WORDS, key=lambda phrase: (-len(phrase), phrase))) + r")\b"
)


def direct_reply(text: str) -> str | None:
    message = " ".join(WORD.findall(text.casefold()))
    if SOCIAL_PHRASE.sub("", message).replace(" and ", " ").strip():
        return None

    phrases = set(SOCIAL_PHRASE.findall(message))
    if phrases & THANKS:
        return "You're welcome!"
    if phrases & ABOUT_AGENT:
        return "I can answer questions using the notes you provide. What would you like to know?"
    if phrases & CHECK_INS:
        return "I'm here and ready to help. What can I look up for you?"
    if phrases & FAREWELLS:
        return "Goodbye! Take care."
    if phrases & GREETINGS:
        return "Hello! How can I help?"
    if phrases & ACKNOWLEDGMENTS:
        return "Got it. Let me know if you have another question."
    return None


class SmartRouterAgent:
    def run(self, notes: str = "", text: str = "") -> dict:
        trajectory = []
        failure = {
            "status": "error", "answer": "", "route": "not_found", "trajectory": trajectory,
            "source_ids": [],
        }
        if (
            not isinstance(notes, str)
            or not isinstance(text, str)
            or len(notes) > MAX_NOTES_LENGTH
            or len(text) > MAX_QUESTION_LENGTH
            or not WORD.search(text)
        ):
            return failure

        question = text.strip()
        direct = direct_reply(question)
        direct_response = {
            "status": "ok", "answer": direct, "route": "direct", "trajectory": trajectory,
            "source_ids": [],
        }
        if direct and not notes.strip():
            return direct_response

        try:
            tools.parse_notes(notes)
            with tools.session() as client:
                trajectory.append({"name": "qdrant.upsert"})
                tools.qdrant_upsert(text=notes, client=client)
                if direct:
                    return direct_response
                trajectory.append({"name": "qdrant.search"})
                hits = tools.qdrant_search(text=notes, query=question, client=client)
            hits = eligible_hits(question, hits)
            try:
                evidence = llm.model_answer(question, hits)
            except llm.ModelRequestError as error:
                LOGGER.warning("%s Using retrieved notes.", error)
                evidence = None
            if evidence is None:
                evidence = select_answer(question, hits)
        except Exception:
            # The evaluator expects a complete error response on any tool failure.
            return failure

        found = evidence is not None and bool(evidence.text)
        return {
            "status": "ok",
            "answer": evidence.text if found else NOT_FOUND,
            "route": "search" if found else "not_found",
            "trajectory": trajectory,
            "source_ids": [evidence.source_id] if found else [],
        }
