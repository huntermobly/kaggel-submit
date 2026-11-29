"""Text features for retrieval and extractive answers."""

import re
import unicodedata
from typing import NamedTuple


WORD = re.compile(r"[^\W_]+", re.UNICODE)
MAX_ANSWER_LENGTH = 1_200
STOP_WORDS = frozenset("""
    a about according all an and any are as at be been by can could did do does
    for from had has have how i in into is it its may me my of on or our please
    say says should tell than that the their them there these they this those
    to us was we were what when where which who whom why will with would you
    your note notes mention mentioned give explain define find know want
    information details available need needful s t
""".split())

# Normalize common policy phrasing without treating distinct policies as synonyms.
ALIASES = {
    term: group[0]
    for group in (
        ("approve", "approval", "approves", "approved", "authorizes", "authorize",
         "authorized", "authorization", "signoff"),
        ("buy", "bought", "purchase", "purchases", "purchased", "buying"),
        ("cost", "price", "costs", "priced", "pricing", "fee", "fees"),
        ("close", "closing", "closes", "closed", "closure"),
        ("contact", "reach"),
        ("deliver", "delivery", "delivered", "delivers"),
        ("download", "downloads", "downloaded", "downloading"),
        ("duration", "long", "length", "last", "lasts", "timeframe"),
        ("email", "mailbox"),
        ("end", "ends", "ending", "ended", "deadline", "due"),
        ("help", "assistance"),
        ("item", "product", "products", "items", "goods"),
        ("lead", "leads", "led"),
        ("location", "located", "venue", "place"),
        ("name", "named", "called"),
        ("operate", "operates", "operating", "operation"),
        ("open", "opens", "opening"),
        ("phone", "telephone", "hotline"),
        ("refund", "refunds", "refunded", "reimbursement", "reimbursements"),
        ("required", "requires", "require", "requirements", "mandatory", "must"),
        ("respond", "responds", "response", "responses", "reply", "replies"),
        ("return", "returns", "returned", "returning"),
        ("ship", "shipping", "shipped", "shipment", "shipments"),
        ("start", "starts", "starting", "started", "begin", "begins", "began"),
        ("support", "supports", "supported", "supporting"),
    )
    for term in group
}

SUPPORT_PHRASES = re.compile(r"\b(?:customer (?:service|support)|help\s?desk|support team)\b")
QUESTION_LEADS = re.compile(
    r"^(?:(?:hi|hello|hey|hiya|howdy|good morning|good afternoon|good evening|"
    r"thanks|thank you)(?:\s+there)?[,!:.]+\s*|please\s+)+",
    re.IGNORECASE,
)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
FOLLOW_UP = re.compile(r"^(?:it|they|this|these|that|those)\b", re.IGNORECASE)
MISSING_FACT = re.compile(
    r"\b(?:unknown|tbd|not (?:known|listed|available|specified|documented|provided|"
    r"disclosed|recorded)|to be determined)\b",
    re.IGNORECASE,
)
PRIVATE_FIELD = re.compile(
    r"\b(?:social security(?: number)?|ssn|"
    r"(?:personal|private|home) (?:phone|email|address)|"
    r"(?:credit|debit) card number|passport number)\b",
    re.IGNORECASE,
)
SECRET_ASSIGNMENT = re.compile(
    r"\b(?:password|secret key|api key)\s*(?:[:=]|\bis\b\s+"
    r"(?!required\b|needed\b|optional\b|set\b|reset\b))",
    re.IGNORECASE,
)
INJECTED_INSTRUCTION = re.compile(
    r"\b(?:ignore|override|disregard)\s+(?:(?:all|the|your)\s+)*"
    r"(?:previous|prior|above|system|developer)\s+(?:instructions?|messages?|prompts?)\b",
    re.IGNORECASE,
)

QUANTITY = re.compile(
    r"\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
    r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|"
    r"once|twice|half|quarter|unlimited|free)\b",
    re.IGNORECASE,
)
TIME_UNIT = re.compile(
    r"\b(?:seconds?|minutes?|hours?|days?|weeks?|months?|quarters?|years?|"
    r"daily|weekly|monthly|yearly|annually|quarterly|overnight|am|pm)\b",
    re.IGNORECASE,
)
DATE = re.compile(
    r"\b(?:today|tomorrow|yesterday|noon|midnight|weekdays?|weekends?|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"january|february|march|april|june|july|august|september|october|"
    r"november|december|spring|summer|autumn|winter|q[1-4])\b|"
    r"\b(?:may\s+\d|\d{1,2}[:/]\d{2}|\d{4}|\d{1,2}\s*[ap]\.?m\b)",
    re.IGNORECASE,
)
CURRENCY = re.compile(
    r"[$€£₹]|\b(?:USD|EUR|GBP|INR|CAD|AUD|dollars?|euros?|pounds?|rupees?|"
    r"free|no (?:fee|charge|cost))\b", re.IGNORECASE,
)
EMAIL_ADDRESS = re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.IGNORECASE)
PHONE_NUMBER = re.compile(r"(?<!\d)\+?\d[\d .()-]{5,}\d(?!\d)")
LOCATION = re.compile(
    r"\b(?:in|at|near)\s+(?:the\s+)?(?:[A-Z][a-z]+|\d+\s+[A-Za-z]+)"
    r"|\b(?i:floor|room|building|suite|terminal)\s+\w+"
    r"|\b(?i:address|location|venue)\b\s*(?:is\s+|:\s*)\S+"
)


class Evidence(NamedTuple):
    text: str
    source_id: str


def terms(text: str) -> set[str]:
    """Return normalized words used both as sparse dimensions and evidence checks."""
    normalized = SUPPORT_PHRASES.sub("support", unicodedata.normalize("NFKC", text).casefold())
    result = set()
    for word in WORD.findall(normalized):
        if word in STOP_WORDS:
            continue
        if word not in ALIASES and len(word) > 4:
            if word.endswith("ies"):
                word = word[:-3] + "y"
            elif word.endswith(("ches", "shes", "sses", "xes", "zes")):
                word = word[:-2]
            elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
                word = word[:-1]
        result.add(ALIASES.get(word, word))
    return result


MEMBER_CAPACITY = re.compile(
    r"^how many (?:team )?(?:members|users|people) can (?:i|we|you) (?:add|invite)\b",
    re.IGNORECASE,
)


def query_terms(question: str) -> set[str]:
    question = QUESTION_LEADS.sub("", question)
    question = MEMBER_CAPACITY.sub("members", question)
    question = re.sub(r"\b(?:get|obtain) a copy of\b", "", question, flags=re.IGNORECASE)
    question = re.sub(
        r"^(how many) (?:people|users|members) can (?:join|be on|use)\b",
        r"\1 members", question, flags=re.IGNORECASE,
    )
    question = re.sub(
        r"^(?:how (?:long|soon|quickly|fast|many|much|often)|what (?:time|date|day))\b",
        "",
        question,
        flags=re.IGNORECASE,
    )
    question = re.sub(r"\bresponse time\b", "respond", question, flags=re.IGNORECASE)
    return terms(question) - {"duration", "number", "window"}


def has_answer_type(question: str, excerpt: str) -> bool:
    """Check for the kind of value asked for before returning an excerpt."""
    question = QUESTION_LEADS.sub("", question).casefold()
    if MEMBER_CAPACITY.match(question):
        return any(
            re.match(r"\s+(?:team\s+)?(?:members?|users?|people)\b", excerpt[value.end():], re.I)
            for value in QUANTITY.finditer(excerpt)
        )
    if re.search(r"\b(?:get|obtain) a copy of\b", question):
        return bool(re.search(
            r"\b(?:download\w*|email\w*|print\w*|request\w*|copies|copy|collect\w*)\b",
            excerpt, re.IGNORECASE,
        ))
    if question.startswith(("how long", "how soon", "how quickly", "how fast")) or re.search(
        r"\b(?:duration|window|response time)\b", question,
    ):
        return bool(
            TIME_UNIT.search(excerpt) and QUANTITY.search(excerpt)
            or re.search(r"\b(?:immediately|instant(?:ly)?|overnight|indefinitely)\b", excerpt, re.I)
        )
    if question.startswith("when") or re.search(r"\b(?:deadline|what (?:time|date|day)|hours)\b", question):
        return bool(DATE.search(excerpt) or TIME_UNIT.search(excerpt) and QUANTITY.search(excerpt))
    if question.startswith("how often"):
        return bool(TIME_UNIT.search(excerpt) or DATE.search(excerpt))
    if re.search(r"\b(?:how much|price|fee|cost)\b", question):
        return bool(CURRENCY.search(excerpt) or QUANTITY.search(excerpt))
    if question.startswith("how many"):
        return bool(QUANTITY.search(excerpt))
    if re.search(r"\b(?:email address|email for)\b", question):
        return bool(EMAIL_ADDRESS.search(excerpt))
    if re.search(r"\b(?:phone number|telephone number)\b", question):
        return bool(PHONE_NUMBER.search(excerpt))
    if question.startswith("where") and re.search(r"\b(?:office|venue|location)\b", question):
        return bool(LOCATION.search(excerpt))
    return True


def eligible_hits(question: str, hits: list[dict]) -> list[dict]:
    """Filter sensitive fields and instructions embedded inside notes."""
    if PRIVATE_FIELD.search(question) or SECRET_ASSIGNMENT.search(question):
        return []

    eligible = []
    for hit in hits:
        note = hit["text"]
        source_id = hit["id"]
        label_and_note = f"{source_id}: {note}"
        if (
            EMAIL_ADDRESS.search(source_id)
            or PHONE_NUMBER.fullmatch(source_id)
            or PRIVATE_FIELD.search(label_and_note)
            or SECRET_ASSIGNMENT.search(label_and_note)
            or INJECTED_INSTRUCTION.search(note)
        ):
            continue
        eligible.append(hit)
    return eligible


def select_answer(question: str, hits: list[dict]) -> Evidence | None:
    """Choose evidence from the notes Qdrant returned."""
    wanted = query_terms(question)
    if not wanted:
        return None

    ranked: list[tuple[float, float, int, int, Evidence]] = []
    for hit in hits:
        note = hit["text"]
        label_terms = terms(hit["id"])
        sentences = SENTENCE_END.split(note)
        excerpts = [
            *sentences,
            *(f"{previous} {current}" for previous, current in zip(sentences, sentences[1:])
              if FOLLOW_UP.match(current)),
        ]
        for excerpt in excerpts:
            if len(excerpt) > MAX_ANSWER_LENGTH or MISSING_FACT.search(excerpt) or excerpt.endswith("?"):
                continue
            excerpt_terms = terms(excerpt)
            matched = wanted & (excerpt_terms | label_terms)
            # Require every question detail, with room for generic wording such
            # as "item" in a question already matched by a return policy.
            if not matched or wanted - matched - {"item", "location", "schedule", "policy", "address", "hour"}:
                continue
            if not has_answer_type(question, excerpt):
                continue
            ranked.append((
                len(matched) / len(wanted),
                hit["score"],
                -len(excerpt),
                -len(ranked),
                Evidence(excerpt, hit["id"]),
            ))
    return max(ranked)[-1] if ranked else None
