import re

ARTICLE_PATTERNS = [
    r"Article\s+[IVXLC]+\b(?:,\s*paragraph\s*[A-Z0-9]+\b)?",
    r"Articles\s+[IVXLC]+(?:\s*,\s*[IVXLC]+)*",
    r"Regulation\s+\d+\.\d+(?:\([a-z0-9]+\))?",
    r"Regulations\s+\d+\.\d+(?:\([a-z0-9]+\))?(?:\s*,\s*\d+\.\d+)*",
    r"Rule\s+\d+\.\d+(?:\.\d+)?(?:\([A-Z0-9]+\))?",
    r"Rules\s+\d+\.\d+(?:\.\d+)?(?:\([A-Z0-9]+\))?(?:\s*,\s*\d+\.\d+)*",
    r"Staff Regulation\s+\d+\.\d+",
    r"Staff Rule\s+\d+\.\d+(?:\.\d+)?",
    r"SEC/NOT/\d+"
]

def normalize_phrase(p: str) -> str:
    p = p.lower().strip()
    p = re.sub(r"\s+", " ", p)
    p = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", p)
    return p

def extract_legal_articles(chunk_text: str) -> list[str]:
    found = []
    for pat in ARTICLE_PATTERNS:
        found += re.findall(pat, chunk_text, flags=re.IGNORECASE)
    # normalize + dedupe
    found = [normalize_phrase(x) for x in found]
    return sorted(set(found))

def extract_case_citations(chunk_text: str) -> list[str]:
    pats = [
        r"Judgment\s+No\.?\s*\d{2,5}",
        r"Judgment\s+\d{2,5}\s*\(in re [^)]+\)",
        r"in re\s+[A-Z][A-Za-z\- ]+"
    ]
    out = []
    for pat in pats:
        out += re.findall(pat, chunk_text, flags=re.IGNORECASE)
    out = [x.strip() for x in out]
    return sorted(set(out))

OUTCOME_RULES = [
    ("set_aside", r"\b(set aside|quashed|annulled)\b"),
    ("dismissed", r"\b(dismissed|rejected|denied)\b"),
    ("allowed", r"\b(allowed|upheld|granted)\b"),
    ("reinstatement", r"\b(reinstat|restore|reintegrat)\w*"),
]

def extract_outcome(text: str) -> str:
    t = text.lower()
    for label, pat in OUTCOME_RULES:
        if re.search(pat, t):
            return label
    return ""

REMEDY_RULES = [
    ("reinstatement", r"\b(reinstat|restore)\w*"),
    ("compensation", r"\b(compensation|damages|indemnity)\b"),
    ("costs", r"\b(costs?|fees?)\b"),
    ("promotion_regrading", r"\b(regrad|promot)\w*"),
]

def extract_remedy_types(text: str) -> list[str]:
    t = text.lower()
    rem = []
    for label, pat in REMEDY_RULES:
        if re.search(pat, t):
            rem.append(label)
    return rem

TOPIC_TERMS = {
    "rotation_policy": ["rotation policy", "rotation"],
    "non_renewal_fixed_term": ["non-renewal", "not be renewed", "fixed-term"],
    "home_leave_exit_visa": ["home leave", "exit visa"],
    "staff_independence": ["instructions from", "external influence"]
}

def extract_topics(text: str) -> list[str]:
    t = text.lower()
    topics = []
    for topic, terms in TOPIC_TERMS.items():
        if any(term in t for term in terms):
            topics.append(topic)
    return topics

def extract_precedent_strength(sec_name: str, case_citations: list[str]) -> str:
    if sec_name == "holding_order":
        return "binding"
    if case_citations:
        return "cited"
    return "none"
