import re
import math
from collections import Counter, defaultdict
from typing import List, Dict, Tuple

# ----------------------------
# 1) Stopwords / noise terms for ILOAT legal PDFs
# ----------------------------
LEGAL_NOISE = {
    "tribunal", "agency", "committee", "staff", "regulations", "rules",
    "complainant", "respondent", "director general", "director", "personnel",
    "judgment", "session", "administrative", "international", "organisation",
    "organization", "member state", "general assembly", "united nations",
    "secretary general", "statute", "article", "paragraph", "decision",
    "case", "plea", "pleas", "counsel", "registrar"
}

EXTRA_STOP = {
    "that","this","these","those","who","whom","whose","which","what",
    "its","their","his","her","utmost","case","facts","decision",
    "first","secondly","instance","said","plain","evidence","reasons"
}

def normalize_phrase(p: str) -> str:
    p = p.lower().strip()
    p = re.sub(r"\s+", " ", p)
    p = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", p)
    return p

def is_noise(p: str) -> bool:
    # too short or pure numbers
    if len(p) < 3 or p.isdigit():
        return True
    # generic legal noise
    if p in LEGAL_NOISE or p in EXTRA_STOP:
        return True
    
    if p.split()[0] in EXTRA_STOP or p.split()[-1] in EXTRA_STOP:
        return True
    return False


# ----------------------------
# 2) Candidate extraction from a chunk
# ----------------------------
def extract_candidates(chunk_text: str, nlp) -> List[str]:
    """
    Extract noun phrases + simple bigrams from chunk text.
    """
    doc = nlp(chunk_text)
    cands = set()

    # spaCy noun chunks
    for nc in doc.noun_chunks:
        p = normalize_phrase(nc.text)
        if not is_noise(p):
            cands.add(p)

    # add bigrams from tokens (helps if noun_chunks misses phrases)
    tokens = [t.text.lower() for t in doc if t.is_alpha and not t.is_stop]
    for i in range(len(tokens) - 1):
        bg = normalize_phrase(tokens[i] + " " + tokens[i + 1])
        if not is_noise(bg):
            cands.add(bg)

    return list(cands)


# ----------------------------
# 3) Build document-level DF (document frequency)
# ----------------------------
def build_df(all_chunks: List[str], nlp) -> Dict[str, int]:
    """
    DF = number of chunks containing phrase.
    Used to approximate IDF.
    """
    df = defaultdict(int)
    for text in all_chunks:
        seen = set(extract_candidates(text, nlp))
        for p in seen:
            df[p] += 1
    return df


# ----------------------------
# 4) Score candidates in a chunk (TF * IDF-like)
# ----------------------------
def score_chunk_candidates(
    chunk_text: str,
    df: Dict[str, int],
    total_chunks: int,
    nlp
) -> List[Tuple[str, float]]:
    """
    Score phrases by TF * log((N+1)/(df+1)).
    """
    cands = extract_candidates(chunk_text, nlp)
    if not cands:
        return []

    # term frequency inside chunk
    norm_text = chunk_text.lower()
    tf = Counter()
    for p in cands:
        tf[p] = len(re.findall(rf"\b{re.escape(p)}\b", norm_text))

    scored = []
    for p, t in tf.items():
        idf = math.log((total_chunks + 1) / (df.get(p, 0) + 1)) + 1.0
        scored.append((p, t * idf))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


# ----------------------------
# 5) Public API: generate keywords for all chunks
# ----------------------------
def generate_keywords_for_chunks(
    chunk_texts: List[str],
    nlp,
    top_meta: int = 10,
    top_decision: int = 6
) -> List[Dict[str, List[str]]]:
    """
    Returns list aligned with chunk_texts:
    [{
      "meta_keywords": [...],
      "decision_keywords": [...]
    }, ...]
    """
    df = build_df(chunk_texts, nlp)
    N = len(chunk_texts)

    results = []
    for text in chunk_texts:
        scored = score_chunk_candidates(text, df, N, nlp)

        meta = [p for p, _ in scored][:top_meta]

        # decision keywords = nicer, longer phrases preferred
        decision = sorted(
            meta,
            key=lambda p: (len(p.split()), len(p)),  # prefer multiword + longer
            reverse=True
        )[:top_decision]

        # Title case for display
        decision = [p.title() for p in decision]

        results.append({
            "meta_keywords": meta,
            "decision_keywords": decision
        })

    return results
