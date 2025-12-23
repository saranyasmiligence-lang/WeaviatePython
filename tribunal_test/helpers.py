# helpers.py
from dotenv import load_dotenv
load_dotenv()  # MUST be loaded before os.getenv() usage

import os

import weaviate
from weaviate.auth import Auth
from typing import Literal

# collection names (single place)
class CollectionName:
    ILOT_CHUNKS = os.getenv("COLLECTION_NAME")
    # MOVIES = "Movies"

# very small intent classifier to choose target vector
def choose_vector_for_query(query: str) -> str:
    q = query.lower()
    # simple keyword rules (you can replace this with a small classifier later)
    legal_keywords = ["why", "reason", "reasoning", "legal", "test", "applied", "grounds", "justif", "jurisprudence"]
    topic_keywords = ["harassment", "dismissal", "compensation", "leave", "wages", "working hours", "union", "contract"]
    entity_keywords = ["company", "employer", "respondent", "applicant", "name", "person", "org"]

    if any(kw in q for kw in legal_keywords):
        return "legal_reasoning"
    if any(kw in q for kw in topic_keywords):
        return "metadata_topics"
    if any(kw in q for kw in entity_keywords):
        return "entity_vector"
    # fallback to default semantic
    return "default_semantic"
