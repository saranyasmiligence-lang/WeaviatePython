import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import io
import re
import json
import hashlib
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Tuple, Optional
from wv_client_conn import get_client
from dotenv import load_dotenv
load_dotenv()

import boto3
from pypdf import PdfReader
from typing import Dict, List

import nltk
# nltk.download("punkt")
def ensure_nltk():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")
    try:
        nltk.data.find("tokenizers/punkt_tab/english")
    except LookupError:
        nltk.download("punkt_tab")

ensure_nltk()

import spacy
from spacy.pipeline import EntityRuler
nlp = spacy.load("en_core_web_trf")

def add_iloat_legal_ruler(nlp):
    # avoid adding twice in reloads
    if "entity_ruler" in nlp.pipe_names:
        return nlp

    ruler = nlp.add_pipe("entity_ruler", before="ner")

    patterns = [
        # core tribunals / actors
        {"label": "ORG", "pattern": "International Labour Organization"},
        {"label": "ORG", "pattern": "International Labour Organisation"},
        {"label": "ORG", "pattern": "ILO Administrative Tribunal"},
        {"label": "ORG", "pattern": "International Atomic Energy Agency"},
        {"label": "ORG", "pattern": "United Nations"},
        {"label": "ORG", "pattern": "Joint Appeals Committee"},
        {"label": "ORG", "pattern": "Administrative Committee on Co-ordination"},

        # common legal roles / bodies
        {"label": "ORG", "pattern": "Staff Council"},
        {"label": "ORG", "pattern": "Staff Association"},
        {"label": "ORG", "pattern": "Board of Governors"},
        {"label": "ORG", "pattern": "Permanent Mission"},
        {"label": "ORG", "pattern": "Division of Personnel"},
        {"label": "ORG", "pattern": "Division of Languages"},

        # abbreviations (IAEA, ACC, ILO, etc.)
        {"label": "ORG", "pattern": [{"TEXT": {"REGEX": "^[A-Z]{2,8}$"}}]},

        # legal instruments
        {"label": "LAW", "pattern": [{"LOWER": "staff"}, {"LOWER": "regulation"}]},
        {"label": "LAW", "pattern": [{"LOWER": "staff"}, {"LOWER": "rule"}]},
        {"label": "LAW", "pattern": [{"LOWER": "provisional"}, {"LOWER": "staff"}, {"LOWER": "regulations"}]},
        {"label": "LAW", "pattern": [{"LOWER": "statute"}]},
        {"label": "LAW", "pattern": [{"TEXT": {"REGEX": r"SEC/NOT/\d+"}}]},
    ]

    ruler.add_patterns(patterns)
    return nlp

nlp = add_iloat_legal_ruler(nlp)

import weaviate
from weaviate.classes.query import Filter

from tribunal_test.ilot_collection import create_iloat_schema
from tribunal_test.auto_keywords import generate_keywords_for_chunks
from tribunal_test.chunk_entities import extract_legal_articles, extract_case_citations, extract_outcome, extract_remedy_types, extract_topics, extract_precedent_strength

# ============ CONFIG ============
client = get_client()

S3_BUCKET = os.getenv("BUCKET_NAME")
S3_PREFIX = os.getenv("BUCKET_PREFIX", "test_tribunal/")
# S3_KEYS = [
#     "newfiles/JNO_86_15thSession_1965.pdf",
#     "newfiles/JNO_1312_76thSession_1994.pdf",
# ]

# WEAVIATE_URL = "https://YOUR-CLUSTER.weaviate.network"
# WEAVIATE_API_KEY = "WEAVIATE_API_KEY"
# OPENAI_API_KEY = "OPENAI_API_KEY"

COLLECTION_NAME = os.getenv("COLLECTION_NAME")


# ============ STEP 1: S3 → PDF TEXT ============

s3 = boto3.client("s3")

def list_s3_files(bucket, prefix):
    keys = []
    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        contents = page.get("Contents", [])
        for obj in contents:
            key = obj["Key"]
            if key.endswith(".pdf"):    # filter only PDFs
                keys.append(key)

    return keys


def load_pdf_from_s3(bucket: str, key: str) -> bytes:
    obj = s3.get_object(Bucket=bucket, Key=key)
    return obj["Body"].read()

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.replace("\x00", " ").strip()
        pages_text.append(f"\n\n[[PAGE {i+1}]]\n{text}")
    return "\n".join(pages_text)

def basic_clean(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)       # collapse spaces
    text = re.sub(r"\n{3,}", "\n\n", text)    # collapse newlines

    # remove recurring boilerplate (tune per corpus)
    boilerplate_patterns = [
        r"Registry translation.*authoritative",
        r"Last update.*\d{4}",
        r"Administrative Tribunal.*Session",
        r"INTERNATIONAL LABOUR ORGANISATION.*TRIBUNAL",
    ]
    for pat in boilerplate_patterns:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)

    return text.strip()


# ============ STEP 2: METADATA + CHUNKING ============

@dataclass
class DocMeta:
    doc_id: str
    case_no: str
    case_title: str
    tribunal: str = "ILOAT"
    session: str = ""
    year: Optional[int] = None
    decision_date: str = ""
    language: str = "en"
    respondent_org: str = ""
    applicant_names: List[str] = None
    source_s3_uri: str = ""


def extract_doc_metadata(text: str, doc_id: str, source_s3_uri: str = "") -> DocMeta:
    """
    Robust ILOAT metadata extraction.
    - Searches header area first to avoid body dates.
    - Handles ILOAT formatting variants.
    """

    # ---- helper: search in a given region ----
    def pick(regex, region, default=""):
        m = re.search(regex, region, flags=re.IGNORECASE | re.MULTILINE)
        return m.group(1).strip() if m else default

    # ---- limit to header area to avoid picking random body dates ----
    # usually first 1500–2500 chars covers header + summary for ILOAT PDFs
    header = text[:2500]

    # ---- CASE NUMBER ----
    case_no_raw = (
        pick(r"Judgment\s*No\.?\s*([0-9]+)", header) or
        pick(r"JUDGMENT\s*No\.?\s*([0-9]+)", header) or
        pick(r"JUDGMENT\s*([0-9]{2,5})", header)
    )

    # ---- CASE TITLE ----
    title_raw = (
        pick(r"In\s+re\s+([A-Z0-9_\-\s]+)", header) or
        pick(r"IN\s+RE\s+([A-Z0-9_\-\s]+)", header)
    )
    # clean title a bit (remove trailing “Judgment …”, “The Administrative Tribunal”, etc.)
    if title_raw:
        title_raw = re.sub(r"\bJudgment\b.*", "", title_raw, flags=re.IGNORECASE).strip()
        title_raw = re.sub(r"\bThe Administrative Tribunal\b.*", "", title_raw, flags=re.IGNORECASE).strip()

    # ---- SESSION ----
    session = (
        pick(r"([A-Za-z\- ]+Session)", header) or
        pick(r"(Ordinary Session)", header)
    )
    session = session.upper().strip() if session else ""

    # ---- DECISION DATE ----
    def find_all(regex, region):
        return [m.group(1).strip()
                for m in re.finditer(regex, region, flags=re.IGNORECASE | re.MULTILINE)]

    header = text[:3000]
    tail   = text[-3000:]   # last part often contains final delivery line

    # Prefer strong patterns first
    candidates = (
        find_all(r"Delivered.*?Geneva.*?on\s+([0-9]{1,2}\s+[A-Za-z]+\s+[0-9]{4})", header + tail) +
        find_all(r"Delivered.*?on\s+([0-9]{1,2}\s+[A-Za-z]+\s+[0-9]{4})", header + tail) +
        find_all(r"Geneva[, ]+\s*([0-9]{1,2}\s+[A-Za-z]+\s+[0-9]{4})", header + tail)
    )

    decision_date = candidates[-1] if candidates else ""

    year = None
    if decision_date:
        try:
            year = int(decision_date.split()[-1])
        except Exception:
            year = None

    # ---- RESPONDENT ----
    respondent = (
        pick(
            r"against\s+the\s+(.+?)(?=\s*(?:\(|,|\.|\n|on\s+\d{1,2}\s+[A-Za-z]+\s+\d{4}|in\s+Geneva))",
            header,
            default=""
        )
        or pick(
            r"against\s+(.+?)(?=\s*(?:\(|,|\.|\n|on\s+\d{1,2}\s+[A-Za-z]+\s+\d{4}|in\s+Geneva))",
            header,
            default=""
        )
    ).strip()

    # clean trailing boilerplate / stray tokens
    if respondent:
        respondent = re.sub(
            r"\b(The Administrative Tribunal|Administrative Tribunal|Judgment\s*No\.?.*|ILOAT|Tribunal)\b.*$",
            "",
            respondent,
            flags=re.I
        ).strip(" ,;:-")


    # ---- APPLICANT ----
    applicant = (
        pick(
            # handles "Complaint filed by Mr. X against ..."
            r"Complaint\s+(?:filed\s+)?by\s+(.+?)(?=\s+against\b)",
            header,
            default=""
        )
        or pick(
            # sometimes "filed by X against ..."
            r"filed\s+by\s+(.+?)(?=\s+against\b)",
            header,
            default=""
        )
        or pick(
            # fallback: "The complainant, Mr. X, ..."
            r"The\s+complainant[, ]+\s*(?:Mr\.|Ms\.|Mrs\.)?\s*([A-Z][\w\-\s'’\.]+?)(?=,|\n|against\b)",
            header,
            default=""
        )
    ).strip(" ,;:-")

    # optional: if still missing, use title_raw (but only if it looks like a name)
    if not applicant and title_raw:
        cand = title_raw.title().strip()
        # heuristic: 1–4 tokens, mostly alphabetic
        toks = cand.split()
        if 1 <= len(toks) <= 4 and all(t[0].isalpha() for t in toks):
            applicant = cand

    applicants = [applicant] if applicant else []


    # ---- normalize outputs ----
    case_no = f"Judgment No. {case_no_raw}" if case_no_raw else ""
    case_title = f"In re {title_raw.title()}" if title_raw else ""

    return DocMeta(
        doc_id=doc_id,
        case_no=case_no,
        case_title=case_title,
        session=session,
        year=year,
        decision_date=decision_date,
        respondent_org=respondent,
        applicant_names=applicants,
        source_s3_uri=source_s3_uri,
    )


def split_into_sections(text: str) -> List[Tuple[str, str]]:
    """
    Split into coarse legal sections using ILOAT markers.
    Returns list of (section_name, section_text).
    """
    markers = [
        ("facts", r"\nA\.\s"),
        ("issues", r"\nB\.\s"),
        ("reply", r"\nC\.\s"),
        ("additional", r"\nD\.\s"),
        ("reasoning", r"\nCONSIDERATIONS|\nCONSIDERING"),
        ("holding_order", r"\nDECIDES|\nFOR THESE REASONS"),
    ]

    hits = []
    for name, pat in markers:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            hits.append((name, m.start()))

    if not hits:
        return [("reasoning", text)]

    hits.sort(key=lambda x: x[1])
    sections = []
    for i, (name, start) in enumerate(hits):
        end = hits[i+1][1] if i+1 < len(hits) else len(text)
        sec_text = text[start:end].strip()
        sections.append((name, sec_text))
    return sections


def approx_token_count(s: str) -> int:
    return max(1, len(s) // 4)  # heuristic


def chunk_section(
    section_text: str,
    target_tokens: int = 700,
    overlap_tokens: int = 100
) -> List[str]:
    """
    Sentence-aware chunking with overlap.
    """
    sentences = nltk.sent_tokenize(section_text)
    chunks, cur, cur_tokens = [], [], 0

    for sent in sentences:
        t = approx_token_count(sent)

        if cur_tokens + t > target_tokens and cur:
            chunks.append(" ".join(cur))

            # overlap
            overlap = []
            overlap_toks = 0
            for s in reversed(cur):
                st = approx_token_count(s)
                if overlap_toks + st > overlap_tokens:
                    break
                overlap.insert(0, s)
                overlap_toks += st

            cur = overlap[:]
            cur_tokens = sum(approx_token_count(x) for x in cur)

        cur.append(sent)
        cur_tokens += t

    if cur:
        chunks.append(" ".join(cur))

    return chunks

# optional cleanup for entities (lowercase words)
ENTITY_NOISE = {
    "tribunal", "agency", "committee", "staff", "regulations", "rules",
    "judgment", "session"
}

ABBREV_ORG_REGEX = r"\b[A-Z]{2,8}\b"  # IAEA, ACC, ILO, PFR, CC, etc.

# remove common junk tokens produced by PDF headers / section markers
ABBREV_BLACKLIST = {
    "PAGE","DECIDES","DECISION","NOT","SEC",
    "VII","XV","II","IV","V","VI",
    "A","B","C","D","E","F"
}

# (optional) more uppercase noise words you don't want as orgs
ABBREV_NOISE = ABBREV_BLACKLIST | {
    "MR", "MS", "MRS", "DR", "JR", "SR"
}

PERSON_NOISE = {
    "but", "and", "or", "decision", "page", "tribunal", "agency",
    "committee", "considering"
}

def extract_entities(chunk_text: str) -> Dict[str, List[str]]:
    """
    Legal-aware NER for tribunal text.
    Returns persons/orgs/places (+laws if enabled).
    """
    doc = nlp(chunk_text)

    persons, orgs, places, laws = set(), set(), set(), set()

    for ent in doc.ents:
        txt = ent.text.strip()
        txt = re.sub(r"\s+", " ", txt)  # collapse spaces
        low = txt.lower()

        # skip noisy generic words
        if low in ENTITY_NOISE:
            continue

        if ent.label_ == "PERSON":
            if low in PERSON_NOISE or len(txt) <= 2:
                continue
            persons.add(txt)

        elif ent.label_ in ("ORG", "NORP"):
            if txt in ABBREV_BLACKLIST:
                continue
            orgs.add(txt)

        elif ent.label_ in ("GPE", "LOC", "FAC"):
            places.add(txt)

        elif ent.label_ in ("LAW", "EVENT"):
            laws.add(txt)

    # --- fallback: catch uppercase org abbreviations spaCy may miss ---
    for ab in re.findall(ABBREV_ORG_REGEX, chunk_text):
        ab = ab.strip()

        # hard blacklist (PAGE, DECIDES, roman numerals, section letters...)
        if ab in ABBREV_NOISE:
            continue

        # also skip if lowercase version is noisy (rare but safe)
        if ab.lower() in ENTITY_NOISE:
            continue

        orgs.add(ab)

    return {
        "persons": sorted(persons),
        "orgs": sorted(orgs),
        "places": sorted(places),
        # "laws": sorted(laws),  # enable only if schema has laws field
    }


def make_chunk_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_chunks(text: str, meta: DocMeta) -> List[Dict[str, Any]]:
    sections = split_into_sections(text)
    all_chunks = []
    counter = 1
    # build raw chunks first (without keywords)
    raw_chunk_texts = []
    raw_objs = []

    for sec_name, sec_text in sections:
        subchunks = chunk_section(sec_text)

        for sc in subchunks:
            entities = extract_entities(sc)
            chash = make_chunk_hash(sc)
            legal_articles_cited = extract_legal_articles(sc)
            case_citations = extract_case_citations(sc)
            outcome = extract_outcome(sc) if sec_name in ("holding_order","reasoning","additional") else ""
            remedy_type = extract_remedy_types(sc)
            topics = extract_topics(sc)
            precedent_strength = extract_precedent_strength(sec_name, case_citations)

            chunk_obj = {
                **asdict(meta),

                "chunk_id": f"{meta.case_no.replace(' ', '').replace('.', '').lower()}_{sec_name}_{counter:02d}",
                "chunk_type": sec_name,
                "para_range": "",

                "procedural_stage": sec_name,
                "topics": topics,               # fill later via rules/classifier
                "remedy_type": remedy_type,
                "outcome": outcome,
                "precedent_strength": precedent_strength,

                "legal_articles_cited": legal_articles_cited,
                "case_citations": case_citations,

                "decision_keywords": [],
                "meta_keywords": [],

                "entities_persons": entities["persons"],
                "entities_orgs": entities["orgs"],
                "entities_places": entities["places"],

                "chunk_text": sc.strip(),

                "embedding_model": "text-embedding-3-large",
                "vector_version": "v1",
                "chunk_hash": chash,
                "review_status": "draft",
                "created_at": None
            }

            # all_chunks.append(chunk_obj)
            raw_chunk_texts.append(sc.strip())
            raw_objs.append(chunk_obj)
            counter += 1
    # ✅ generate keywords at doc-level
    kw_list = generate_keywords_for_chunks(raw_chunk_texts, nlp)

    # attach keywords to each chunk
    for obj, kws in zip(raw_objs, kw_list):
        obj["meta_keywords"] = kws["meta_keywords"]
        obj["decision_keywords"] = kws["decision_keywords"]
        all_chunks.append(obj)

    return all_chunks


# ============ STEP 3: WEAVIATE BATCH IMPORT (AUTO-EMBED) ============

def connect_weaviate():
    return client
    # return weaviate.connect_to_weaviate_cloud(
    #     cluster_url=WEAVIATE_URL,
    #     auth_credentials=weaviate.auth.AuthApiKey(WEAVIATE_API_KEY),
    #     headers={"X-OpenAI-Api-Key": OPENAI_API_KEY}
    # )

def batch_import_chunks(client, chunks: List[Dict[str, Any]], batch_size: int = 100):
    col = client.collections.get(COLLECTION_NAME)

    # optional: skip duplicates by chunk_hash
    existing_hashes = set()
    # You can disable this if large scale; use only in initial prototyping.
    # res = col.query.fetch_objects(limit=10000, return_properties=["chunk_hash"])
    # for o in res.objects:
    #     existing_hashes.add(o.properties.get("chunk_hash"))

    inserted = 0
    with col.batch.dynamic() as batch:
        for ch in chunks:
            if ch["chunk_hash"] in existing_hashes:
                continue
            batch.add_object(properties=ch)
            inserted += 1

    return inserted


# ============ MAIN RUNNER ============

def ingest_one_pdf(bucket: str, key: str, client) -> int:
    s3_uri = f"s3://{bucket}/{key}"
    doc_id = key.replace("/", "_").replace(".pdf", "")

    pdf_bytes = load_pdf_from_s3(bucket, key)
    raw_text = extract_text_from_pdf(pdf_bytes)
    clean_text = basic_clean(raw_text)

    meta = extract_doc_metadata(clean_text, doc_id=doc_id, source_s3_uri=s3_uri)
    chunks = build_chunks(clean_text, meta)

    inserted = batch_import_chunks(client, chunks)
    print(f"✅ {key}: {len(chunks)} chunks created, {inserted} inserted.")
    return inserted


if __name__ == "__main__":
    client = connect_weaviate()
    try:
        create_iloat_schema(client, COLLECTION_NAME) 
        
        S3_KEYS = list_s3_files(S3_BUCKET, S3_PREFIX)
        print("Files found:", S3_KEYS)

        total = 0
        for key in S3_KEYS:
            try:
                total += ingest_one_pdf(S3_BUCKET, key, client)
            except Exception as e:
                print(f"\n❌ Failed for key: {key}")
                print("Error:", repr(e))
                raise   # re-raise so you still see full traceback

        print(f"\n🎉 DONE. Total chunks inserted: {total}")
    finally:
        client.close()
