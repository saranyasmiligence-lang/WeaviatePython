import weaviate
import weaviate.classes as wvc
from weaviate.classes.config import Configure, Property, DataType, Tokenization
# import os
# from dotenv import load_dotenv
# load_dotenv()
# from wv_client_conn import get_client

# client = get_client()  # you already have this

def create_iloat_schema(client,collection_name):
    print("Collection name:", collection_name)
    # If collection already exists, skip creation
    if client.collections.exists(collection_name):
        print("ILOATChunk already exists.")
        return

    client.collections.create(
        name=collection_name,
        description="ILOAT tribunal chunks for hybrid search + RAG.",

        # ✅ Auto-embedding on import (OpenAI vectorizer)
        # For v4.16.4+ use vector_config (not vectorizer_config)
        # vector_config=Configure.Vectors.text2vec_cohere(model="embed-v4.0"),
        generative_config=Configure.Generative.cohere(model="command-a-03-2025"),

        properties=[
            # ---------- Identification ----------
            Property(name="doc_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="chunk_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="case_no", data_type=DataType.TEXT),
            Property(name="case_title", data_type=DataType.TEXT),
            Property(name="tribunal", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="session", data_type=DataType.TEXT),
            Property(name="year", data_type=DataType.INT),
            Property(name="decision_date", data_type=DataType.TEXT),  # keep TEXT since you store "31 January 1994"
            Property(name="language", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="source_s3_uri", data_type=DataType.TEXT),

            # ---------- Parties / Org ----------
            Property(name="applicant_names", data_type=DataType.TEXT_ARRAY),
            Property(name="respondent_org", data_type=DataType.TEXT),

            # ---------- Structure ----------
            Property(name="chunk_type", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="para_range", data_type=DataType.TEXT),
            Property(name="procedural_stage", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),

            # ---------- Legal / Topics ----------
            Property(name="topics", data_type=DataType.TEXT_ARRAY, tokenization=Tokenization.FIELD),
            Property(name="remedy_type", data_type=DataType.TEXT_ARRAY, tokenization=Tokenization.FIELD),
            Property(name="outcome", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="precedent_strength", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),

            Property(name="legal_articles_cited", data_type=DataType.TEXT_ARRAY),
            Property(name="case_citations", data_type=DataType.TEXT_ARRAY),

            # ---------- Search boosts ----------
            Property(name="decision_keywords", data_type=DataType.TEXT_ARRAY),
            Property(name="meta_keywords", data_type=DataType.TEXT_ARRAY),

            # ---------- Entities ----------
            Property(name="entities_persons", data_type=DataType.TEXT_ARRAY),
            Property(name="entities_orgs", data_type=DataType.TEXT_ARRAY),
            Property(name="entities_places", data_type=DataType.TEXT_ARRAY),

            # ---------- Core text (vectorized) ----------
            Property(name="chunk_text", data_type=DataType.TEXT),

            # ---------- Maintenance ----------
            Property(name="embedding_model", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="vector_version", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="chunk_hash", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="review_status", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="created_at", data_type=DataType.TEXT),  # you store None now; keep TEXT or DATE later
        ],
        vector_config=[
            # 1️⃣ General semantic understanding
            Configure.Vectors.text2vec_cohere(
                name="default_semantic",
                source_properties=["chunk_text"],
                model="embed-v4.0",  
            ),

            # 2️⃣ Legal reasoning vector
            Configure.Vectors.text2vec_cohere(
                name="legal_reasoning",
                source_properties=[
                    "chunk_text",
                    "legal_articles_cited",
                    "topics",
                    "precedent_strength"
                ],
                model="embed-v4.0",  
            ),

            # 3️⃣ Topic / metadata vector
            Configure.Vectors.text2vec_cohere(
                name="metadata_topics",
                source_properties=[
                    "topics",
                    "remedy_type",
                    "outcome",
                    "decision_keywords"
                ],
                model="embed-v4.0",
            ),
        ]
    )

    print("✅ Created ILOATChunk schema.")