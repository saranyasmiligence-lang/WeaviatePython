# recommend_app.py
import uvicorn
from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel
from typing import List
from weaviate.classes.query import GenerativeConfig, Filter
from helpers import choose_vector_for_query, CollectionName
from weaviate.agents.query import QueryAgent
from weaviate_agents.classes import QueryAgentCollectionConfig

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wv_client_conn import get_client

app = FastAPI(title="Tribunal AI - Recommendations", version="0.1")

PAGE_SIZE = 5  # how many chunks to retrieve for context
max_words = 1500

# Response model
class RecResponse(BaseModel):
    recommendation: str
    query_string: str
    used_vector: str
    retrieved_chunks: List[dict]

class AgentResponse(BaseModel):
    action:str
    query_string:str
    used_vector: str
    retrieved_chunks: List[dict]

@app.get("/ask", response_model=RecResponse)
def ask(ask: str = Query(..., description="User natural-language query")):
    # basic input
    query_string = ask.strip()
    if not query_string:
        raise HTTPException(status_code=400, detail="Empty query")

    # choose vector based on intent
    target_vector = choose_vector_for_query(query_string)
    print(f"Target Vector chosed: {target_vector}")

    try:
        # client = connect_to_weaviate()
        # use context manager style to ensure close
        with get_client() as client:
            # get the collection handle
            coll = client.collections.use(CollectionName.ILOT_CHUNKS)
            # print(coll.config.get())

            # 1) retrieve top chunks from target vector
            # we use a vector search (near_vector) -- if you have hybrid/hybrid+filter, adjust accordingly
            # Here we pass query_text as user query converted to embedding by Weaviate's text2vec (server side).
            # Use .query.near_text if you'd rather let Weaviate embed the query text
            results = coll.query.near_text(
                query=query_string,
                target_vector=target_vector,
                limit=PAGE_SIZE
            )

            retrieved = [obj.properties for obj in results.objects]

            # 2) Build a grouped_task prompt for RAG (include retrieved chunks)
            context_text = "\n\n".join(
                f"Chunk {i+1}: {r.get('chunk_text','')}" for i, r in enumerate(retrieved)
            )

            full_task_prompt = f"""
You are a tribunal legal assistant specializing in international tribunal judgments.
Answer the user's question using ONLY the provided context. 
Do not give opinions or add information not present in the context.
Answer concisely in under {max_words} words.

USER QUERY:
{query_string}

CONTEXT:
{context_text}

**Answer Format Requirements:**
- Use concise bullet points.
- Cite case number (and page/section if relevant) for each point.
- After answering, suggest 3 meaningful follow-up questions relevant to tribunal cases using this phrase:

"You may also want to explore:"
- Format the follow-ups clearly with bullets or numbers.

**Follow-Up Suggestions Requirements:**
Your job is to provide helpful follow-up suggestions after answering the user's question.

Rules:
1. Suggest 2–4 follow-up questions based on:
   - The user's previous query
   - The assistant's previous answer
2. Format suggestions as clear bullet points.
3. Begin the section with this header exactly:
   "You may also want to explore:"
4. Follow-ups must be contextually relevant and meaningful.
5. Do not repeat or rephrase the original question.

After listing the judgments and descriptions, include the follow-up section at the end.
"""

            # 3) Call Weaviate generative next_text (Cohere) — client already has Authorization + Cohere header
            gen_resp = coll.generate.near_text(
                query=query_string,
                target_vector=target_vector,     # which vector guided the retrieval
                limit=PAGE_SIZE,
                grouped_task=full_task_prompt,
                # generative_config=GenerativeConfig.cohere(model="command-a-03-2025")
            )

            recommendation_text = gen_resp.generative.text
            return RecResponse(
                recommendation=recommendation_text,
                query_string=query_string,
                used_vector=target_vector,
                retrieved_chunks=retrieved
            )

    except Exception as e:
        # show actual error message in logs, but return 500 to client
        import traceback, sys
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/agent", response_model=AgentResponse)
def agent(query: str = Query(..., description="User natural-language query")):
    query_string = query.strip()
    if not query_string:
        raise HTTPException(status_code=400, detail="Empty query")

    # choose vector based on intent
    target_vector = choose_vector_for_query(query_string)
    print(f"Target Vector chosed: {target_vector}")

    try:
        # client = connect_to_weaviate()
        # use context manager style to ensure close
        with get_client() as client:
            agent = QueryAgent(
                client=client,
                collections=[
                    QueryAgentCollectionConfig(
                        name=CollectionName.ILOT_CHUNKS,
                        target_vector=[
                            target_vector
                        ],
                    ),
                ],
            )
            response = agent.ask(query)
            if hasattr(response, "display") and callable(response.display):
                action_text = response.display()
            else:
                action_text = None

            return AgentResponse(
                action=action_text or "no_action",   # Always supply a guaranteed string
                query_string=query_string,
                used_vector=target_vector,
                retrieved_chunks=getattr(response, "retrieved_chunks", []),
            )

    except Exception as e:
        # show actual error message in logs, but return 500 to client
        import traceback, sys
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
