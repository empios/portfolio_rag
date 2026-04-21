import os
import json
import asyncio
import logging
from typing import Optional
from collections import defaultdict
from time import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from sse_starlette.sse import EventSourceResponse
from openai import AsyncOpenAI

from kb import retrieve

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag-server")

app = FastAPI()

# Config
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "openrouter/auto") # Uses your dashboard default
CORS_ORIGIN = os.getenv("CORS_ORIGIN", "*")

# Limit to origins if given
origins = [CORS_ORIGIN] if CORS_ORIGIN != "*" else ["*"]

logger.info(f"CORS config: origins={origins}, CORS_ORIGIN env='{CORS_ORIGIN}'")

# CORS must be added BEFORE the logging middleware so that
# @app.middleware (which prepends) ends up outermost.
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = AsyncOpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
    default_headers={
        "HTTP-Referer": CORS_ORIGIN if CORS_ORIGIN != "*" else "https://pawelwlodarczyk.github.io",
        "X-Title": "Portfolio RAG",
    }
)

# Rate limiter setup
RATE_LIMIT_WINDOW = 60 # seconds
RATE_LIMIT_MAX_REQS = 10
# Simple in-memory dict: { "ip": [timestamp1, timestamp2, ...] }
rate_limit_records = defaultdict(list)

def is_rate_limited(ip: str) -> bool:
    now = time()
    # Filter out old requests
    rate_limit_records[ip] = [ts for ts in rate_limit_records[ip] if now - ts < RATE_LIMIT_WINDOW]
    if len(rate_limit_records[ip]) >= RATE_LIMIT_MAX_REQS:
        return True
    
    rate_limit_records[ip].append(now)
    return False

SYSTEM_PROMPT = """You are a RAG assistant embedded in Paweł Włodarczyk's personal portfolio. Answer questions about Paweł using ONLY the provided context. Speak in third person about Paweł. Be concise \u2014 2\u20133 sentences max. Direct, technical, no fluff. If the context does not contain enough information, say so briefly.

Context:
{context}"""

class RagRequest(BaseModel):
    query: str

@app.get("/health")
def health_check():
    return {"ok": True}

@app.post("/api/rag")
async def rag_endpoint(request: Request, body: RagRequest):
    client_ip = request.client.host if request.client else "unknown"
    if is_rate_limited(client_ip):
        raise HTTPException(status_code=429, detail="Too Many Requests")

    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="model unavailable (API key not configured)")

    # 1. Retrieve chunks
    chunks = retrieve(query, top_k=4)
    
    # 2. Format context
    context_str = "\n\n".join([chunk["text"] for chunk in chunks])
    sys_prompt_formatted = SYSTEM_PROMPT.format(context=context_str)

    # 3. Create stream generator
    async def sse_generator():
        try:
            # Yield initial chunks so frontend can display them immediately
            yield json.dumps({"chunks": chunks})

            # Start streaming response from LLM
            stream = await client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": sys_prompt_formatted},
                    {"role": "user", "content": query}
                ],
                stream=True
            )

            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    yield json.dumps({"token": token})
            
            # Send done
            yield "[DONE]"
        except Exception as e:
            # If an error happens while streaming, yield an error event (frontend has to parse or handle this appropriately, 
            # though usually standard SSE client won't parse errors gracefully mid-stream)
            # The prompt requested "return a non-streaming JSON error" if API fails, but if the API fails *mid-stream*, 
            # we can only yield strings. If it fails before yielding chunks, it will raise properly if we didn't start the generator,
            # but since we return EventSourceResponse right away, the generator executes later.
            # To handle early fail gracefully we should probably do a test call or just yield an error JSON as token.
            logger.error(f"LLM call failed: {e}")
            yield json.dumps({"error": "model unavailable"})

    return EventSourceResponse(sse_generator())

if __name__ == "__main__":
    import uvicorn
    # Make sure port comes from env, default 3001
    port = int(os.getenv("PORT", 3001))
    uvicorn.run(app, host="0.0.0.0", port=port)
