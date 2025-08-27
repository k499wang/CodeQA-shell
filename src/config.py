import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Settings:
    openai_api_key: str
    pinecone_api_key: str
    pinecone_index: str
    pinecone_cloud: str = "aws"          # serverless default
    pinecone_region: str = "us-east-1"   # serverless default
    embed_model: str = "text-embedding-3-large"  # 3072 dims
    chat_model: str = "gpt-4o-mini"      # fast, good enough
    max_chunk_chars: int = 15000         # safety clamp
    max_file_bytes: int = 600_000        # skip huge files
    neighbor_window: int = 1             # enrich with +/- 1 symbol
    top_k: int = 8
    hyde: bool = True
    rerank: bool = True

def load_settings() -> Settings:
    missing = [k for k in ("OPENAI_API_KEY","PINECONE_API_KEY","PINECONE_INDEX")
               if not os.getenv(k)]
    if missing:
        raise SystemExit(f"Missing env vars: {', '.join(missing)}")

    return Settings(
        openai_api_key=os.environ["OPENAI_API_KEY"],
        pinecone_api_key=os.environ["PINECONE_API_KEY"],
        pinecone_index=os.environ["PINECONE_INDEX"],
        pinecone_cloud=os.getenv("PINECONE_CLOUD","aws"),
        pinecone_region=os.getenv("PINECONE_REGION","us-east-1"),
    )
