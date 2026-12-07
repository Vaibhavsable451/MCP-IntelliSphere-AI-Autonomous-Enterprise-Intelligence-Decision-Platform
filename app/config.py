import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


def _env(k: str, d: str = "") -> str:
    return os.getenv(k, d).strip()


@dataclass(frozen=True)
class Settings:
    groq_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_model: str = field(default_factory=lambda: _env("GROQ_MODEL", "openai/gpt-oss-120b"))
    google_key: str = field(default_factory=lambda: _env("GOOGLE_API_KEY"))
    google_model: str = field(default_factory=lambda: _env("GOOGLE_MODEL", "gemini-2.5-flash"))
    google_embed_model: str = field(default_factory=lambda: _env("GOOGLE_EMBED_MODEL", "gemini-embedding-001"))
    openai_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-4o-mini"))
    pinecone_key: str = field(default_factory=lambda: _env("PINECONE_API_KEY"))
    pinecone_index: str = field(default_factory=lambda: _env("PINECONE_INDEX", "intellisphere"))
    pinecone_cloud: str = field(default_factory=lambda: _env("PINECONE_CLOUD", "aws"))
    pinecone_region: str = field(default_factory=lambda: _env("PINECONE_REGION", "us-east-1"))
    llm_priority: str = field(default_factory=lambda: _env("LLM_PRIORITY", "groq,google,openai"))
    embed_dim: int = 768


def get_settings() -> Settings:
    return Settings()
