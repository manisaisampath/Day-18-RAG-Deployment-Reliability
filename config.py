
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

HR_POLICY_DIR = BASE_DIR / "data" / "hr_policies"
IT_POLICY_DIR = BASE_DIR / "data" / "it_policies"


CHROMA_DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "hr_it_policy_collection"


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


TOP_K = 4

MAX_COSINE_DISTANCE = 0.65


CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
