import os;
from dotenv import load_dotenv;

load_dotenv(override=True);

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
);

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen3:4b"
)

CROSS_ENCODER_MODEL = os.getenv(
    "CROSS_ENCODER",
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

ABSTENTION_MESSAGE = (
    "I couldn't find sufficient information in the available documents."
)

HR_API_KEY = os.getenv("HR_API_KEY")
FINANCE_API_KEY = os.getenv("FINANCE_API_KEY")
ENGINEERING_API_KEY = os.getenv("ENGINEERING_API_KEY")