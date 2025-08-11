# config/settings.py
import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    # Hugging Face Configuration
    HF_TOKEN = os.getenv("HF_TOKEN")

    # Vector Store Configuration
    CHROMA_PERSIST_DIRECTORY = "./chroma_db"

    # Document Processing Configuration
    MAX_CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200

    # Web Search Configuration
    MAX_SEARCH_RESULTS = 5

    # API Configuration
    API_HOST = "0.0.0.0"
    API_PORT = 8000

settings = Settings()
