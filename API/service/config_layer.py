import logging
#import hashlib
#from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Settings:
    CACHE_DIR = './cache'
    CACHE_EXPIRE_DAYS = 7
    CHROMA_DB_PATH = './chroma_db'
    VECTOR_SEARCH_K = 5
    HYBRID_RETRIEVER_WEIGHTS = [0.5, 0.5]
    OLLAMA_BASE_URL = 'http://localhost:11434/api'
    OLLAMA_MODEL = 'llama3.1:8b'
    OLLAMA_EMBEDDING_MODEL = 'nomic-embed-text'
    MAX_TOTAL_FILE_SIZE_MB = 100
    ALLOWED_FILE_TYPES = ['.pdf', '.docx', '.txt', '.md']

settings = Settings()

class OllamaClient:
    def __init__(self, base_url: str = settings.OLLAMA_BASE_URL):
        self.base_url = base_url

ollama_client = OllamaClient()

MAX_TOTAL_SIZE = settings.MAX_TOTAL_FILE_SIZE_MB * 1024 * 1024
ALLOWED_TYPES = settings.ALLOWED_FILE_TYPES