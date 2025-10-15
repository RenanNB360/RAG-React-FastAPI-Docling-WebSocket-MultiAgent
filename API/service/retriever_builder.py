import logging
import time
from typing import List
from langchain_community.vectorstores import Chroma
from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from .config_layer import settings

logger = logging.getLogger(__name__)

class RetrieverBuilder:
    def __init__(self):
        try:
            self.embeddings = OllamaEmbeddings(model=settings.OLLAMA_EMBEDDING_MODEL)
            logger.info(f"Ollama embeddings initialized with model: '{settings.OLLAMA_EMBEDDING_MODEL}'.")
        except Exception as e:
            logger.error(f"Failed to initialize Ollama embeddings: {e}", exc_info=True)
            raise RuntimeError("Could not initialize Ollama embeddings. Is Ollama server running?") from e

    def build_hybrid_retriever(self, docs: List[Document]) -> EnsembleRetriever:
        if not docs:
            logger.warning("No documents provided to build the retriever. Returning an empty retriever.")
            return EnsembleRetriever(retrievers=[], weights=[]) 

        try:
            bm25_retriever = BM25Retriever.from_documents(docs)
            logger.info("BM25 retriever created successfully.")
            
            collection_name = f"rag_collection_{int(time.time())}" 
            vector_store = Chroma.from_documents(
                documents=docs,
                embedding=self.embeddings,
                collection_name=collection_name,
                persist_directory=settings.CHROMA_DB_PATH
            )
            logger.info(f"Chroma vector store created with collection '{collection_name}'.")
            
            vector_retriever = vector_store.as_retriever(search_kwargs={"k": settings.VECTOR_SEARCH_K})
            logger.info(f"Vector retriever created (k={settings.VECTOR_SEARCH_K}).")
            
            hybrid_retriever = EnsembleRetriever(
                retrievers=[bm25_retriever, vector_retriever],
                weights=settings.HYBRID_RETRIEVER_WEIGHTS
            )
            logger.info(f"Hybrid retriever created with weights: {settings.HYBRID_RETRIEVER_WEIGHTS}.")
            return hybrid_retriever
        except Exception as e:
            logger.error(f"Failed to build hybrid retriever: {e}", exc_info=True)
            raise RuntimeError("Error building the hybrid retriever.") from e