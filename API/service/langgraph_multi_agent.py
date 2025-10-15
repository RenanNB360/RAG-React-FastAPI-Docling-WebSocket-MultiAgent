import logging
import requests
import json
from typing import List
from langchain_core.documents import Document
from .config_layer import settings, ollama_client

logger = logging.getLogger(__name__)

class RelevanceChecker:
    def __init__(self, base_url: str = ollama_client.base_url, model_name: str = settings.OLLAMA_MODEL):
        self.base_url = base_url
        self.model_name = model_name
        logger.info(f"RelevanceChecker initialized with Ollama model '{self.model_name}' at {self.base_url}")

    def check(self, question: str, retriever, k: int = settings.VECTOR_SEARCH_K) -> str:
        logger.debug(f"RelevanceChecker checking question='{question}' with k={k}")

        top_docs: List[Document] = retriever.invoke(question)
        if not top_docs:
            logger.info("No documents returned from retriever. Classifying as NO_MATCH.")
            return "NO_MATCH"

        document_content = "\n\n".join(doc.page_content for doc in top_docs[:k])

        prompt = f"""
        You are an AI relevance checker. Classify how well the provided document content
        addresses the user's question.

        **Instructions:**
        - Respond with only one of the following labels: CAN_ANSWER, PARTIAL, NO_MATCH.
        - Do not include any additional text or explanation.

        **Labels:**
        1) "CAN_ANSWER": The passages contain enough explicit information to fully answer.
        2) "PARTIAL": The passages mention the topic but lack full details for a complete answer.
        3) "NO_MATCH": The passages do not discuss the question's topic at all.

        **Important:** If the passages mention the topic in any way, even if incomplete,
        respond with "PARTIAL" instead of "NO_MATCH".

        ---
        **Question:** {question}
        **Passages:** {document_content}
        ---

        **Respond ONLY with one of the following labels: CAN_ANSWER, PARTIAL, NO_MATCH**
        """

        llm_response = ""
        try:
            response = requests.post(
                f"{self.base_url}/chat",
                json={
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "options": {"temperature": 0.0, "num_predict": 10},
                    "stream": True
                },
                timeout=60
            )
            response.raise_for_status()

            full_response_content = []
            for line in response.iter_lines():
                if line:
                    try:
                        json_data = json.loads(line.decode('utf-8'))
                        if "message" in json_data and "content" in json_data["message"]:
                            full_response_content.append(json_data["message"]["content"])
                    except json.JSONDecodeError:
                        pass
            
            llm_response = "".join(full_response_content).strip().upper()

            logger.debug(f"Ollama LLM raw response: '{llm_response}'")

        except requests.exceptions.RequestException as e:
            logger.error(f"Error communicating with Ollama model: {e}", exc_info=True)
            return "NO_MATCH"
        except Exception as e:
            logger.error(f"Unexpected error during LLM inference: {e}", exc_info=True)
            return "NO_MATCH"

        valid_labels = {"CAN_ANSWER", "PARTIAL", "NO_MATCH"}
        classification = llm_response if llm_response in valid_labels else "NO_MATCH"
        
        if classification != llm_response:
            logger.warning(f"Ollama did not respond with a valid label ('{llm_response}'). Forcing '{classification}'.")
        else:
            logger.info(f"Question relevance classified as: '{classification}'")

        return classification