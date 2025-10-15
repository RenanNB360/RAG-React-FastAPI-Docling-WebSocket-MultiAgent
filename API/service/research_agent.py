import requests
import json
from typing import List, Dict
from langchain_core.documents import Document
from .config_layer import settings, ollama_client

class ResearchAgent:
    def __init__(self, base_url: str = ollama_client.base_url, model_name: str = settings.OLLAMA_MODEL):
        self.base_url = base_url
        self.model_name = model_name
        print(f"ResearchAgent initialized with Ollama model '{self.model_name}' at {self.base_url}")

    def _generate_prompt(self, question: str, context: str) -> str:
        prompt = f"""
        You are an AI assistant tasked with answering questions using ONLY the provided context.

        **Instructions:**
        - Answer the user's question factually and concisely.
        - Extract as much relevant information as possible from the context.
        - If the context does not contain enough information to answer, state that.
        - Do not invent information or use external knowledge.

        ---
        **Question:** {question}
        **Context:**
        {context}
        ---

        **Your Answer:**
        """
        return prompt

    def generate_answer(self, question: str, documents: List[Document]) -> Dict:
        print(f"ResearchAgent generating answer for question='{question}' with {len(documents)} docs.")

        if not documents:
            print("No documents provided to ResearchAgent. Cannot generate an answer.")
            return {
                "draft_answer": "I cannot answer this question as no relevant documents were provided.",
                "context_used": ""
            }

        context = "\n\n".join([doc.page_content for doc in documents])
        print(f"Combined context length: {len(context)} characters.")

        prompt = self._generate_prompt(question, context)
        
        llm_response = ""
        try:
            print(f"Sending prompt to Ollama model '{self.model_name}'...")
            response = requests.post(
                f"{self.base_url}/chat",
                json={
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "options": {"temperature": 0.3, "num_predict": 500},
                    "stream": True
                },
                timeout=120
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
            
            llm_response = "".join(full_response_content).strip()
            print("LLM response received from ResearchAgent.")

        except requests.exceptions.RequestException as e:
            print(f"Error during Ollama model inference for ResearchAgent: {e}")
            raise RuntimeError("Failed to generate answer due to a model error.") from e
        except Exception as e:
            print(f"Unexpected error in ResearchAgent: {e}")
            raise RuntimeError("An unexpected error occurred during answer generation.") from e

        if not llm_response:
            print("No valid content received from Ollama for research agent. Returning default message.")
            llm_response = "I cannot answer this question based on the provided documents."

        return {
            "draft_answer": llm_response,
            "context_used": context
        }