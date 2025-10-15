import requests
import json
from typing import List, Dict, Any
from langchain_core.documents import Document
from .config_layer import settings, ollama_client

class VerificationAgent:
    def __init__(self, base_url: str = ollama_client.base_url, model_name: str = settings.OLLAMA_MODEL):
        self.base_url = base_url
        self.model_name = model_name
        print(f"VerificationAgent initialized with Ollama model '{self.model_name}' at {self.base_url}")

    def _generate_prompt(self, answer: str, context: str) -> str:
        prompt = f"""
        You are an AI assistant designed to verify an answer against a given context.

        **Instructions:**
        - Evaluate the 'Answer' based *strictly* on the 'Context'.
        - Provide your assessment in the specified format below.
        - Be objective and factual in your assessment.

        **Verification Points:**
        1. **Supported:** Is the 'Answer' fully supported by the 'Context'? (YES/NO)
        2. **Unsupported Claims:** List any statements in the 'Answer' that are NOT found or supported by the 'Context'. If none, state "None".
        3. **Contradictions:** List any statements in the 'Answer' that directly contradict the 'Context'. If none, state "None".
        4. **Relevant:** Is the 'Answer' relevant to the implied question (which the answer is addressing)? (YES/NO)
        5. **Additional Details:** Provide a brief explanation or any other pertinent observations. If none, state "None".

        ---
        **Answer:** {answer}
        **Context:**
        {context}
        ---

        **Respond using the following EXACT format:**
        Supported: [YES/NO]
        Unsupported Claims: [claim1, claim2, ...] or None
        Contradictions: [contradiction1, contradiction2, ...] or None
        Relevant: [YES/NO]
        Additional Details: [explanation] or None
        """
        return prompt

    def _parse_verification_response(self, response_text: str) -> Dict[str, Any]:
        verification_report = {
            "Supported": "NO",
            "Unsupported Claims": [],
            "Contradictions": [],
            "Relevant": "NO",
            "Additional Details": "None"
        }

        lines = response_text.strip().split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            try:
                if line.lower().startswith("supported:"):
                    verification_report["Supported"] = line.split(':', 1)[1].strip().upper()
                elif line.lower().startswith("unsupported claims:"):
                    value = line.split(':', 1)[1].strip()
                    if value.lower() != "none":
                        try:
                            items = [item.strip().strip("'\"") for item in value.strip('[]').split(',') if item.strip()]
                            verification_report["Unsupported Claims"] = items
                        except (IndexError, ValueError):
                             verification_report["Unsupported Claims"] = [value]
                    else:
                        verification_report["Unsupported Claims"] = []
                elif line.lower().startswith("contradictions:"):
                    value = line.split(':', 1)[1].strip()
                    if value.lower() != "none":
                        try:
                            items = [item.strip().strip("'\"") for item in value.strip('[]').split(',') if item.strip()]
                            verification_report["Contradictions"] = items
                        except (IndexError, ValueError):
                            verification_report["Contradictions"] = [value]
                    else:
                        verification_report["Contradictions"] = []
                elif line.lower().startswith("relevant:"):
                    verification_report["Relevant"] = line.split(':', 1)[1].strip().upper()
                elif line.lower().startswith("additional details:"):
                    value = line.split(':', 1)[1].strip()
                    verification_report["Additional Details"] = value if value.lower() != "none" else "None"
            except ValueError:
                print(f"Warning: Could not parse line in verification response: '{line}'")
        
        return verification_report


    def _format_verification_report(self, verification: Dict) -> str:
        report = []
        report.append(f"**Supported:** {verification.get('Supported', 'N/A')}")
        report.append(f"**Unsupported Claims:** {', '.join(verification.get('Unsupported Claims', [])) if verification.get('Unsupported Claims') else 'None'}")
        report.append(f"**Contradictions:** {', '.join(verification.get('Contradictions', [])) if verification.get('Contradictions') else 'None'}")
        report.append(f"**Relevant:** {verification.get('Relevant', 'N/A')}")
        report.append(f"**Additional Details:** {verification.get('Additional Details', 'None')}")
        return "\n".join(report)

    def check_answer(self, answer: str, documents: List[Document]) -> Dict:
        print(f"VerificationAgent checking answer (len={len(answer)}) against {len(documents)} docs.")

        if not documents:
            print("No documents provided for verification. Cannot verify answer.")
            return {
                "verification_report": self._format_verification_report({
                    "Supported": "NO",
                    "Unsupported Claims": ["No context provided"],
                    "Contradictions": [],
                    "Relevant": "NO",
                    "Additional Details": "No documents available for verification."
                }),
                "context_used": ""
            }

        context = "\n\n".join([doc.page_content for doc in documents])
        print(f"Combined context length for verification: {len(context)} characters.")

        prompt = self._generate_prompt(answer, context)
        
        llm_response = "" # Inicializa a resposta do LLM
        try:
            print(f"Sending verification prompt to Ollama model '{self.model_name}'...")
            # Usar stream=True para ler a resposta em chunks
            response = requests.post(
                f"{self.base_url}/chat",
                json={
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "options": {"temperature": 0.0, "num_predict": 200},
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
            print("LLM verification response received.")

        except requests.exceptions.RequestException as e:
            print(f"Error during Ollama model inference for VerificationAgent: {e}")
            raise RuntimeError("Failed to verify answer due to a model error.") from e
        except Exception as e:
            print(f"Unexpected error in VerificationAgent: {e}")
            raise RuntimeError("An unexpected error occurred during answer verification.") from e

        if not llm_response:
            print("LLM returned an empty response for verification. Using default report.")
            verification_data = {
                "Supported": "NO",
                "Unsupported Claims": ["Empty response from model"],
                "Contradictions": [],
                "Relevant": "NO",
                "Additional Details": "Model did not provide a response."
            }
        else:
            verification_data = self._parse_verification_response(llm_response)
            if not verification_data:
                print("Failed to parse LLM's verification response. Using default report.")
                verification_data = {
                    "Supported": "NO",
                    "Unsupported Claims": ["Failed to parse model response"],
                    "Contradictions": [],
                    "Relevant": "NO",
                    "Additional Details": "Verification response could not be parsed."
                }
        
        formatted_report = self._format_verification_report(verification_data)
        print(f"Verification Report:\n{formatted_report}")

        return {
            "verification_report": formatted_report,
            "context_used": context
        }