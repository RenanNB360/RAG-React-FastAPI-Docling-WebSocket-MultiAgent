from typing import List, Dict, TypedDict
from langchain_core.documents import Document
from langchain.retrievers import EnsembleRetriever
from langgraph.graph import StateGraph, END
#from langgraph.graph.message import add_messages
from .research_agent import ResearchAgent
from .varification_agent import VerificationAgent
from .langgraph_multi_agent import RelevanceChecker
from .config_layer import logger


class AgentState(TypedDict):
    question: str
    documents: List[Document]
    draft_answer: str
    verification_report: str
    is_relevant: bool
    retriever: EnsembleRetriever
    retry_count: int

class AgentWorkflow:
    def __init__(self):
        self.researcher = ResearchAgent()
        self.verifier = VerificationAgent()
        self.relevance_checker = RelevanceChecker()
        self.compiled_workflow = self._build_workflow()
        logger.info("AgentWorkflow initialized and compiled.")
        
    def _build_workflow(self):
        workflow = StateGraph(AgentState)
        
        workflow.add_node("check_relevance", self._check_relevance_step)
        workflow.add_node("research", self._research_step)
        workflow.add_node("verify", self._verification_step)

        workflow.set_entry_point("check_relevance")
        
        workflow.add_conditional_edges(
            "check_relevance",
            self._decide_after_relevance_check,
            {
                "relevant": "research",
                "irrelevant": END
            }
        )
        
        workflow.add_edge("research", "verify")
        
        workflow.add_conditional_edges(
            "verify",
            self._decide_next_step_after_verification,
            {
                "re_research": "research",
                "final_answer": END
            }
        )
        
        return workflow.compile()

    def _check_relevance_step(self, state: AgentState) -> Dict:
        logger.info(f"Node: check_relevance for question: '{state['question']}'")
        retriever = state["retriever"]
        
        classification = self.relevance_checker.check(
            question=state["question"], 
            retriever=retriever, 
            k=20
        )

        if classification in {"CAN_ANSWER", "PARTIAL"}:
            logger.info(f"Relevance check: '{classification}'. Documents considered relevant.")
            return {"is_relevant": True}
        else:
            logger.info(f"Relevance check: '{classification}'. Documents considered irrelevant or insufficient.")
            return {
                "is_relevant": False,
                "draft_answer": "This question isn't related (or there's no data) for your query. Please ask another question relevant to the uploaded document(s)."
            }

    def _decide_after_relevance_check(self, state: AgentState) -> str:
        decision = "relevant" if state["is_relevant"] else "irrelevant"
        logger.debug(f"Decision after relevance check: {decision}")
        return decision
    
    def _research_step(self, state: AgentState) -> Dict:
        logger.info(f"Node: research for question: '{state['question']}'")
        
        current_retry_count = state.get("retry_count", 0) + 1
        MAX_RESEARCH_RETRIES = 2

        if current_retry_count > MAX_RESEARCH_RETRIES:
            logger.warning(f"Exceeded max research retries ({MAX_RESEARCH_RETRIES}). Skipping further research.")
            return {
                "draft_answer": "I have attempted to research this multiple times but could not produce a satisfactory answer.",
                "verification_report": "Research attempts exhausted.",
                "retry_count": current_retry_count
            }

        result = self.researcher.generate_answer(state["question"], state["documents"])
        logger.info(f"Research agent produced a draft answer (len={len(result['draft_answer'])}).")
        return {"draft_answer": result["draft_answer"], "retry_count": current_retry_count}
    
    def _verification_step(self, state: AgentState) -> Dict:
        logger.info(f"Node: verify. Verifying draft answer (len={len(state['draft_answer'])})...")
        
        if not state["draft_answer"] or "satisfactory answer" in state["draft_answer"]:
            logger.warning("No valid draft answer to verify. Skipping verification.")
            return {
                "verification_report": "Verification skipped: No draft answer or research exhausted."
            }

        result = self.verifier.check_answer(state["draft_answer"], state["documents"])
        logger.info("VerificationAgent returned a verification report.")
        return {"verification_report": result["verification_report"]}
        
    def _decide_next_step_after_verification(self, state: AgentState) -> str:
        verification_report = state["verification_report"]
        logger.debug(f"Decision after verification with report: '{verification_report}'")

        if "Supported: NO" in verification_report or \
           "Relevant: NO" in verification_report or \
           "Unsupported Claims: None" not in verification_report or \
           "Contradictions: None" not in verification_report:
            
            if state.get("retry_count", 0) < 2:
                logger.info("Verification indicates re-research needed. Retrying research step.")
                return "re_research"
            else:
                logger.warning("Verification indicates re-research needed, but max retries reached. Concluding.")
                return "final_answer"
        else:
            logger.info("Verification successful. Concluding workflow.")
            return "final_answer"
    
    def full_pipeline(self, question: str, retriever: EnsembleRetriever) -> Dict:
        try:
            logger.info(f"Starting full_pipeline with question='{question}'")
            
            documents = retriever.invoke(question)
            logger.info(f"Retrieved {len(documents)} relevant documents for initial state.")

            initial_state = AgentState(
                question=question,
                documents=documents,
                draft_answer="",
                verification_report="",
                is_relevant=False,
                retriever=retriever,
                retry_count=0
            )

            final_state = self.compiled_workflow.invoke(initial_state)
            
            return {
                "answer": final_state["draft_answer"],
                "verification_report": final_state["verification_report"]
            }
        except Exception as e:
            logger.error(f"Workflow execution failed for question '{question}': {e}", exc_info=True)
            return {
                "answer": f"An error occurred during processing: {e}",
                "verification_report": "Error during workflow execution."
            }