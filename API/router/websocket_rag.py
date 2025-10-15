import os
from pathlib import Path
from typing import List
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from langchain_core.documents import Document
from service.config_layer import logger
from service.document_processor import DocumentProcessor
from service.retriever_builder import RetrieverBuilder
from service.agent_workflow import AgentWorkflow

os.environ["DOCLING_ACCELERATOR"] = "cpu"

router = APIRouter()

_retriever = None
_agent_workflow = None

def _initialize_rag_components():
    global _retriever, _agent_workflow

    logger.info("Starting multi-agent RAG system initialization...")

    doc_folder = Path("./service/documents")
    if not doc_folder.exists():
        doc_folder.mkdir()
        logger.warning(f"Directory '{doc_folder}' created. Please add your documents (pdf, docx, txt, md) here.")

    logger.info(f"Loading documents from directory: {doc_folder}")
    raw_files_to_process = []
    if doc_folder.exists():
        for f_path in doc_folder.iterdir():
            if f_path.is_file():
                class MockFile:
                    def __init__(self, path_obj: Path):
                        self.name = str(path_obj)
                        self.stat = path_obj.stat 
                    def read_bytes(self):
                        return Path(self.name).read_bytes()
                raw_files_to_process.append(MockFile(f_path))
                logger.info(f"Found document to process: {f_path.name}")
    else:
        logger.error(f"Documents directory '{doc_folder}' does not exist, cannot load files.")


    if not raw_files_to_process:
        logger.warning("No documents found to process. Please add files to the 'documents/' folder.")
        _retriever = None
        _agent_workflow = None
        return

    doc_processor = DocumentProcessor() 
    processed_documents: List[Document] = doc_processor.process_files(raw_files_to_process)

    if not processed_documents:
        logger.error("No documents were processed successfully. Check if the files are valid and if 'docling' is configured.")
        _retriever = None
        _agent_workflow = None
        return

    logger.info(f"Documents processed. Total unique chunks: {len(processed_documents)}")

    retriever_builder = RetrieverBuilder()
    try:
        _retriever = retriever_builder.build_hybrid_retriever(processed_documents)
        logger.info("Hybrid retriever built successfully.")
    except Exception as e:
        logger.error(f"Error building the retriever: {e}. Ensure that Ollama is running and models 'llama3' and 'nomic-embed-text' are downloaded.")
        _retriever = None
        _agent_workflow = None
        return

    _agent_workflow = AgentWorkflow()
    logger.info("Agent workflow initialized.")
    logger.info("Multi-agent RAG system ready!")

_initialize_rag_components()


@router.websocket("/chat")
async def websocket_endpoint(websocket: WebSocket):
    if _retriever is None or _agent_workflow is None:
        logger.error("RAG system failed to initialize. Cannot accept WebSocket connection.")
        await websocket.accept()
        await websocket.send_text("Error: RAG system failed to initialize on the server. Please check server logs.")
        await websocket.close()
        return

    await websocket.accept()
    logger.info("WebSocket connection established.")
    await websocket.send_text("Welcome to the Multi-Agent RAG system! Ask your question.")

    try:
        while True:
            question = await websocket.receive_text()
            if question.lower() == 'exit':
                await websocket.send_text("Goodbye!")
                break
            
            if not question.strip():
                await websocket.send_text("Please enter a valid question.")
                continue

            logger.info(f"Received question: {question}")
            await websocket.send_text("Processing your question...")

            try:
                result = _agent_workflow.full_pipeline(question, _retriever)
                
                final_response = (
                    f"{result.get('answer', 'No answer provided.')}\n"
                )
                await websocket.send_text(final_response)
                logger.info("Response sent to client.")

            except RuntimeError as e:
                error_msg = f"Error during workflow execution: {e}"
                logger.error(error_msg)
                await websocket.send_text(f"Error: {error_msg}")
            except Exception as e:
                error_msg = f"An unexpected error occurred: {e}"
                logger.exception("Unexpected error in WebSocket loop.")
                await websocket.send_text(f"An unexpected error occurred: {error_msg}")

    except WebSocketDisconnect:
        logger.info("WebSocket connection disconnected.")
    except Exception as e:
        logger.exception(f"An unexpected error occurred in WebSocket: {e}")
        await websocket.send_text(f"An unexpected server error occurred: {e}")