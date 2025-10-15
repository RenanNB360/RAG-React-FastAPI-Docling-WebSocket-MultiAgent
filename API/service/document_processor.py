import os
import pickle
import hashlib
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import List
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.settings import settings as docling_settings

from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_core.documents import Document
from .config_layer import settings, MAX_TOTAL_SIZE, ALLOWED_TYPES

logger = logging.getLogger(__name__)

class DocumentProcessor:
    def __init__(self):
        self.markdown_headers = [("#", "Header 1"), ("##", "Header 2")]
        self.cache_dir = Path(settings.CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"DocumentProcessor initialized with cache directory: {self.cache_dir}")

        self.accelerator_options = AcceleratorOptions(
            num_threads=os.cpu_count() or 4,
            device=AcceleratorDevice.CPU
        )

        self.pdf_pipeline_options = PdfPipelineOptions()
        self.pdf_pipeline_options.accelerator_options = self.accelerator_options
        self.pdf_pipeline_options.do_ocr = True
        self.pdf_pipeline_options.do_table_structure = True
        self.pdf_pipeline_options.table_structure_options.do_cell_matching = True
        
        docling_settings.debug.profile_pipeline_timings = True 

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption( 
                    pipeline_options=self.pdf_pipeline_options,
                )
            }
        )
        
    def _validate_file_list_size(self, files: List[os.PathLike]) -> None:
        total_size = sum(Path(f.name).stat().st_size for f in files)
        if total_size > MAX_TOTAL_SIZE:
            raise ValueError(f"Total file size ({total_size / (1024*1024):.2f}MB) exceeds "
                             f"{MAX_TOTAL_SIZE // (1024*1024)}MB limit.")
        logger.debug(f"Total size of files is {total_size / (1024*1024):.2f}MB, within limits.")

    def process_files(self, files: List[os.PathLike]) -> List[Document]:
        self._validate_file_list_size(files)
        all_unique_chunks = []
        seen_hashes = set()
        
        for file in files:
            file_path = Path(file.name)
            try:
                file_content = file.read_bytes() 
                file_hash = self._generate_hash(file_content)
                cache_path = self.cache_dir / f"{file_hash}.pkl"
                
                chunks = []
                if self._is_cache_valid(cache_path, file_hash):
                    logger.info(f"Loading from cache: {file_path.name}")
                    chunks = self._load_from_cache(cache_path)
                else:
                    logger.info(f"Processing and caching: {file_path.name}")
                    chunks = self._process_single_file(file_path)
                    self._save_to_cache(chunks, cache_path, file_hash)
                
                for chunk in chunks:
                    chunk_hash = self._generate_hash(chunk.page_content.encode('utf-8'))
                    if chunk_hash not in seen_hashes:
                        all_unique_chunks.append(chunk)
                        seen_hashes.add(chunk_hash)
                        
            except Exception as e:
                logger.error(f"Failed to process {file_path.name}: {e}", exc_info=True)
                continue
                
        logger.info(f"Total unique chunks processed: {len(all_unique_chunks)}")
        return all_unique_chunks

    def _process_single_file(self, file_path: Path) -> List[Document]:
        if file_path.suffix.lower() not in ALLOWED_TYPES:
            logger.warning(f"Skipping unsupported file type: {file_path.name}")
            return []

        logger.debug(f"Converting {file_path.name} to Markdown using CPU-configured Docling...")
        
        conversion_result = self.converter.convert(str(file_path))
        markdown_content = conversion_result.document.export_to_markdown()

        if "pipeline_total" in conversion_result.timings and conversion_result.timings["pipeline_total"].times:
            doc_conversion_secs = conversion_result.timings["pipeline_total"].times[0] 
            logger.info(f"Docling conversion time for {file_path.name}: {doc_conversion_secs:.2f} seconds.")
        else:
            logger.warning(f"Docling conversion timings not available for {file_path.name}.")
        
        logger.debug(f"Splitting Markdown content from {file_path.name}...")
        splitter = MarkdownHeaderTextSplitter(headers_to_split_on=self.markdown_headers)
        chunks = splitter.split_text(markdown_content)
        
        for chunk in chunks:
            if not chunk.metadata:
                chunk.metadata = {}
            chunk.metadata["source"] = file_path.name
            chunk.metadata["last_modified"] = datetime.now().isoformat()

        logger.debug(f"Split {file_path.name} into {len(chunks)} chunks.")
        return chunks

    def _generate_hash(self, content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    def _save_to_cache(self, chunks: List[Document], cache_path: Path, file_hash: str):
        try:
            with open(cache_path, "wb") as f:
                pickle.dump({
                    "timestamp": datetime.now().timestamp(),
                    "file_hash": file_hash,
                    "chunks": chunks
                }, f)
            logger.debug(f"Saved {len(chunks)} chunks to cache: {cache_path}")
        except Exception as e:
            logger.error(f"Error saving to cache {cache_path}: {e}")

    def _load_from_cache(self, cache_path: Path) -> List[Document]:
        try:
            with open(cache_path, "rb") as f:
                data = pickle.load(f)
            logger.debug(f"Loaded {len(data.get('chunks', []))} chunks from cache: {cache_path}")
            return data["chunks"]
        except Exception as e:
            logger.error(f"Error loading from cache {cache_path}: {e}")
            return []

    def _is_cache_valid(self, cache_path: Path, current_file_hash: str) -> bool:
        if not cache_path.exists():
            return False

        try:
            cache_mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
            cache_age = datetime.now() - cache_mtime
            if cache_age > timedelta(days=settings.CACHE_EXPIRE_DAYS):
                logger.debug(f"Cache {cache_path.name} is too old ({cache_age.days} days).")
                return False

            with open(cache_path, "rb") as f:
                data = pickle.load(f)
            
            if data.get("file_hash") != current_file_hash:
                logger.debug(f"Cache {cache_path.name} hash mismatch.")
                return False

            logger.debug(f"Cache {cache_path.name} is valid.")
            return True

        except (pickle.UnpicklingError, EOFError, FileNotFoundError, AttributeError) as e:
            logger.warning(f"Problem with cache file {cache_path}: {e}. Invalidating cache.")
            return False