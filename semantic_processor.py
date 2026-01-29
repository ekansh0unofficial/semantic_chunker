"""
Semantic Pipeline Processor Module
Orchestrates legal document processing using semantic chunking.
"""
import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict

from config_loader import load_classifier_config, load_processing_config
from legal_text_cleaner import clean_legal_text, LegalTextCleaner
from semantic_chunker import split_into_semantic_chunks, SemanticChunker
from legal_role_classifier_llm import assign_roles_llm, LegalRoleClassifier, ClassifierConfig

# Configure logger
logger = logging.getLogger(__name__)


@dataclass
class DocumentMetadata:
    """Structured document metadata."""
    doc_id: str
    version_id: str
    type: str
    jurisdiction: str
    date: str
    citation: str
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'DocumentMetadata':
        """Create from dictionary."""
        return cls(
            doc_id=data.get("id", ""),
            version_id=data.get("version_id", ""),
            type=data.get("type", ""),
            jurisdiction=data.get("jurisdiction", ""),
            date=data.get("date", ""),
            citation=data.get("citation", "")
        )
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class SemanticProcessingStats:
    """Statistics for semantic pipeline processing."""
    total_documents: int = 0
    successful_documents: int = 0
    failed_documents: int = 0
    total_chunks: int = 0
    avg_sentences_per_chunk: float = 0.0
    avg_similarity_per_chunk: float = 0.0
    total_time: float = 0.0
    avg_time_per_doc: float = 0.0
    failed_doc_ids: List[str] = None
    
    def __post_init__(self):
        if self.failed_doc_ids is None:
            self.failed_doc_ids = []
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


class SemanticDocumentProcessor:
    """Document processor using semantic chunking."""
    
    def __init__(
        self,
        use_caching: bool = True,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        similarity_threshold: float = 0.5,
        min_sentences_per_chunk: int = 2,
        max_sentences_per_chunk: int = 10
    ):
        """
        Initialize semantic document processor.
        
        Args:
            use_caching: Whether to cache instances
            model_name: Sentence transformer model name
            similarity_threshold: Similarity threshold for chunking
            min_sentences_per_chunk: Minimum sentences per chunk
            max_sentences_per_chunk: Maximum sentences per chunk
        """
        logger.info("Initializing SemanticDocumentProcessor")

        processing_cfg = load_processing_config()
        classifier_cfg = load_classifier_config()

        self.batch_size = processing_cfg["batch_size"]
        self.use_caching = use_caching
        
        # Semantic chunker parameters
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.min_sentences_per_chunk = min_sentences_per_chunk
        self.max_sentences_per_chunk = max_sentences_per_chunk

        if use_caching:
            self.cleaner = LegalTextCleaner()
            self.semantic_chunker = SemanticChunker(
                model_name=model_name,
                similarity_threshold=similarity_threshold,
                min_sentences_per_chunk=min_sentences_per_chunk,
                max_sentences_per_chunk=max_sentences_per_chunk
            )
            self.classifier = LegalRoleClassifier(classifier_cfg)

            logger.info(
                f"Pipeline using model={classifier_cfg.model}, "
                f"batch_size={classifier_cfg.batch_size}, "
                f"semantic_model={model_name}, "
                f"similarity_threshold={similarity_threshold}"
            )
        else:
            self.cleaner = None
            self.semantic_chunker = None
            self.classifier = None
    
    def process_document(self, doc: Dict) -> Optional[List[Dict]]:
        """
        Process a single legal document through the semantic pipeline.
        
        Args:
            doc: Document dictionary with 'id', 'text', and metadata fields
            
        Returns:
            List of processed chunks or None on failure
        """
        doc_id = doc.get("id", "unknown")
        logger.info(f"Processing document: {doc_id}")
        
        try:
            # Extract metadata
            metadata = DocumentMetadata.from_dict(doc)
            logger.debug(f"Extracted metadata for {doc_id}")
            
            # Step 1: Clean text
            logger.debug(f"Step 1/3: Cleaning text for {doc_id}")
            start_time = time.time()
            
            if self.use_caching and self.cleaner:
                cleaned = self.cleaner.clean(doc["text"])
            else:
                cleaned = clean_legal_text(doc["text"])
            
            clean_time = time.time() - start_time
            logger.debug(f"Cleaning completed in {clean_time:.2f}s")
            
            if not cleaned:
                logger.warning(f"Document {doc_id} resulted in empty text after cleaning")
                return None
            
            # Step 2: Semantic chunking
            logger.debug(f"Step 2/3: Creating semantic chunks for {doc_id}")
            start_time = time.time()
            
            if self.use_caching and self.semantic_chunker:
                chunks = self.semantic_chunker.split(cleaned)
            else:
                chunks = split_into_semantic_chunks(
                    cleaned,
                    model_name=self.model_name,
                    similarity_threshold=self.similarity_threshold,
                    min_sentences_per_chunk=self.min_sentences_per_chunk,
                    max_sentences_per_chunk=self.max_sentences_per_chunk
                )
            
            chunk_time = time.time() - start_time
            logger.debug(f"Chunking completed in {chunk_time:.2f}s - {len(chunks)} chunks")
            
            if not chunks:
                logger.warning(f"Document {doc_id} resulted in no chunks after semantic splitting")
                return None
            
            # Step 3: Role classification
            # Note: For semantic chunking, we classify entire chunks, not individual sentences
            logger.debug(f"Step 3/3: Classifying roles for {doc_id}")
            start_time = time.time()
            
            # Create pseudo-sentence objects for classifier
            chunk_texts = [{"text": chunk["text"]} for chunk in chunks]
            
            if self.use_caching and self.classifier:
                labeled = self.classifier.classify(chunk_texts)
            else:
                labeled = assign_roles_llm(chunk_texts, batch_size=self.batch_size)
            
            classify_time = time.time() - start_time
            logger.debug(f"Classification completed in {classify_time:.2f}s")
            
            # Step 4: Merge metadata with chunks
            logger.debug(f"Step 4/3: Merging metadata for {doc_id}")
            final_chunks = []
            metadata_dict = metadata.to_dict()
            
            for idx, (chunk, labeled_chunk) in enumerate(zip(chunks, labeled)):
                ordered_chunk = {
                    **metadata_dict,
                    "chunk_id": f"{doc_id}_{idx}",
                    "text": chunk["text"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "num_sentences": chunk["num_sentences"],
                    "avg_similarity": chunk["avg_similarity"],
                    "role": labeled_chunk["role"]
                }
                final_chunks.append(ordered_chunk)
            
            total_time = clean_time + chunk_time + classify_time
            logger.info(
                f"Document {doc_id} processed successfully: "
                f"{len(final_chunks)} chunks in {total_time:.2f}s"
            )
            
            return final_chunks
            
        except KeyError as e:
            logger.error(f"Missing required field in document {doc_id}: {e}")
            return None
        except Exception as e:
            logger.error(f"Error processing document {doc_id}: {e}", exc_info=True)
            return None
    
    def process_dataset(
        self,
        input_file: str,
        output_file: str,
        skip_errors: bool = True
    ) -> SemanticProcessingStats:
        """
        Process an entire dataset of legal documents using semantic chunking.
        
        Args:
            input_file: Path to input JSON file
            output_file: Path to output JSON file
            skip_errors: Whether to skip failed documents or raise error
            
        Returns:
            Processing statistics
        """
        logger.info(f"Starting semantic dataset processing: {input_file} -> {output_file}")
        
        stats = SemanticProcessingStats()
        start_time = time.time()
        
        try:
            # Load input documents
            logger.info(f"Loading documents from {input_file}")
            input_path = Path(input_file)
            
            if not input_path.exists():
                raise FileNotFoundError(f"Input file not found: {input_file}")
            
            with open(input_file, "r", encoding="utf-8") as f:
                docs = json.load(f)
            
            stats.total_documents = len(docs)
            logger.info(f"Loaded {stats.total_documents} documents")
            
            # Process each document
            all_chunks = []
            total_sentences = 0
            total_similarities = 0.0
            
            for i, doc in enumerate(docs, 1):
                doc_id = doc.get("id", f"unknown_{i}")
                logger.info(f"Processing document {i}/{stats.total_documents}: {doc_id}")
                
                chunks = self.process_document(doc)
                
                if chunks:
                    all_chunks.extend(chunks)
                    stats.successful_documents += 1
                    stats.total_chunks += len(chunks)
                    
                    # Collect stats
                    for chunk in chunks:
                        total_sentences += chunk.get("num_sentences", 0)
                        total_similarities += chunk.get("avg_similarity", 0.0)
                    
                    logger.info(f"Document {doc_id} added {len(chunks)} chunks")
                else:
                    stats.failed_documents += 1
                    stats.failed_doc_ids.append(doc_id)
                    logger.warning(f"Document {doc_id} produced no chunks")
                    
                    if not skip_errors:
                        raise ValueError(f"Failed to process document {doc_id}")
            
            # Calculate averages
            if stats.total_chunks > 0:
                stats.avg_sentences_per_chunk = total_sentences / stats.total_chunks
                stats.avg_similarity_per_chunk = total_similarities / stats.total_chunks
            
            # Save output
            logger.info(f"Saving {len(all_chunks)} chunks to {output_file}")
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(make_json_safe(all_chunks), f, indent=2)
            
            # Calculate statistics
            stats.total_time = time.time() - start_time
            if stats.successful_documents > 0:
                stats.avg_time_per_doc = stats.total_time / stats.successful_documents
            
            # Log summary
            logger.info("=" * 80)
            logger.info("SEMANTIC PROCESSING COMPLETE")
            logger.info("=" * 80)
            logger.info(f"Total documents: {stats.total_documents}")
            logger.info(f"Successful: {stats.successful_documents}")
            logger.info(f"Failed: {stats.failed_documents}")
            logger.info(f"Total chunks: {stats.total_chunks}")
            logger.info(f"Avg sentences per chunk: {stats.avg_sentences_per_chunk:.2f}")
            logger.info(f"Avg similarity per chunk: {stats.avg_similarity_per_chunk:.4f}")
            logger.info(f"Total time: {stats.total_time:.2f}s")
            logger.info(f"Avg time per doc: {stats.avg_time_per_doc:.2f}s")
            logger.info(f"Output saved to: {output_file}")
            
            if stats.failed_doc_ids:
                logger.warning(f"Failed document IDs: {', '.join(stats.failed_doc_ids)}")
            
            return stats
            
        except Exception as e:
            logger.error(f"Fatal error during semantic dataset processing: {e}", exc_info=True)
            raise

def make_json_safe(obj):
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
    elif hasattr(obj, "item"):   # numpy scalars
        return obj.item()
    else:
        return obj


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    log_format: Optional[str] = None
) -> None:
    """
    Configure logging for the pipeline.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional file path for logging
        log_format: Optional custom log format
    """
    if log_format is None:
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    handlers = [logging.StreamHandler()]
    
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=log_format,
        handlers=handlers
    )
    
    logger.info(f"Logging configured: level={level}, file={log_file}")


def process_dataset_semantic(
    input_file: str,
    output_file: str,
    batch_size: int = 3,
    similarity_threshold: float = 0.5,
    skip_errors: bool = True,
    log_level: str = "INFO",
    log_file: Optional[str] = None
) -> SemanticProcessingStats:
    """
    Convenience function to process a dataset with semantic chunking.
    
    Args:
        input_file: Path to input JSON file
        output_file: Path to output JSON file
        batch_size: Batch size for LLM classification
        similarity_threshold: Similarity threshold for semantic chunking
        skip_errors: Whether to skip failed documents
        log_level: Logging level
        log_file: Optional log file path
        
    Returns:
        Processing statistics
    """
    # Setup logging
    setup_logging(level=log_level, log_file=log_file)
    
    # Create processor and run
    processor = SemanticDocumentProcessor(
        similarity_threshold=similarity_threshold
    )
    return processor.process_dataset(input_file, output_file, skip_errors=skip_errors)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Process legal documents using semantic chunking"
    )
    parser.add_argument("input_file", help="Input JSON file path")
    parser.add_argument("output_file", help="Output JSON file path")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=3,
        help="Batch size for classification"
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.5,
        help="Similarity threshold for semantic chunking (0-1)"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    parser.add_argument("--log-file", help="Optional log file path")
    parser.add_argument(
        "--no-skip-errors",
        action="store_true",
        help="Raise error on document failure"
    )
    
    args = parser.parse_args()
    
    try:
        stats = process_dataset_semantic(
            input_file=args.input_file,
            output_file=args.output_file,
            batch_size=args.batch_size,
            similarity_threshold=args.similarity_threshold,
            skip_errors=not args.no_skip_errors,
            log_level=args.log_level,
            log_file=args.log_file
        )
        
        print("\n" + "=" * 80)
        print("SEMANTIC PROCESSING STATISTICS")
        print("=" * 80)
        print(json.dumps(stats.to_dict(), indent=2))
        
    except Exception as e:
        logger.error(f"Semantic pipeline failed: {e}")
        exit(1)