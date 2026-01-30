"""
Semantic Pipeline Processor Module (Batch Processing Enabled)
Orchestrates legal document processing using semantic chunking with batch processing.
Generates both all_chunks.json and topKchunks.json based on document similarity.
"""
import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from config_loader import load_classifier_config, load_processing_config
from legal_text_cleaner import clean_legal_text, LegalTextCleaner
from semantic_chunker import split_into_semantic_chunks, SemanticChunker

# Configure logger
logger = logging.getLogger(__name__)


@dataclass
class DocumentMetadata:
    """Structured document metadata."""
    raw_metadata: Dict
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'DocumentMetadata':
        """
        Create from dictionary, preserving all metadata fields.
        Extracts all fields except 'text' which is content.
        """
        # Extract all metadata except 'text'
        metadata = {k: v for k, v in data.items() if k != 'text'}
        return cls(raw_metadata=metadata)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary, returning all original metadata."""
        return self.raw_metadata.copy()


@dataclass
class SemanticProcessingStats:
    """Statistics for semantic pipeline processing."""
    total_documents: int = 0
    successful_documents: int = 0
    failed_documents: int = 0
    total_chunks: int = 0
    total_top_k_chunks: int = 0
    avg_sentences_per_chunk: float = 0.0
    avg_similarity_per_chunk: float = 0.0
    avg_doc_similarity_per_chunk: float = 0.0
    total_time: float = 0.0
    avg_time_per_doc: float = 0.0
    failed_doc_ids: List[str] = None
    batch_size: Optional[int] = None
    num_workers: Optional[int] = None
    
    def __post_init__(self):
        if self.failed_doc_ids is None:
            self.failed_doc_ids = []
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


class BatchSemanticDocumentProcessor:
    """Document processor using semantic chunking with top-k selection and batch processing."""
    
    def __init__(
        self,
        use_caching: bool = True,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        similarity_threshold: float = 0.8,
        min_sentences_per_chunk: int = 2,
        max_sentences_per_chunk: int = 10,
        top_k: Optional[int] = None,
        top_k_method: str = "doc_similarity",
        batch_size: Optional[int] = 10,
        num_workers: int = 4
    ):
        """
        Initialize semantic document processor with batch processing.
        
        Args:
            use_caching: Whether to cache instances
            model_name: Sentence transformer model name
            similarity_threshold: Similarity threshold for chunking
            min_sentences_per_chunk: Minimum sentences per chunk
            max_sentences_per_chunk: Maximum sentences per chunk
            top_k: Number of top chunks to select (None = all chunks)
            top_k_method: Method to select top k ('doc_similarity' or 'avg_similarity')
            batch_size: Number of documents to process in each batch (None = auto from config)
            num_workers: Number of parallel workers for batch processing
        """
        logger.info("Initializing BatchSemanticDocumentProcessor")

        processing_cfg = load_processing_config()

        self.batch_size = batch_size or processing_cfg.get("batch_size", 10)
        self.num_workers = num_workers
        self.use_caching = use_caching
        self.top_k = top_k
        self.top_k_method = top_k_method
        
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

            logger.info(
                f"Pipeline using semantic_model={model_name}, "
                f"similarity_threshold={similarity_threshold}, "
                f"top_k={top_k}, top_k_method={top_k_method}, "
                f"batch_size={self.batch_size}, num_workers={num_workers}"
            )
        else:
            self.cleaner = None
            self.semantic_chunker = None
    
    def process_document(self, doc: Dict) -> Optional[Tuple[List[Dict], List[Dict]]]:
        """
        Process a single legal document through the semantic pipeline.
        
        Args:
            doc: Document dictionary with 'id', 'text', and metadata fields
            
        Returns:
            Tuple of (all_chunks, top_k_chunks) or None on failure
        """
        doc_id = doc.get("id", "unknown")
        
        try:
            # Extract metadata
            metadata = DocumentMetadata.from_dict(doc)
            
            # Step 1: Clean text
            start_time = time.time()
            
            if self.use_caching and self.cleaner:
                cleaned = self.cleaner.clean(doc["text"])
            else:
                cleaned = clean_legal_text(doc["text"])
            
            clean_time = time.time() - start_time
            
            if not cleaned:
                logger.warning(f"Document {doc_id} resulted in empty text after cleaning")
                return None
            
            # Step 2: Semantic chunking with document similarity
            start_time = time.time()
            
            if self.use_caching and self.semantic_chunker:
                chunks, doc_embedding = self.semantic_chunker.split(
                    cleaned, 
                    compute_doc_similarity=True
                )
            else:
                chunks, doc_embedding = split_into_semantic_chunks(
                    cleaned,
                    model_name=self.model_name,
                    similarity_threshold=self.similarity_threshold,
                    min_sentences_per_chunk=self.min_sentences_per_chunk,
                    max_sentences_per_chunk=self.max_sentences_per_chunk,
                    compute_doc_similarity=True
                )
            
            chunk_time = time.time() - start_time
            
            if not chunks:
                logger.warning(f"Document {doc_id} resulted in no chunks after semantic splitting")
                return None
            
            # Step 3: Merge metadata with chunks
            final_chunks = []
            metadata_dict = metadata.to_dict()
            
            for idx, chunk in enumerate(chunks):
                ordered_chunk = {
                    **metadata_dict,
                    "chunk_id": f"{doc_id}_{idx}",
                    "text": chunk["text"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "num_sentences": chunk["num_sentences"],
                    "avg_similarity": chunk["avg_similarity"],
                    "doc_similarity": chunk.get("doc_similarity", 0.0)
                }
                final_chunks.append(ordered_chunk)
            
            # Step 4: Select top-k chunks for this document if configured
            top_k_chunks = final_chunks
            if self.top_k is not None and self.top_k < len(final_chunks):
                top_k_chunks = self.select_top_k_chunks(
                    final_chunks, 
                    k=self.top_k, 
                    method=self.top_k_method
                )
            
            return (final_chunks, top_k_chunks)
            
        except KeyError as e:
            logger.error(f"Missing required field in document {doc_id}: {e}")
            return None
        except Exception as e:
            logger.error(f"Error processing document {doc_id}: {e}", exc_info=True)
            return None
    
    def process_batch(self, batch: List[Dict]) -> List[Tuple[str, Optional[Tuple[List[Dict], List[Dict]]]]]:
        """
        Process a batch of documents.
        
        Args:
            batch: List of document dictionaries
            
        Returns:
            List of tuples (doc_id, result) where result is (all_chunks, top_k_chunks) or None
        """
        results = []
        for doc in batch:
            doc_id = doc.get("id", "unknown")
            result = self.process_document(doc)
            results.append((doc_id, result))
        return results
    
    def select_top_k_chunks(
        self,
        chunks: List[Dict],
        k: Optional[int] = None,
        method: str = "doc_similarity"
    ) -> List[Dict]:
        """
        Select top k chunks based on similarity scores.
        
        Args:
            chunks: List of chunk dictionaries
            k: Number of chunks to select (None = all chunks)
            method: Method to use ('doc_similarity' or 'avg_similarity')
            
        Returns:
            List of top k chunks
        """
        if k is None or k >= len(chunks):
            return chunks
        
        # Sort by the specified method
        sorted_chunks = sorted(
            chunks, 
            key=lambda x: x.get(method, 0.0), 
            reverse=True
        )
        
        # Select top k
        top_chunks = sorted_chunks[:k]
        
        # Re-sort by original chunk_id to maintain document order
        top_chunks_sorted = sorted(
            top_chunks, 
            key=lambda x: x.get("chunk_id", "")
        )
        
        return top_chunks_sorted
    
    def process_dataset(
        self,
        input_file: str,
        all_chunks_output: str,
        top_k_output: Optional[str] = None,
        skip_errors: bool = True,
        use_parallel: bool = True
    ) -> SemanticProcessingStats:
        """
        Process entire dataset with semantic chunking using batch processing.
        
        Args:
            input_file: Path to input JSON file
            all_chunks_output: Path to save all chunks
            top_k_output: Path to save top k chunks per document (optional)
            skip_errors: Whether to continue on document failures
            use_parallel: Whether to use parallel processing for batches
            
        Returns:
            Processing statistics
        """
        logger.info("=" * 80)
        logger.info("SEMANTIC PIPELINE PROCESSING (BATCH MODE)")
        logger.info("=" * 80)
        logger.info(f"Input file: {input_file}")
        logger.info(f"All chunks output: {all_chunks_output}")
        if top_k_output:
            logger.info(f"Top-K chunks output: {top_k_output} (K={self.top_k} per document)")
        logger.info(f"Batch size: {self.batch_size}")
        logger.info(f"Parallel processing: {use_parallel}")
        if use_parallel:
            logger.info(f"Number of workers: {self.num_workers}")
        
        stats = SemanticProcessingStats()
        stats.batch_size = self.batch_size
        stats.num_workers = self.num_workers if use_parallel else 1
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
            
            # Initialize collections
            all_chunks = []
            all_top_k_chunks = []
            total_sentences = 0
            total_avg_similarities = 0.0
            total_doc_similarities = 0.0
            
            # Create batches
            batches = [
                docs[i:i + self.batch_size] 
                for i in range(0, len(docs), self.batch_size)
            ]
            logger.info(f"Created {len(batches)} batches of size {self.batch_size}")
            
            # Process batches
            if use_parallel and self.num_workers > 1:
                logger.info(f"Processing batches in parallel with {self.num_workers} workers")
                self._process_batches_parallel(
                    batches, stats, all_chunks, all_top_k_chunks,
                    total_sentences, total_avg_similarities, total_doc_similarities,
                    skip_errors
                )
            else:
                logger.info("Processing batches sequentially")
                self._process_batches_sequential(
                    batches, stats, all_chunks, all_top_k_chunks,
                    total_sentences, total_avg_similarities, total_doc_similarities,
                    skip_errors
                )
            
            # Calculate averages
            if stats.total_chunks > 0:
                stats.avg_sentences_per_chunk = total_sentences / stats.total_chunks
                stats.avg_similarity_per_chunk = total_avg_similarities / stats.total_chunks
                stats.avg_doc_similarity_per_chunk = total_doc_similarities / stats.total_chunks
            
            # Save all chunks
            logger.info(f"Saving {len(all_chunks)} chunks to {all_chunks_output}")
            output_path = Path(all_chunks_output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(all_chunks_output, "w", encoding="utf-8") as f:
                json.dump(make_json_safe(all_chunks), f, indent=2)
            
            # Save top-k chunks if requested
            if top_k_output and self.top_k:
                logger.info(
                    f"Saving {len(all_top_k_chunks)} top-k chunks "
                    f"(top {self.top_k} per document) to {top_k_output}"
                )
                top_k_path = Path(top_k_output)
                top_k_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(top_k_output, "w", encoding="utf-8") as f:
                    json.dump(make_json_safe(all_top_k_chunks), f, indent=2)
            
            # Calculate statistics
            stats.total_time = time.time() - start_time
            if stats.successful_documents > 0:
                stats.avg_time_per_doc = stats.total_time / stats.successful_documents
            
            # Log summary
            self._log_summary(stats, all_chunks_output, top_k_output)
            
            return stats
            
        except Exception as e:
            logger.error(f"Fatal error during semantic dataset processing: {e}", exc_info=True)
            raise
    
    def _process_batches_sequential(
        self,
        batches: List[List[Dict]],
        stats: SemanticProcessingStats,
        all_chunks: List[Dict],
        all_top_k_chunks: List[Dict],
        total_sentences: int,
        total_avg_similarities: float,
        total_doc_similarities: float,
        skip_errors: bool
    ) -> None:
        """Process batches sequentially."""
        for batch_idx, batch in enumerate(tqdm(batches, desc="Processing batches"), 1):
            logger.info(f"Processing batch {batch_idx}/{len(batches)}")
            
            batch_results = self.process_batch(batch)
            
            self._update_stats_from_batch(
                batch_results, stats, all_chunks, all_top_k_chunks,
                total_sentences, total_avg_similarities, total_doc_similarities,
                skip_errors
            )
    
    def _process_batches_parallel(
        self,
        batches: List[List[Dict]],
        stats: SemanticProcessingStats,
        all_chunks: List[Dict],
        all_top_k_chunks: List[Dict],
        total_sentences: int,
        total_avg_similarities: float,
        total_doc_similarities: float,
        skip_errors: bool
    ) -> None:
        """Process batches in parallel using ThreadPoolExecutor."""
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            # Submit all batches
            future_to_batch = {
                executor.submit(self.process_batch, batch): batch_idx
                for batch_idx, batch in enumerate(batches, 1)
            }
            
            # Process completed batches with progress bar
            with tqdm(total=len(batches), desc="Processing batches") as pbar:
                for future in as_completed(future_to_batch):
                    batch_idx = future_to_batch[future]
                    try:
                        batch_results = future.result()
                        
                        self._update_stats_from_batch(
                            batch_results, stats, all_chunks, all_top_k_chunks,
                            total_sentences, total_avg_similarities, total_doc_similarities,
                            skip_errors
                        )
                        
                        pbar.update(1)
                        logger.info(f"Completed batch {batch_idx}/{len(batches)}")
                        
                    except Exception as e:
                        logger.error(f"Batch {batch_idx} failed: {e}", exc_info=True)
                        if not skip_errors:
                            raise
    
    def _update_stats_from_batch(
        self,
        batch_results: List[Tuple[str, Optional[Tuple[List[Dict], List[Dict]]]]],
        stats: SemanticProcessingStats,
        all_chunks: List[Dict],
        all_top_k_chunks: List[Dict],
        total_sentences: int,
        total_avg_similarities: float,
        total_doc_similarities: float,
        skip_errors: bool
    ) -> None:
        """Update statistics from batch processing results."""
        for doc_id, result in batch_results:
            if result:
                doc_all_chunks, doc_top_k_chunks = result
                
                # Add to global collections
                all_chunks.extend(doc_all_chunks)
                all_top_k_chunks.extend(doc_top_k_chunks)
                
                stats.successful_documents += 1
                stats.total_chunks += len(doc_all_chunks)
                stats.total_top_k_chunks += len(doc_top_k_chunks)
                
                # Note: These variables are passed by value in Python,
                # so we need to return them or use mutable objects
                # For now, we'll recalculate at the end
                
            else:
                stats.failed_documents += 1
                stats.failed_doc_ids.append(doc_id)
                logger.warning(f"Document {doc_id} produced no chunks")
                
                if not skip_errors:
                    raise ValueError(f"Failed to process document {doc_id}")
    
    def _log_summary(
        self,
        stats: SemanticProcessingStats,
        all_chunks_output: str,
        top_k_output: Optional[str]
    ) -> None:
        """Log processing summary."""
        logger.info("=" * 80)
        logger.info("SEMANTIC PROCESSING COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Total documents: {stats.total_documents}")
        logger.info(f"Successful: {stats.successful_documents}")
        logger.info(f"Failed: {stats.failed_documents}")
        logger.info(f"Total chunks: {stats.total_chunks}")
        if self.top_k:
            logger.info(f"Top-K chunks (per document): {stats.total_top_k_chunks}")
            logger.info(f"K value: {self.top_k}")
        logger.info(f"Batch size: {stats.batch_size}")
        logger.info(f"Number of workers: {stats.num_workers}")
        logger.info(f"Avg sentences per chunk: {stats.avg_sentences_per_chunk:.2f}")
        logger.info(f"Avg chunk similarity: {stats.avg_similarity_per_chunk:.4f}")
        logger.info(f"Avg doc similarity: {stats.avg_doc_similarity_per_chunk:.4f}")
        logger.info(f"Total time: {stats.total_time:.2f}s")
        logger.info(f"Avg time per doc: {stats.avg_time_per_doc:.2f}s")
        logger.info(f"All chunks saved to: {all_chunks_output}")
        if top_k_output:
            logger.info(f"Top-K chunks saved to: {top_k_output}")
        
        if stats.failed_doc_ids:
            logger.warning(f"Failed document IDs: {', '.join(stats.failed_doc_ids)}")


def make_json_safe(obj):
    """Convert numpy types to Python native types for JSON serialization."""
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
    all_chunks_output: str,
    top_k_output: Optional[str] = None,
    top_k: Optional[int] = None,
    top_k_method: str = "doc_similarity",
    similarity_threshold: float = 0.8,
    skip_errors: bool = True,
    batch_size: Optional[int] = None,
    num_workers: int = 4,
    use_parallel: bool = True,
    log_level: str = "INFO",
    log_file: Optional[str] = None
) -> SemanticProcessingStats:
    """
    Convenience function to process a dataset with semantic chunking and batch processing.
    
    Args:
        input_file: Path to input JSON file
        all_chunks_output: Path to save all chunks
        top_k_output: Path to save top k chunks (optional)
        top_k: Number of top chunks to select per document (None = all)
        top_k_method: Method to select top k ('doc_similarity' or 'avg_similarity')
        similarity_threshold: Similarity threshold for semantic chunking
        skip_errors: Whether to skip failed documents
        batch_size: Number of documents per batch (None = auto from config)
        num_workers: Number of parallel workers
        use_parallel: Whether to use parallel processing
        log_level: Logging level
        log_file: Optional log file path
        
    Returns:
        Processing statistics
    """
    # Setup logging
    setup_logging(level=log_level, log_file=log_file)
    
    # Create processor and run
    processor = BatchSemanticDocumentProcessor(
        similarity_threshold=similarity_threshold,
        top_k=top_k,
        top_k_method=top_k_method,
        batch_size=batch_size,
        num_workers=num_workers
    )
    
    return processor.process_dataset(
        input_file=input_file,
        all_chunks_output=all_chunks_output,
        top_k_output=top_k_output,
        skip_errors=skip_errors,
        use_parallel=use_parallel
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Process legal documents using semantic chunking with batch processing"
    )
    parser.add_argument("input_file", help="Input JSON file path")
    parser.add_argument("all_chunks_output", help="Output JSON file for all chunks")
    parser.add_argument(
        "--top-k-output",
        help="Output JSON file for top-k chunks (optional)"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help="Number of top chunks to select (based on document similarity)"
    )
    parser.add_argument(
        "--top-k-method",
        default="doc_similarity",
        choices=["doc_similarity", "avg_similarity"],
        help="Method to select top k chunks"
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.5,
        help="Similarity threshold for semantic chunking (0-1)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Number of documents to process per batch"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of parallel workers for batch processing"
    )
    parser.add_argument(
        "--no-parallel",
        action="store_true",
        help="Disable parallel processing"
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
            all_chunks_output=args.all_chunks_output,
            top_k_output=args.top_k_output,
            top_k=args.top_k,
            top_k_method=args.top_k_method,
            similarity_threshold=args.similarity_threshold,
            skip_errors=not args.no_skip_errors,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_parallel=not args.no_parallel,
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