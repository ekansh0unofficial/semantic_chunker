"""
Pipeline Processor Module
Orchestrates the complete legal document processing pipeline.
Now using paragraph splitter instead of sentence splitter.
"""
import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict

from config_loader import load_classifier_config, load_processing_config, load_paragraph_splitter_config
from legal_text_cleaner import clean_legal_text, LegalTextCleaner
from depreciated.paragraph_splitter import split_into_paragraphs_with_offsets, ParagraphSplitter, SplitStrategy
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
class ProcessingStats:
    """Statistics for pipeline processing."""
    total_documents: int = 0
    successful_documents: int = 0
    failed_documents: int = 0
    total_chunks: int = 0
    total_time: float = 0.0
    avg_time_per_doc: float = 0.0
    failed_doc_ids: List[str] = None
    
    def __post_init__(self):
        if self.failed_doc_ids is None:
            self.failed_doc_ids = []
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


class DocumentProcessor:
    """Optimized document processor with comprehensive logging using paragraph splitter."""
    
    def __init__(
        self,
        use_caching: bool = True,
        split_strategy: Optional[str] = None,
        custom_pattern: Optional[str] = None,
        fixed_size: Optional[int] = None,
        min_chunk_size: Optional[int] = None
    ):
        """
        Initialize DocumentProcessor.
        
        Args:
            use_caching: Whether to cache component instances
            split_strategy: Override config splitting strategy
            custom_pattern: Override custom regex pattern
            fixed_size: Override fixed size for FIXED_SIZE strategy
            min_chunk_size: Override minimum chunk size
        """
        logger.info("Initializing DocumentProcessor with paragraph splitter")

        processing_cfg = load_processing_config()
        classifier_cfg = load_classifier_config()
        splitter_cfg = load_paragraph_splitter_config()

        self.batch_size = processing_cfg["batch_size"]
        self.use_caching = use_caching
        
        # Override splitter config if provided
        self.split_strategy = split_strategy or splitter_cfg["strategy"]
        self.custom_pattern = custom_pattern or splitter_cfg["custom_pattern"]
        self.fixed_size = fixed_size or splitter_cfg["fixed_size"]
        self.min_chunk_size = min_chunk_size or splitter_cfg["min_chunk_size"]

        if use_caching:
            self.cleaner = LegalTextCleaner()
            
            # Map string strategy to enum
            strategy_map = {
                "double_newline": SplitStrategy.DOUBLE_NEWLINE,
                "single_newline": SplitStrategy.SINGLE_NEWLINE,
                "sentence": SplitStrategy.SENTENCE,
                "fixed_size": SplitStrategy.FIXED_SIZE,
                "regex": SplitStrategy.REGEX
            }
            
            strategy_enum = strategy_map.get(
                self.split_strategy.lower(),
                SplitStrategy.DOUBLE_NEWLINE
            )
            
            self.splitter = ParagraphSplitter(
                strategy=strategy_enum,
                custom_pattern=self.custom_pattern,
                fixed_size=self.fixed_size,
                min_chunk_size=self.min_chunk_size
            )
            
            self.classifier = LegalRoleClassifier(classifier_cfg)

            logger.info(
                f"Pipeline using model={classifier_cfg.model}, "
                f"batch_size={classifier_cfg.batch_size}, "
                f"split_strategy={self.split_strategy}, "
                f"min_chunk_size={self.min_chunk_size}"
            )
        else:
            self.cleaner = None
            self.splitter = None
            self.classifier = None
    
    def process_document(self, doc: Dict) -> Optional[List[Dict]]:
        """
        Process a single legal document through the pipeline.
        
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
            
            # Step 2: Paragraph chunking
            logger.debug(f"Step 2/3: Splitting paragraphs for {doc_id}")
            start_time = time.time()
            
            if self.use_caching and self.splitter:
                chunks = self.splitter.split(cleaned)
            else:
                # Map string strategy to enum for non-cached mode
                strategy_map = {
                    "double_newline": SplitStrategy.DOUBLE_NEWLINE,
                    "single_newline": SplitStrategy.SINGLE_NEWLINE,
                    "sentence": SplitStrategy.SENTENCE,
                    "fixed_size": SplitStrategy.FIXED_SIZE,
                    "regex": SplitStrategy.REGEX
                }
                strategy_enum = strategy_map.get(
                    self.split_strategy.lower(),
                    SplitStrategy.DOUBLE_NEWLINE
                )
                
                chunks = split_into_paragraphs_with_offsets(
                    cleaned,
                    strategy=strategy_enum,
                    custom_pattern=self.custom_pattern,
                    min_chunk_size=self.min_chunk_size
                )
            
            split_time = time.time() - start_time
            logger.debug(f"Splitting completed in {split_time:.2f}s - {len(chunks)} chunks")
            
            if not chunks:
                logger.warning(f"Document {doc_id} resulted in no chunks after splitting")
                return None
            
            # Step 3: Role classification
            logger.debug(f"Step 3/3: Classifying roles for {doc_id}")
            start_time = time.time()
            
            if self.use_caching and self.classifier:
                labeled = self.classifier.classify(chunks)
            else:
                labeled = assign_roles_llm(chunks, batch_size=self.batch_size)
            
            classify_time = time.time() - start_time
            logger.debug(f"Classification completed in {classify_time:.2f}s")
            
            # Step 4: Merge metadata with chunks
            logger.debug(f"Step 4/3: Merging metadata for {doc_id}")
            final_chunks = []
            metadata_dict = metadata.to_dict()
            
            for idx, chunk in enumerate(labeled):
                ordered_chunk = {
                    **metadata_dict,
                    "chunk_id": f"{doc_id}_{idx}",
                    **chunk
                }
                final_chunks.append(ordered_chunk)
            
            total_time = clean_time + split_time + classify_time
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
    ) -> ProcessingStats:
        """
        Process an entire dataset of legal documents.
        
        Args:
            input_file: Path to input JSON file
            output_file: Path to output JSON file
            skip_errors: Whether to skip failed documents or raise error
            
        Returns:
            Processing statistics
        """
        logger.info(f"Starting dataset processing: {input_file} -> {output_file}")
        
        stats = ProcessingStats()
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
            
            for i, doc in enumerate(docs, 1):
                doc_id = doc.get("id", f"unknown_{i}")
                logger.info(f"Processing document {i}/{stats.total_documents}: {doc_id}")
                
                chunks = self.process_document(doc)
                
                if chunks:
                    all_chunks.extend(chunks)
                    stats.successful_documents += 1
                    stats.total_chunks += len(chunks)
                    logger.info(f"Document {doc_id} added {len(chunks)} chunks")
                else:
                    stats.failed_documents += 1
                    stats.failed_doc_ids.append(doc_id)
                    logger.warning(f"Document {doc_id} produced no chunks")
                    
                    if not skip_errors:
                        raise ValueError(f"Failed to process document {doc_id}")
            
            # Save output
            logger.info(f"Saving {len(all_chunks)} chunks to {output_file}")
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(all_chunks, f, indent=2)
            
            # Calculate statistics
            stats.total_time = time.time() - start_time
            if stats.successful_documents > 0:
                stats.avg_time_per_doc = stats.total_time / stats.successful_documents
            
            # Log summary
            logger.info("=" * 80)
            logger.info("PROCESSING COMPLETE")
            logger.info("=" * 80)
            logger.info(f"Total documents: {stats.total_documents}")
            logger.info(f"Successful: {stats.successful_documents}")
            logger.info(f"Failed: {stats.failed_documents}")
            logger.info(f"Total chunks: {stats.total_chunks}")
            logger.info(f"Total time: {stats.total_time:.2f}s")
            logger.info(f"Avg time per doc: {stats.avg_time_per_doc:.2f}s")
            logger.info(f"Output saved to: {output_file}")
            
            if stats.failed_doc_ids:
                logger.warning(f"Failed document IDs: {', '.join(stats.failed_doc_ids)}")
            
            return stats
            
        except Exception as e:
            logger.error(f"Fatal error during dataset processing: {e}", exc_info=True)
            raise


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


def process_dataset(
    input_file: str,
    output_file: str,
    batch_size: int = 3,
    split_strategy: str = "double_newline",
    skip_errors: bool = True,
    log_level: str = "INFO",
    log_file: Optional[str] = None
) -> ProcessingStats:
    """
    Convenience function to process a dataset with logging.
    
    Args:
        input_file: Path to input JSON file
        output_file: Path to output JSON file
        batch_size: Batch size for LLM classification
        split_strategy: Splitting strategy (double_newline, single_newline, sentence, fixed_size, regex)
        skip_errors: Whether to skip failed documents
        log_level: Logging level
        log_file: Optional log file path
        
    Returns:
        Processing statistics
    """
    # Setup logging
    setup_logging(level=log_level, log_file=log_file)
    
    # Create processor and run
    processor = DocumentProcessor(split_strategy=split_strategy)
    return processor.process_dataset(input_file, output_file, skip_errors=skip_errors)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Process legal documents through the pipeline")
    parser.add_argument("input_file", help="Input JSON file path")
    parser.add_argument("output_file", help="Output JSON file path")
    parser.add_argument("--batch-size", type=int, default=3, help="Batch size for classification")
    parser.add_argument(
        "--split-strategy",
        default="double_newline",
        choices=["double_newline", "single_newline", "sentence", "fixed_size", "regex"],
        help="Paragraph splitting strategy"
    )
    parser.add_argument("--custom-pattern", help="Custom regex pattern for 'regex' strategy")
    parser.add_argument("--fixed-size", type=int, help="Character count for 'fixed_size' strategy")
    parser.add_argument("--min-chunk-size", type=int, help="Minimum chunk size in characters")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-file", help="Optional log file path")
    parser.add_argument("--no-skip-errors", action="store_true", help="Raise error on document failure")
    
    args = parser.parse_args()
    
    try:
        # Setup logging
        setup_logging(level=args.log_level, log_file=args.log_file)
        
        # Create processor with custom settings
        processor = DocumentProcessor(
            split_strategy=args.split_strategy,
            custom_pattern=args.custom_pattern,
            fixed_size=args.fixed_size,
            min_chunk_size=args.min_chunk_size
        )
        
        stats = processor.process_dataset(
            input_file=args.input_file,
            output_file=args.output_file,
            skip_errors=not args.no_skip_errors
        )
        
        print("\n" + "=" * 80)
        print("PROCESSING STATISTICS")
        print("=" * 80)
        print(json.dumps(stats.to_dict(), indent=2))
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        exit(1)