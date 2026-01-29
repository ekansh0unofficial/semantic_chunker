"""
Paragraph Splitter Module
Splits legal text into paragraphs with character offsets, handling various paragraph delimiters.
"""
import re
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum

# Configure logger
logger = logging.getLogger(__name__)


class SplitStrategy(Enum):
    """Enumeration of splitting strategies."""
    DOUBLE_NEWLINE = "double_newline"  # Split on \n\n
    SINGLE_NEWLINE = "single_newline"  # Split on \n
    SENTENCE = "sentence"  # Split on sentence boundaries
    FIXED_SIZE = "fixed_size"  # Split by character count
    REGEX = "regex"  # Custom regex pattern


@dataclass
class Chunk:
    """Structured chunk data."""
    chunk_id: int
    text: str
    start_char: int
    end_char: int
    
    def to_dict(self) -> Dict:
        """Convert to dictionary format."""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "start_char": self.start_char,
            "end_char": self.end_char
        }


class ParagraphSplitter:
    """Flexible paragraph/regex-based splitter for legal texts."""
    
    def __init__(
        self,
        strategy: SplitStrategy = SplitStrategy.DOUBLE_NEWLINE,
        custom_pattern: Optional[str] = None,
        fixed_size: int = 1000,
        min_chunk_size: int = 50
    ):
        """
        Initialize paragraph splitter.
        
        Args:
            strategy: Splitting strategy to use
            custom_pattern: Custom regex pattern for REGEX strategy
            fixed_size: Character count for FIXED_SIZE strategy
            min_chunk_size: Minimum characters required for a valid chunk
        """
        self.strategy = strategy
        self.custom_pattern = custom_pattern
        self.fixed_size = fixed_size
        self.min_chunk_size = min_chunk_size
        
        # Pre-compile regex patterns based on strategy
        if strategy == SplitStrategy.DOUBLE_NEWLINE:
            self.split_pattern = re.compile(r'\n\s*\n')
        elif strategy == SplitStrategy.SINGLE_NEWLINE:
            self.split_pattern = re.compile(r'\n')
        elif strategy == SplitStrategy.SENTENCE:
            self.split_pattern = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
        elif strategy == SplitStrategy.REGEX and custom_pattern:
            self.split_pattern = re.compile(custom_pattern)
        else:
            self.split_pattern = None
        
        self.whitespace_pattern = re.compile(r'\s+')
        
        logger.info(
            f"ParagraphSplitter initialized with strategy={strategy.value}, "
            f"min_chunk_size={min_chunk_size}"
        )
    
    def _split_by_pattern(self, text: str) -> List[str]:
        """
        Split text using regex pattern.
        
        Args:
            text: Input text
            
        Returns:
            List of text chunks
        """
        if self.split_pattern is None:
            return [text]
        
        return self.split_pattern.split(text)
    
    def _split_by_fixed_size(self, text: str) -> List[str]:
        """
        Split text into fixed-size chunks.
        
        Args:
            text: Input text
            
        Returns:
            List of text chunks
        """
        chunks = []
        for i in range(0, len(text), self.fixed_size):
            chunks.append(text[i:i + self.fixed_size])
        return chunks
    
    def split(self, text: str) -> List[Dict]:
        """
        Split text into chunks with character offsets.
        
        Args:
            text: Input text to split
            
        Returns:
            List of chunk dictionaries with metadata
        """
        if not text:
            logger.warning("Empty text provided for splitting")
            return []
        
        original_length = len(text)
        logger.info(f"Starting paragraph splitting. Text length: {original_length} chars")
        
        try:
            # Normalize whitespace while preserving paragraph structure
            # Don't collapse all whitespace - preserve newlines for paragraph detection
            if self.strategy in [SplitStrategy.DOUBLE_NEWLINE, SplitStrategy.SINGLE_NEWLINE]:
                # Keep newlines, just normalize spaces within lines
                text = re.sub(r'[ \t]+', ' ', text)
            else:
                text = self.whitespace_pattern.sub(' ', text).strip()
            
            # Split based on strategy
            if self.strategy == SplitStrategy.FIXED_SIZE:
                raw_chunks = self._split_by_fixed_size(text)
            else:
                raw_chunks = self._split_by_pattern(text)
            
            chunks: List[Chunk] = []
            current_pos = 0
            chunk_id = 1
            skipped_count = 0
            
            for raw_chunk in raw_chunks:
                raw_chunk = raw_chunk.strip()
                
                # Skip chunks that are too small
                if len(raw_chunk) < self.min_chunk_size:
                    skipped_count += 1
                    # Still update position for accurate offset tracking
                    current_pos = text.find(raw_chunk, current_pos)
                    if current_pos != -1:
                        current_pos += len(raw_chunk)
                    continue
                
                # Find chunk position in original text
                start_char = text.find(raw_chunk, current_pos)
                if start_char == -1:
                    logger.warning(
                        f"Could not locate chunk {chunk_id} in original text. "
                        f"Preview: {raw_chunk[:50]}..."
                    )
                    start_char = current_pos
                
                end_char = start_char + len(raw_chunk)
                
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        text=raw_chunk,
                        start_char=start_char,
                        end_char=end_char
                    )
                )
                
                current_pos = end_char
                chunk_id += 1
            
            logger.info(
                f"Paragraph splitting complete. "
                f"Extracted {len(chunks)} chunks, skipped {skipped_count} small chunks"
            )
            
            # Convert to dict format
            return [c.to_dict() for c in chunks]
            
        except Exception as e:
            logger.error(f"Error during paragraph splitting: {e}", exc_info=True)
            raise


# Backward compatibility function
def split_into_paragraphs_with_offsets(
    text: str,
    strategy: SplitStrategy = SplitStrategy.DOUBLE_NEWLINE,
    custom_pattern: Optional[str] = None,
    min_chunk_size: int = 50
) -> List[Dict]:
    """
    Split text into paragraphs with character offsets.
    
    Args:
        text: Input text
        strategy: Splitting strategy
        custom_pattern: Custom regex pattern for REGEX strategy
        min_chunk_size: Minimum characters for valid chunks
        
    Returns:
        List of chunk dictionaries
    """
    splitter = ParagraphSplitter(
        strategy=strategy,
        custom_pattern=custom_pattern,
        min_chunk_size=min_chunk_size
    )
    return splitter.split(text)


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    from legal_text_cleaner import clean_legal_text
    
    # Test with sample text
    sample = """
    This is the first paragraph of the judgment. It contains multiple sentences.
    The court held that Ltd. companies must follow regulations.
    
    This is the second paragraph. Mr. Smith v. Jones was cited as precedent.
    The appellant argued that the contract was invalid.
    
    This is the third paragraph containing the final order.
    The court hereby orders the parties to comply with the terms.
    """
    
    cleaned = clean_legal_text(sample)
    
    # Test different strategies
    print("\n=== DOUBLE NEWLINE STRATEGY ===")
    chunks = split_into_paragraphs_with_offsets(cleaned, strategy=SplitStrategy.DOUBLE_NEWLINE)
    print(f"Total chunks: {len(chunks)}")
    for chunk in chunks:
        print(f"\nChunk {chunk['chunk_id']}:")
        print(f"  Text: {chunk['text'][:80]}...")
        print(f"  Position: [{chunk['start_char']}:{chunk['end_char']}]")
    
    print("\n=== SINGLE NEWLINE STRATEGY ===")
    chunks = split_into_paragraphs_with_offsets(cleaned, strategy=SplitStrategy.SINGLE_NEWLINE)
    print(f"Total chunks: {len(chunks)}")
    
    print("\n=== FIXED SIZE STRATEGY (100 chars) ===")
    splitter = ParagraphSplitter(strategy=SplitStrategy.FIXED_SIZE, fixed_size=100)
    chunks = splitter.split(cleaned)
    print(f"Total chunks: {len(chunks)}")