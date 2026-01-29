"""
Semantic Chunker Module
Splits legal text into semantically coherent chunks using embedding similarity.
No overlap between chunks.
"""
import re
import logging
import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass
from sentence_transformers import SentenceTransformer

# Configure logger
logger = logging.getLogger(__name__)


@dataclass
class SemanticChunk:
    """Structured semantic chunk data."""
    chunk_id: int
    text: str
    start_char: int
    end_char: int
    sentences: List[str]
    avg_similarity: float
    
    def to_dict(self) -> Dict:
        """Convert to dictionary format."""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "num_sentences": len(self.sentences),
            "avg_similarity": round(self.avg_similarity, 4)
        }


class SemanticChunker:
    """
    Semantic chunker that groups sentences based on embedding similarity.
    Uses cosine similarity between consecutive sentences to determine chunk boundaries.
    No overlap between chunks.
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        similarity_threshold: float = 0.5,
        min_sentences_per_chunk: int = 2,
        max_sentences_per_chunk: int = 10,
        min_chunk_size: int = 100
    ):
        """
        Initialize semantic chunker.
        
        Args:
            model_name: HuggingFace model for sentence embeddings
            similarity_threshold: Cosine similarity threshold for grouping (0-1)
            min_sentences_per_chunk: Minimum sentences per chunk
            max_sentences_per_chunk: Maximum sentences per chunk
            min_chunk_size: Minimum characters for valid chunks
        """
        self.similarity_threshold = similarity_threshold
        self.min_sentences_per_chunk = min_sentences_per_chunk
        self.max_sentences_per_chunk = max_sentences_per_chunk
        self.min_chunk_size = min_chunk_size
        
        logger.info(f"Loading sentence transformer model: {model_name}")
        try:
            self.model = SentenceTransformer(model_name)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        # Pre-compile sentence splitting pattern
        self.sentence_pattern = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
        self.whitespace_pattern = re.compile(r'\s+')
        
        logger.info(
            f"SemanticChunker initialized with threshold={similarity_threshold}, "
            f"min_sentences={min_sentences_per_chunk}, max_sentences={max_sentences_per_chunk}"
        )
    
    def _split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text: Input text
            
        Returns:
            List of sentences
        """
        # Normalize whitespace
        text = self.whitespace_pattern.sub(' ', text).strip()
        
        # Split on sentence boundaries
        sentences = self.sentence_pattern.split(text)
        
        # Clean and filter
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def _compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            emb1: First embedding vector
            emb2: Second embedding vector
            
        Returns:
            Cosine similarity score
        """
        dot_product = np.dot(emb1, emb2)
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def _create_semantic_chunks(
        self,
        sentences: List[str],
        embeddings: np.ndarray
    ) -> List[List[int]]:
        """
        Group sentences into chunks based on semantic similarity.
        
        Args:
            sentences: List of sentence strings
            embeddings: Sentence embeddings matrix
            
        Returns:
            List of sentence index groups
        """
        if len(sentences) == 0:
            return []
        
        if len(sentences) == 1:
            return [[0]]
        
        chunks = []
        current_chunk = [0]
        similarities = []
        
        for i in range(1, len(sentences)):
            # Compute similarity with previous sentence
            similarity = self._compute_similarity(embeddings[i-1], embeddings[i])
            similarities.append(similarity)
            
            # Check if we should start a new chunk
            should_split = (
                similarity < self.similarity_threshold or
                len(current_chunk) >= self.max_sentences_per_chunk
            )
            
            if should_split and len(current_chunk) >= self.min_sentences_per_chunk:
                chunks.append(current_chunk)
                current_chunk = [i]
            else:
                current_chunk.append(i)
        
        # Add final chunk
        if current_chunk:
            # If last chunk is too small, merge with previous
            if len(current_chunk) < self.min_sentences_per_chunk and chunks:
                chunks[-1].extend(current_chunk)
            else:
                chunks.append(current_chunk)
        
        logger.debug(
            f"Created {len(chunks)} semantic chunks from {len(sentences)} sentences. "
            f"Avg similarity: {np.mean(similarities):.3f}"
        )
        
        return chunks
    
    def split(self, text: str) -> List[Dict]:
        """
        Split text into semantic chunks with character offsets.
        No overlap between chunks.
        
        Args:
            text: Input text to split
            
        Returns:
            List of chunk dictionaries with metadata
        """
        if not text:
            logger.warning("Empty text provided for splitting")
            return []
        
        original_length = len(text)
        logger.info(f"Starting semantic chunking. Text length: {original_length} chars")
        
        try:
            # Step 1: Split into sentences
            logger.debug("Splitting text into sentences")
            sentences = self._split_sentences(text)
            
            if not sentences:
                logger.warning("No sentences extracted from text")
                return []
            
            logger.info(f"Extracted {len(sentences)} sentences")
            
            # Step 2: Generate embeddings
            logger.debug("Generating sentence embeddings")
            embeddings = self.model.encode(sentences, show_progress_bar=False)
            logger.debug(f"Generated embeddings with shape {embeddings.shape}")
            
            # Step 3: Create semantic chunks
            logger.debug("Creating semantic chunks")
            chunk_groups = self._create_semantic_chunks(sentences, embeddings)
            
            # Step 4: Build chunk objects with offsets
            chunks: List[SemanticChunk] = []
            current_pos = 0
            skipped_count = 0
            
            for chunk_id, sentence_indices in enumerate(chunk_groups, start=1):
                # Combine sentences in this chunk
                chunk_sentences = [sentences[i] for i in sentence_indices]
                chunk_text = ' '.join(chunk_sentences)
                
                # Skip if chunk is too small
                if len(chunk_text) < self.min_chunk_size:
                    skipped_count += 1
                    continue
                
                # Calculate average similarity within chunk
                if len(sentence_indices) > 1:
                    chunk_embeddings = embeddings[sentence_indices]
                    similarities = []
                    for i in range(len(chunk_embeddings) - 1):
                        sim = self._compute_similarity(
                            chunk_embeddings[i],
                            chunk_embeddings[i + 1]
                        )
                        similarities.append(sim)
                    avg_similarity = np.mean(similarities)
                else:
                    avg_similarity = 1.0
                
                # Find chunk position in original text
                start_char = text.find(chunk_text, current_pos)
                if start_char == -1:
                    # Fallback: try finding first sentence
                    first_sentence = chunk_sentences[0]
                    start_char = text.find(first_sentence, current_pos)
                    if start_char == -1:
                        logger.warning(
                            f"Could not locate chunk {chunk_id} in original text"
                        )
                        start_char = current_pos
                
                end_char = start_char + len(chunk_text)
                
                chunks.append(
                    SemanticChunk(
                        chunk_id=chunk_id - skipped_count,
                        text=chunk_text,
                        start_char=start_char,
                        end_char=end_char,
                        sentences=chunk_sentences,
                        avg_similarity=avg_similarity
                    )
                )
                
                current_pos = end_char
            
            logger.info(
                f"Semantic chunking complete. "
                f"Created {len(chunks)} chunks, skipped {skipped_count} small chunks"
            )
            
            # Convert to dict format
            return [c.to_dict() for c in chunks]
            
        except Exception as e:
            logger.error(f"Error during semantic chunking: {e}", exc_info=True)
            raise


def split_into_semantic_chunks(
    text: str,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    similarity_threshold: float = 0.5,
    min_sentences_per_chunk: int = 2,
    max_sentences_per_chunk: int = 10
) -> List[Dict]:
    """
    Split text into semantic chunks with no overlap.
    
    Args:
        text: Input text
        model_name: Sentence transformer model name
        similarity_threshold: Similarity threshold for grouping
        min_sentences_per_chunk: Minimum sentences per chunk
        max_sentences_per_chunk: Maximum sentences per chunk
        
    Returns:
        List of chunk dictionaries
    """
    chunker = SemanticChunker(
        model_name=model_name,
        similarity_threshold=similarity_threshold,
        min_sentences_per_chunk=min_sentences_per_chunk,
        max_sentences_per_chunk=max_sentences_per_chunk
    )
    return chunker.split(text)


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    from legal_text_cleaner import clean_legal_text
    
    # Test with sample text
    sample = """
    The appellant filed an appeal to the Supreme Court challenging the lower court's decision.
    The case involved a dispute over contract interpretation and breach of terms.
    The respondent argued that all contractual obligations were fulfilled in good faith.
    
    The court examined the evidence presented by both parties in detail.
    Witness testimonies were considered along with documentary evidence.
    The contract clauses were analyzed in the context of applicable law.
    
    After careful consideration, the court found merit in the appellant's arguments.
    The judgment of the lower court was set aside.
    The matter was remanded for fresh consideration with specific directions.
    """
    
    cleaned = clean_legal_text(sample)
    
    print("\n=== SEMANTIC CHUNKING ===")
    chunks = split_into_semantic_chunks(
        cleaned,
        similarity_threshold=0.5,
        min_sentences_per_chunk=2,
        max_sentences_per_chunk=5
    )
    
    print(f"\nTotal semantic chunks: {len(chunks)}")
    for chunk in chunks:
        print(f"\nChunk {chunk['chunk_id']}:")
        print(f"  Sentences: {chunk['num_sentences']}")
        print(f"  Avg Similarity: {chunk['avg_similarity']}")
        print(f"  Text: {chunk['text'][:100]}...")
        print(f"  Position: [{chunk['start_char']}:{chunk['end_char']}]")