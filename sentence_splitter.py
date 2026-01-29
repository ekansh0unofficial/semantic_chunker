"""
Sentence Splitter Module
Splits legal text into sentences with character offsets, handling legal abbreviations.
"""
import re
import logging
from typing import List, Dict, Set
from dataclasses import dataclass

# Configure logger
logger = logging.getLogger(__name__)


@dataclass
class Sentence:
    """Structured sentence data."""
    sentence_id: int
    text: str
    start_char: int
    end_char: int
    
    def to_dict(self) -> Dict:
        """Convert to dictionary format."""
        return {
            "sentence_id": self.sentence_id,
            "text": self.text,
            "start_char": self.start_char,
            "end_char": self.end_char
        }


class SentenceSplitter:
    """Optimized sentence splitter for legal texts."""
    
    # Common legal abbreviations
    ABBREVIATIONS: Set[str] = {
        "Ltd.", "Co.", "v.", "No.", "Rs.", "Mr.", "Mrs.", "Dr.",
        "C.J.", "J.", "JJ.", "S.C.R.", "L.L.J.", "I.T.", "etc.",
        "Inc.", "Corp.", "vs.", "Art.", "Sec.", "Ch.", "p.", "pp.",
        "ed.", "vol.", "Hon.", "Sr.", "Jr.", "U.S.", "U.K."
    }
    
    PLACEHOLDER = "<DOT>"
    
    def __init__(self, custom_abbreviations: List[str] = None):
        """
        Initialize sentence splitter.
        
        Args:
            custom_abbreviations: Additional abbreviations to protect
        """
        self.abbreviations = self.ABBREVIATIONS.copy()
        if custom_abbreviations:
            self.abbreviations.update(custom_abbreviations)
            logger.debug(f"Added {len(custom_abbreviations)} custom abbreviations")
        
        # Pre-compile regex patterns
        self.whitespace_pattern = re.compile(r'\s+')
        self.sentence_split_pattern = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
        
        logger.debug(f"SentenceSplitter initialized with {len(self.abbreviations)} abbreviations")
    
    def _protect_abbreviations(self, text: str) -> str:
        """
        Replace periods in legal abbreviations with placeholder.
        
        Args:
            text: Input text
            
        Returns:
            Text with protected abbreviations
        """
        protected = text
        for abbr in self.abbreviations:
            if abbr in protected:
                safe = abbr.replace(".", self.PLACEHOLDER)
                protected = protected.replace(abbr, safe)
        return protected
    
    def _restore_abbreviations(self, text: str) -> str:
        """
        Restore periods in abbreviations.
        
        Args:
            text: Text with placeholders
            
        Returns:
            Text with restored periods
        """
        return text.replace(self.PLACEHOLDER, ".")
    
    def split(self, text: str) -> List[Dict]:
        """
        Split text into sentences with character offsets.
        
        Args:
            text: Input text to split
            
        Returns:
            List of sentence dictionaries with metadata
        """
        if not text:
            logger.warning("Empty text provided for splitting")
            return []
        
        original_length = len(text)
        logger.info(f"Starting sentence splitting. Text length: {original_length} chars")
        
        try:
            # Normalize whitespace
            text = self.whitespace_pattern.sub(' ', text).strip()
            
            # Protect legal abbreviations
            protected_text = self._protect_abbreviations(text)
            
            # Split sentences
            raw_sentences = self.sentence_split_pattern.split(protected_text)
            
            sentences: List[Sentence] = []
            current_pos = 0
            sentence_id = 1
            skipped_count = 0
            
            for sent in raw_sentences:
                sent = self._restore_abbreviations(sent).strip()
                if not sent:
                    skipped_count += 1
                    continue
                
                # Find sentence position in original text
                start_char = text.find(sent, current_pos)
                if start_char == -1:
                    logger.warning(
                        f"Could not locate sentence {sentence_id} in original text. "
                        f"Preview: {sent[:50]}..."
                    )
                    start_char = current_pos
                
                end_char = start_char + len(sent)
                
                sentences.append(
                    Sentence(
                        sentence_id=sentence_id,
                        text=sent,
                        start_char=start_char,
                        end_char=end_char
                    )
                )
                
                current_pos = end_char
                sentence_id += 1
            
            logger.info(
                f"Sentence splitting complete. "
                f"Extracted {len(sentences)} sentences, skipped {skipped_count} empty"
            )
            
            # Convert to dict format
            return [s.to_dict() for s in sentences]
            
        except Exception as e:
            logger.error(f"Error during sentence splitting: {e}", exc_info=True)
            raise


# Backward compatibility
_splitter_instance: 'SentenceSplitter' = None


def split_into_sentences_with_offsets(text: str) -> List[Dict]:
    """
    Split text into sentences with character offsets.
    
    Args:
        text: Input text
        
    Returns:
        List of sentence dictionaries
    """
    global _splitter_instance
    if _splitter_instance is None:
        _splitter_instance = SentenceSplitter()
    return _splitter_instance.split(text)


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    from legal_text_cleaner import clean_legal_text
    
    # Test with sample text
    sample = """
    This is the first sentence in the judgment. The court held that Ltd. companies 
    must follow regulations. Mr. Smith v. Jones was cited. The final order is as follows.
    """
    
    cleaned = clean_legal_text(sample)
    sentences = split_into_sentences_with_offsets(cleaned)
    
    print(f"\nTotal sentences: {len(sentences)}")
    for sent in sentences[:5]:
        print(f"\nSentence {sent['sentence_id']}:")
        print(f"  Text: {sent['text'][:80]}...")
        print(f"  Position: [{sent['start_char']}:{sent['end_char']}]")
