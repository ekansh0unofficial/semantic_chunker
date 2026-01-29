"""
Legal Role Classifier using LLM
Classifies sentences into rhetorical roles using QWENMistral via Ollama.
"""
import json
import re
import logging
import time
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum
import ast

from langchain_ollama import OllamaLLM

# Configure logger
logger = logging.getLogger(__name__)


class RhetoricalRole(Enum):
    """Enum for rhetorical roles in legal documents."""
    FACTS = "FACTS"
    ARGUMENTS = "ARGUMENTS"
    REASONING = "REASONING"
    JUDGMENT = "JUDGMENT"
    ORDER = "ORDER"
    PROCEDURAL_HISTORY = "PROCEDURAL_HISTORY"
    OTHER = "OTHER"
    
    @classmethod
    def from_string(cls, value: str) -> 'RhetoricalRole':
        """Convert string to RhetoricalRole, defaulting to OTHER."""
        try:
            return cls[value.upper()]
        except KeyError:
            logger.warning(f"Unknown role '{value}', defaulting to OTHER")
            return cls.OTHER
    
    @classmethod
    def list_labels(cls) -> List[str]:
        """Get list of all role labels."""
        return [role.value for role in cls]


@dataclass
class ClassifierConfig:
    """Configuration for the role classifier."""
    model: str = "mistral:instruct"
    temperature: float = 0.0
    batch_size: int = 5
    max_retries: int = 3
    retry_delay: float = 1.0
    timeout: float = 60.0


class LegalRoleClassifier:
    """Optimized legal role classifier with batching and error handling."""
    
    def __init__(self, config: ClassifierConfig):
        """
        Initialize the classifier.
        
        Args:
            config: Classifier configuration
        """
        self.config = config
        
        logger.info(f"Initializing LegalRoleClassifier with model: {self.config.model}")
        
        try:
            self.llm = OllamaLLM(
            model=self.config.model,
            temperature=self.config.temperature,
            stop=["}"]
            )
            logger.info("LLM initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}", exc_info=True)
            raise
        
        # Pre-compile regex for JSON extraction
        self.json_pattern = re.compile(r'\{.*\}', re.DOTALL)
        
        # Statistics tracking
        self.stats = {
            'total_batches': 0,
            'successful_batches': 0,
            'failed_batches': 0,
            'total_sentences': 0,
            'total_time': 0.0
        }
    
    def _build_prompt(self, sentences: List[str]) -> str:
        """
        Build classification prompt for a batch of sentences.
        """
        joined = "\n".join([f"{i+1}. {s}" for i, s in enumerate(sentences)])

        return f"""
You are a classification engine for legal text.

Your output must follow the rules EXACTLY.

ALLOWED LABELS ONLY:
FACTS
ARGUMENTS
REASONING
JUDGMENT
ORDER
PROCEDURAL_HISTORY
OTHER

DEFINITIONS:
FACTS = Background events of the case  
ARGUMENTS = Claims made by parties  
REASONING = Judge explaining legal principles or logic  
JUDGMENT = Court's legal findings or conclusions  
ORDER = Final procedural directive  
PROCEDURAL_HISTORY = Appeal history, tribunal references  
OTHER = Metadata, citations, noise

FORMAT CONSTRAINTS (MANDATORY):
1. Output must be valid JSON
2. Output must contain ONLY this object:
   {{"labels": ["LABEL1","LABEL2",...]}}

3. Do NOT include explanations  
4. Do NOT include markdown  
5. Do NOT include text before or after JSON  
6. Number of labels MUST equal number of sentences  
7. Use ONLY the allowed labels exactly as written

Any violation = incorrect output.

Sentences:
{joined}
"""

    
    

    def _extract_json(self, text: str) -> Optional[Dict]:
        try:
            return json.loads(text)
        except Exception:
            pass

        try:
            return ast.literal_eval(text)
        except Exception:
            pass

        match = self.json_pattern.search(text)
        if match:
            snippet = match.group()
            try:
                return json.loads(snippet)
            except Exception:
                try:
                    return ast.literal_eval(snippet)
                except Exception:
                    return None

        return None

    
    def _classify_batch(self, texts: List[str]) -> List[str]:
        """
        Classify a single batch of sentences with retry logic.
        
        Args:
            texts: List of sentence texts
            
        Returns:
            List of role labels
        """
        for attempt in range(self.config.max_retries):
            try:
                logger.debug(f"Classifying batch of {len(texts)} sentences (attempt {attempt + 1})")
                
                start_time = time.time()
                prompt = self._build_prompt(texts)
                response = self.llm.invoke(prompt)
              
                if isinstance(response, dict):
                    response = response.get("response", "")
                if response.count("{") > response.count("}"):
                    response = response + "}"    
# ================= DEBUG RAW LLM OUTPUT =================
                print("\n" + "=" * 80)
                print(f"RAW LLM OUTPUT (attempt {attempt + 1}):")
                print(response)
                print("=" * 80 + "\n")
# ========================================================
                parsed = self._extract_json(response)

                elapsed = time.time() - start_time
                
                logger.debug(f"LLM response received in {elapsed:.2f}s")
                
                parsed = self._extract_json(response)
                
                if parsed and "labels" in parsed:
                    labels = parsed["labels"]
                    
                    # Validate label count
                    if len(labels) != len(texts):
                        logger.warning(
                            f"Label count mismatch: expected {len(texts)}, got {len(labels)}"
                        )
                        # Pad or truncate to match
                        if len(labels) < len(texts):
                            labels.extend(["OTHER"] * (len(texts) - len(labels)))
                        else:
                            labels = labels[:len(texts)]
                    
                    # Validate each label
                    validated_labels = [
                        RhetoricalRole.from_string(label).value
                        for label in labels
                    ]
                    
                    logger.debug(f"Batch classified successfully in {elapsed:.2f}s")
                    return validated_labels
                else:
                    logger.warning(f"Invalid response format from LLM (attempt {attempt + 1})")
                    
            except Exception as e:
                logger.warning(
                    f"Error classifying batch (attempt {attempt + 1}/{self.config.max_retries}): {e}"
                )
                
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay)
                else:
                    logger.error(f"Failed to classify batch after {self.config.max_retries} attempts")
        
        # Fallback: return OTHER for all sentences
        logger.warning(f"Returning fallback labels (OTHER) for batch of {len(texts)} sentences")
        return ["OTHER"] * len(texts)
    
    def classify(self, sentences: List[Dict]) -> List[Dict]:
        """
        Classify rhetorical roles for all sentences.
        
        Args:
            sentences: List of sentence dictionaries
            
        Returns:
            Sentences with added 'role' field
        """
        if not sentences:
            logger.warning("Empty sentence list provided")
            return []
        
        total_sentences = len(sentences)
        batch_size = self.config.batch_size
        num_batches = (total_sentences + batch_size - 1) // batch_size
        
        logger.info(
            f"Starting classification of {total_sentences} sentences "
            f"in {num_batches} batches (batch_size={batch_size})"
        )
        
        start_time = time.time()
        
        try:
            for i in range(0, total_sentences, batch_size):
                batch_num = (i // batch_size) + 1
                batch = sentences[i:i + batch_size]
                texts = [s["text"] for s in batch]
                
                logger.info(f"Processing batch {batch_num}/{num_batches} ({len(batch)} sentences)")
                
                labels = self._classify_batch(texts)
                
                # Assign labels to sentences
                for sentence, role in zip(batch, labels):
                    sentence["role"] = role
                
                self.stats['total_batches'] += 1
                self.stats['successful_batches'] += 1
                self.stats['total_sentences'] += len(batch)
            
            elapsed = time.time() - start_time
            self.stats['total_time'] += elapsed
            
            logger.info(
                f"Classification complete. "
                f"Processed {total_sentences} sentences in {elapsed:.2f}s "
                f"({total_sentences/elapsed:.1f} sentences/sec)"
            )
            
            return sentences
            
        except Exception as e:
            logger.error(f"Error during classification: {e}", exc_info=True)
            raise
    
    def get_statistics(self) -> Dict:
        """Get classification statistics."""
        return self.stats.copy()


# Backward compatibility
_classifier_instance: Optional[LegalRoleClassifier] = None


def assign_roles_llm(sentences: List[Dict], batch_size: int = 5) -> List[Dict]:
    """
    Assign rhetorical roles to sentences using LLM.
    
    Args:
        sentences: List of sentence dictionaries
        batch_size: Number of sentences per batch
        
    Returns:
        Sentences with added 'role' field
    """
    global _classifier_instance
    if _classifier_instance is None:
        config = ClassifierConfig(batch_size=batch_size)
        _classifier_instance = LegalRoleClassifier(config)
    elif _classifier_instance.config.batch_size != batch_size:
        # Update batch size if different
        _classifier_instance.config.batch_size = batch_size
    
    return _classifier_instance.classify(sentences)


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    from depreciated.sentence_splitter import split_into_sentences_with_offsets
    from legal_text_cleaner import clean_legal_text
    
    # Test with sample data
    sample_text = """
    The appellant filed an appeal. The court considered the evidence presented.
    It was held that the contract was valid. The judgment is hereby delivered.
    The parties are ordered to comply with the terms.
    """
    
    cleaned = clean_legal_text(sample_text)
    sentences = split_into_sentences_with_offsets(cleaned)
    
    print(f"\nClassifying {len(sentences)} sentences...")
    labeled = assign_roles_llm(sentences, batch_size=5)
    
    print("\nClassification Results:")
    for sent in labeled:
        print(f"\nRole: {sent['role']}")
        print(f"Text: {sent['text'][:80]}...")
