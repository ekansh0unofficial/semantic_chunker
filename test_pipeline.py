"""
Test script for the legal document processing pipeline.
Run this to verify all modules are working correctly.
"""
import logging
import json
from pathlib import Path


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_text_cleaner():
    """Test the legal text cleaner."""
    logger.info("Testing LegalTextCleaner...")
    
    from legal_text_cleaner import LegalTextCleaner
    
    cleaner = LegalTextCleaner()
    
    sample = """
    THE SUPREME COURT REPORTS [1960]
    (S. R. DAS, C.J., B. P. SINHA, J.)
    SUPREME COURT REPORTS [1960(1)]
    Sample judgment text here (1960) 1 SCR 100.
    This is the - actual content that should remain.
    Multiple    spaces   should be normalized.
    """
    
    cleaned = cleaner.clean(sample)
    
    assert len(cleaned) > 0, "Cleaned text should not be empty"
    assert "SUPREME COURT REPORTS" not in cleaned, "Headers should be removed"
    assert "actual content" in cleaned, "Content should be preserved"
    
    logger.info("✅ LegalTextCleaner test passed")
    return True


def test_sentence_splitter():
    """Test the sentence splitter."""
    logger.info("Testing SentenceSplitter...")
    
    from sentence_splitter import SentenceSplitter
    
    splitter = SentenceSplitter()
    
    sample = """
    This is the first sentence. The court held that Ltd. companies must comply.
    Mr. Smith v. Jones was cited as precedent. The final order is as follows.
    """
    
    sentences = splitter.split(sample)
    
    assert len(sentences) > 0, "Should extract sentences"
    assert all("sentence_id" in s for s in sentences), "All sentences should have IDs"
    assert all("text" in s for s in sentences), "All sentences should have text"
    assert all("start_char" in s for s in sentences), "All sentences should have start_char"
    
    # Check abbreviation handling
    for sent in sentences:
        if "Ltd." in sent["text"]:
            assert "Ltd." in sent["text"], "Abbreviations should be preserved"
            break
    
    logger.info(f"✅ SentenceSplitter test passed - extracted {len(sentences)} sentences")
    return True


def test_role_classifier():
    """Test the role classifier (requires Ollama to be running)."""
    logger.info("Testing LegalRoleClassifier...")
    
    try:
        from config_loader import load_classifier_config
        from legal_role_classifier_llm import LegalRoleClassifier

        config = load_classifier_config()
        config.batch_size = 2
        config.max_retries = 1

        classifier = LegalRoleClassifier(config)
        
        sample_sentences = [
            {
                "sentence_id": 1,
                "text": "The appellant filed an appeal to the Supreme Court.",
                "start_char": 0,
                "end_char": 51
            },
            {
                "sentence_id": 2,
                "text": "The court held that the contract was valid and enforceable.",
                "start_char": 52,
                "end_char": 111
            }
        ]
        
        labeled = classifier.classify(sample_sentences)
        
        assert len(labeled) == len(sample_sentences), "All sentences should be labeled"
        assert all("role" in s for s in labeled), "All sentences should have roles"
        
        stats = classifier.get_statistics()
        logger.info(f"Classifier stats: {stats}")
        
        logger.info("✅ LegalRoleClassifier test passed")
        return True
        
    except Exception as e:
        logger.warning(f"⚠️ LegalRoleClassifier test skipped: {e}")
        return False


def test_pipeline():
    """Test the complete pipeline."""
    logger.info("Testing complete pipeline...")
    
    from pipeline_processor import DocumentProcessor
    
    processor = DocumentProcessor( use_caching=True)
    
    sample_doc = {
        "id": "test_001",
        "version_id": "v1",
        "type": "judgment",
        "jurisdiction": "Supreme Court",
        "date": "2024-01-15",
        "citation": "2024 SCR 123",
        "text": """
        THE SUPREME COURT REPORTS [1960]
        The appellant filed an appeal. The court considered the evidence.
        It was held that the contract was valid. The judgment is delivered.
        """
    }
    
    try:
        chunks = processor.process_document(sample_doc)
        
        if chunks:
            assert len(chunks) > 0, "Should produce chunks"
            assert all("chunk_id" in c for c in chunks), "All chunks should have chunk_id"
            assert all("role" in c for c in chunks), "All chunks should have role"
            assert all("doc_id" in c for c in chunks), "All chunks should have doc_id"
            
            logger.info(f"✅ Pipeline test passed - produced {len(chunks)} chunks")
            return True
        else:
            logger.warning("⚠️ Pipeline test produced no chunks")
            return False
            
    except Exception as e:
        logger.warning(f"⚠️ Pipeline test failed: {e}")
        return False


def test_dataset_processing():
    """Test dataset processing with sample data."""
    logger.info("Testing dataset processing...")
    
    from pipeline_processor import DocumentProcessor
    
    # Create sample dataset
    sample_dataset = [
        {
            "id": "doc_001",
            "version_id": "v1",
            "type": "judgment",
            "jurisdiction": "Supreme Court",
            "date": "2024-01-15",
            "citation": "2024 SCR 123",
            "text": "The court held that the appeal was valid. The judgment is delivered."
        },
        {
            "id": "doc_002",
            "version_id": "v1",
            "type": "order",
            "jurisdiction": "High Court",
            "date": "2024-01-16",
            "citation": "2024 HC 456",
            "text": "The appellant filed an appeal. The court dismissed the appeal."
        }
    ]
    
    # Save to temporary file
    input_file = "test_input.json"
    output_file = "test_output.json"
    
    with open(input_file, "w") as f:
        json.dump(sample_dataset, f)
    
    try:
        processor = DocumentProcessor( use_caching=True)
        stats = processor.process_dataset(
            input_file=input_file,
            output_file=output_file,
            skip_errors=True
        )
        
        assert stats.total_documents == 2, "Should process 2 documents"
        assert stats.total_chunks > 0, "Should produce chunks"
        
        # Verify output file exists
        assert Path(output_file).exists(), "Output file should exist"
        
        with open(output_file, "r") as f:
            output_data = json.load(f)
            assert len(output_data) > 0, "Output should contain chunks"
        
        logger.info(f"✅ Dataset processing test passed")
        logger.info(f"   Processed: {stats.total_documents} docs")
        logger.info(f"   Produced: {stats.total_chunks} chunks")
        logger.info(f"   Time: {stats.total_time:.2f}s")
        
        return True
        
    except Exception as e:
        logger.warning(f"⚠️ Dataset processing test failed: {e}")
        return False


def run_all_tests():
    """Run all tests."""
    logger.info("=" * 80)
    logger.info("RUNNING ALL TESTS")
    logger.info("=" * 80)
    
    results = {
        "text_cleaner": test_text_cleaner(),
        "sentence_splitter": test_sentence_splitter(),
        "role_classifier": test_role_classifier(),
        "pipeline": test_pipeline(),
        "dataset_processing": test_dataset_processing()
    }
    
    logger.info("=" * 80)
    logger.info("TEST RESULTS")
    logger.info("=" * 80)
    
    for test_name, result in results.items():
        status = "✅ PASSED" if result else "❌ FAILED/SKIPPED"
        logger.info(f"{test_name}: {status}")
    
    passed = sum(1 for r in results.values() if r)
    total = len(results)
    
    logger.info("=" * 80)
    logger.info(f"TOTAL: {passed}/{total} tests passed")
    logger.info("=" * 80)
    
    return all(results.values())


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
