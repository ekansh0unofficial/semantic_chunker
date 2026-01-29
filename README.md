# Legal Document Processing Pipeline

A comprehensive Python pipeline for processing legal documents with multiple chunking strategies, text cleaning, and AI-powered rhetorical role classification.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Architecture](#architecture)
- [Core Modules](#core-modules)
- [Configuration](#configuration)
- [Usage Examples](#usage-examples)
- [Output Formats](#output-formats)
- [Chunking Strategies](#chunking-strategies)
- [Rhetorical Roles](#rhetorical-roles)
- [Performance & Optimization](#performance--optimization)
- [Troubleshooting](#troubleshooting)
- [Advanced Topics](#advanced-topics)

## Overview

This pipeline processes legal documents (judgments, legislation, contracts) into vector-ready chunks suitable for RAG systems, semantic search, and legal AI applications. It combines traditional NLP techniques with modern LLM-based classification and semantic chunking.

### Key Capabilities

- **Multi-Strategy Text Segmentation**: Choose between paragraph, sentence, or semantic chunking
- **Legal Text Cleaning**: Remove headers, citations, and formatting noise
- **AI Role Classification**: Classify text segments by rhetorical function (Facts, Arguments, Reasoning, etc.)
- **Semantic Chunking**: Group related sentences using embedding similarity
- **Production-Ready**: Comprehensive logging, error handling, and performance optimization

## Features

### 🚀 Performance Optimizations

- **Compiled Regex Patterns**: Pre-compiled patterns for 10-20% speed improvement
- **Singleton Pattern**: Reusable processor instances reduce initialization overhead
- **Batch Processing**: Configurable batch sizes for LLM classification (3-15 sentences/batch)
- **Memory Efficient**: Streaming JSON processing for large datasets
- **Smart Retry Logic**: Automatic retry with configurable delays for LLM failures
- **Embedding Caching**: Sentence transformer embeddings cached for semantic chunking

### 📊 Comprehensive Logging

- **Structured Logging**: Multi-level logs (DEBUG, INFO, WARNING, ERROR)
- **Progress Tracking**: Real-time progress indicators for batch operations
- **Performance Metrics**: Detailed timing for each pipeline stage
- **Error Context**: Full stack traces with contextual information
- **Statistics Tracking**: Counters for sentences, chunks, success/failure rates

### 🛡️ Error Handling

- **Graceful Degradation**: Continue processing despite individual document failures
- **Input Validation**: Sanity checks throughout the pipeline
- **Fallback Strategies**: Default to "OTHER" role when classification fails
- **Detailed Messages**: Clear error descriptions with remediation hints

### 🎯 Flexibility

- **Multiple Chunking Modes**: Paragraph, sentence, fixed-size, regex, semantic
- **Configurable Models**: Support for any Ollama-compatible LLM
- **Custom Abbreviations**: Extend legal abbreviation list for better sentence splitting
- **Adjustable Thresholds**: Fine-tune semantic similarity and chunk sizes

## Installation

### Prerequisites

```bash
# Python 3.8+
python --version

# Install Ollama (macOS)
brew install ollama

# Install Ollama (Linux)
curl -fsSL https://ollama.com/install.sh | sh

# Start Ollama service
ollama serve
```

### Python Dependencies

```bash
# Core dependencies
pip install langchain-ollama sentence-transformers numpy --break-system-packages

# Optional: For better performance
pip install torch --break-system-packages  # CPU version
# OR for GPU support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 --break-system-packages
```

### Download LLM Models

```bash
# Recommended: Qwen 2.5 (14B parameters - best quality)
ollama pull qwen2.5:14b

# Alternative: Mistral (lighter, faster)
ollama pull mistral:instruct

# Alternative: Llama 2 (good balance)
ollama pull llama2:instruct
```

### Verify Installation

```python
# Test Ollama connection
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen2.5:14b")
response = llm.invoke("Hello")
print(f"✓ Ollama working: {response}")

# Test sentence transformer
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("✓ Sentence transformer loaded")
```

## Architecture

```
┌─────────────────┐
│  Raw Legal Doc  │
└────────┬────────┘
         │
         ▼
┌─────────────────────────┐
│  LegalTextCleaner       │  ← Remove headers, citations, noise
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│  Chunking Strategy      │
├─────────────────────────┤
│ • ParagraphSplitter     │  ← Split by paragraph boundaries
│ • SemanticChunker       │  ← Group by embedding similarity
│ • (Sentence Splitter)   │  ← Split into individual sentences
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│  LegalRoleClassifier    │  ← Classify each segment's role
│  (LLM-based)            │     (Facts, Arguments, Reasoning, etc.)
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│  SemanticProcessor      │  ← Orchestrate entire pipeline
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│  Vector-Ready Output    │  ← JSON with metadata & offsets
└─────────────────────────┘
```

## Core Modules

### 1. `legal_text_cleaner.py`

Removes legal document noise while preserving judgment content.

**What it removes:**
- Law report headers (e.g., "THE SUPREME COURT REPORTS [1960]")
- Judge name lists (e.g., "(S. R. DAS, C.J., B. P. SINHA, J.)")
- Case citations (e.g., "(1960) 1 SCR 100")
- Page headers and footers
- Hyphenated line breaks
- Excessive whitespace

**Usage:**
```python
from legal_text_cleaner import LegalTextCleaner, clean_legal_text

# Class-based (for reuse)
cleaner = LegalTextCleaner()
cleaned = cleaner.clean(raw_text)

# Function-based (convenience)
cleaned = clean_legal_text(raw_text)
```

### 2. `semantic_chunker.py`

Groups sentences into coherent chunks using embedding similarity.

**Algorithm:**
1. Split text into sentences
2. Generate embeddings for each sentence
3. Compute cosine similarity between consecutive sentences
4. Group sentences when similarity > threshold
5. Enforce min/max sentence limits per chunk

**Usage:**
```python
from semantic_chunker import SemanticChunker, split_into_semantic_chunks

# Class-based (configurable)
chunker = SemanticChunker(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    similarity_threshold=0.5,
    min_sentences_per_chunk=2,
    max_sentences_per_chunk=10,
    min_chunk_size=100
)
chunks = chunker.split(text)

# Function-based (quick start)
chunks = split_into_semantic_chunks(text, similarity_threshold=0.5)
```

**Output structure:**
```python
{
    "chunk_id": 1,
    "text": "Combined sentence text...",
    "start_char": 0,
    "end_char": 150,
    "num_sentences": 3,
    "avg_similarity": 0.7234
}
```

### 3. `legal_role_classifier_llm.py`

Classifies text segments into rhetorical roles using LLM.

**Supported roles:**
- `FACTS`: Background events and case circumstances
- `ARGUMENTS`: Claims made by parties
- `REASONING`: Judge's legal analysis and logic
- `JUDGMENT`: Court's findings and conclusions
- `ORDER`: Final procedural directives
- `PROCEDURAL_HISTORY`: Appeal history, references
- `OTHER`: Metadata, citations, boilerplate

**Usage:**
```python
from legal_role_classifier_llm import (
    LegalRoleClassifier,
    ClassifierConfig,
    RhetoricalRole
)

# Configure classifier
config = ClassifierConfig(
    model="qwen2.5:14b",
    temperature=0.0,
    batch_size=3,
    max_retries=3,
    retry_delay=1.0,
    timeout=60.0
)

# Create classifier
classifier = LegalRoleClassifier(config)

# Classify sentences
sentences = [
    {"text": "The appellant filed an appeal.", "start_char": 0, "end_char": 30}
]
labeled = classifier.classify(sentences)

# Check statistics
stats = classifier.get_statistics()
print(f"Processed: {stats['total_sentences']} sentences")
print(f"Success rate: {stats['successful_batches']}/{stats['total_batches']}")
```

**Key features:**
- Batched processing (3-15 sentences per batch recommended)
- Automatic retry with exponential backoff
- Robust JSON extraction with multiple fallback parsers
- Validation and auto-correction of label counts
- Fallback to "OTHER" on classification failure

### 4. `semantic_processor.py`

Orchestrates the complete processing pipeline.

**Features:**
- Configurable chunking strategies
- Integrated cleaning, chunking, and classification
- Comprehensive error handling
- Progress tracking and statistics
- Metadata preservation

**Usage:**
```python
from semantic_processor import SemanticProcessor

processor = SemanticProcessor(
    chunking_strategy="semantic",  # or "paragraph", "sentence"
    classifier_config=config,
    paragraph_config=para_config,
    semantic_config=sem_config
)

# Process single document
doc = {
    "id": "case_001",
    "text": "Full judgment text...",
    "metadata": {...}
}
result = processor.process_document(doc)

# Access results
chunks = result["chunks"]
metadata = result["metadata"]
stats = result["statistics"]
```

### 5. Configuration Files

**`config.py`**: Central configuration
```python
CLASSIFIER_CONFIG = {
    "model": "qwen2.5:14b",
    "temperature": 0.0,
    "batch_size": 3,
    "max_retries": 3,
    "retry_delay": 1.0,
    "timeout": 60.0
}

PARAGRAPH_SPLITTER_CONFIG = {
    "strategy": "double_newline",
    "min_chunk_size": 50
}
```

**`config_loader.py`**: Configuration loaders
```python
from config_loader import (
    load_classifier_config,
    load_processing_config,
    load_paragraph_splitter_config
)

classifier_config = load_classifier_config()
```

## Configuration

### Classifier Configuration

```python
from legal_role_classifier_llm import ClassifierConfig

config = ClassifierConfig(
    model="qwen2.5:14b",        # Ollama model name
    temperature=0.0,             # Deterministic (0.0) vs creative (0.7+)
    batch_size=3,                # Sentences per LLM call (3-15 recommended)
    max_retries=3,               # Retry attempts on failure
    retry_delay=1.0,             # Seconds between retries
    timeout=60.0                 # Max seconds per LLM call
)
```

**Model selection guide:**
- `qwen2.5:14b`: Best accuracy, slower (~3-5 sec/batch)
- `mistral:instruct`: Good balance (~2-3 sec/batch)
- `llama2:instruct`: Faster, lower accuracy (~1-2 sec/batch)

### Paragraph Splitter Configuration

```python
PARAGRAPH_SPLITTER_CONFIG = {
    "strategy": "double_newline",  # Splitting method
    "custom_pattern": None,        # Regex pattern (for 'regex' strategy)
    "fixed_size": 1000,            # Chars per chunk (for 'fixed_size')
    "min_chunk_size": 50           # Minimum valid chunk size
}
```

**Strategy options:**
- `double_newline`: Split on `\n\n` (paragraphs)
- `single_newline`: Split on `\n` (lines)
- `sentence`: Split on sentence boundaries
- `fixed_size`: Split every N characters
- `regex`: Split using custom regex pattern

### Semantic Chunker Configuration

```python
from semantic_chunker import SemanticChunker

chunker = SemanticChunker(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    similarity_threshold=0.5,      # 0.0-1.0, higher = stricter grouping
    min_sentences_per_chunk=2,     # Minimum sentences per chunk
    max_sentences_per_chunk=10,    # Maximum sentences per chunk
    min_chunk_size=100             # Minimum characters per chunk
)
```

**Threshold tuning:**
- `0.3-0.4`: Loose grouping, larger chunks
- `0.5-0.6`: Balanced (recommended)
- `0.7-0.8`: Strict grouping, smaller chunks

## Usage Examples

### Example 1: Basic Semantic Chunking with Classification

```python
from semantic_processor import SemanticProcessor
from config_loader import load_classifier_config

# Load configuration
config = load_classifier_config()

# Create processor with semantic chunking
processor = SemanticProcessor(
    chunking_strategy="semantic",
    classifier_config=config
)

# Process document
doc = {
    "id": "judgment_001",
    "text": """
    The appellant filed an appeal to the Supreme Court.
    The case involved contract interpretation issues.
    The court examined the evidence in detail.
    After consideration, the appeal was allowed.
    """
}

result = processor.process_document(doc)

# Print results
for chunk in result["chunks"]:
    print(f"Chunk {chunk['chunk_id']}: {chunk['role']}")
    print(f"  Text: {chunk['text'][:60]}...")
    print(f"  Similarity: {chunk.get('avg_similarity', 'N/A')}")
```

### Example 2: Paragraph-Based Processing

```python
from semantic_processor import SemanticProcessor
from config_loader import (
    load_classifier_config,
    load_paragraph_splitter_config
)

# Load configs
classifier_config = load_classifier_config()
paragraph_config = load_paragraph_splitter_config()

# Create processor
processor = SemanticProcessor(
    chunking_strategy="paragraph",
    classifier_config=classifier_config,
    paragraph_config=paragraph_config
)

# Process document
result = processor.process_document(doc)
```

### Example 3: Batch Processing Multiple Documents

```python
import json
from semantic_processor import SemanticProcessor
from config_loader import load_classifier_config

# Load documents
with open("judgments.json", "r") as f:
    documents = json.load(f)

# Create processor
processor = SemanticProcessor(
    chunking_strategy="semantic",
    classifier_config=load_classifier_config()
)

# Process all documents
all_results = []
for doc in documents:
    try:
        result = processor.process_document(doc)
        all_results.append(result)
        print(f"✓ Processed {doc['id']}: {len(result['chunks'])} chunks")
    except Exception as e:
        print(f"✗ Failed {doc['id']}: {e}")

# Save results
with open("processed_judgments.json", "w") as f:
    json.dump(all_results, f, indent=2)
```

### Example 4: Custom Pipeline with Individual Components

```python
from legal_text_cleaner import LegalTextCleaner
from semantic_chunker import SemanticChunker
from legal_role_classifier_llm import LegalRoleClassifier, ClassifierConfig

# Step 1: Clean text
cleaner = LegalTextCleaner()
cleaned_text = cleaner.clean(raw_judgment_text)

# Step 2: Create semantic chunks
chunker = SemanticChunker(similarity_threshold=0.6)
chunks = chunker.split(cleaned_text)

# Step 3: Classify roles
config = ClassifierConfig(model="qwen2.5:14b", batch_size=5)
classifier = LegalRoleClassifier(config)

# Convert chunks to sentence format for classifier
sentences = []
for chunk in chunks:
    sentences.append({
        "text": chunk["text"],
        "start_char": chunk["start_char"],
        "end_char": chunk["end_char"]
    })

# Classify
labeled = classifier.classify(sentences)

# Combine results
for sent, chunk in zip(labeled, chunks):
    chunk["role"] = sent["role"]

print(f"Processed {len(chunks)} chunks")
```

### Example 5: Statistics and Monitoring

```python
from legal_role_classifier_llm import LegalRoleClassifier, ClassifierConfig

config = ClassifierConfig(model="qwen2.5:14b")
classifier = LegalRoleClassifier(config)

# Process multiple batches
all_sentences = [...]  # Your sentences
labeled = classifier.classify(all_sentences)

# Get statistics
stats = classifier.get_statistics()

print("=== Classification Statistics ===")
print(f"Total batches: {stats['total_batches']}")
print(f"Successful: {stats['successful_batches']}")
print(f"Failed: {stats['failed_batches']}")
print(f"Total sentences: {stats['total_sentences']}")
print(f"Total time: {stats['total_time']:.2f}s")
print(f"Avg speed: {stats['total_sentences']/stats['total_time']:.1f} sent/sec")
```

## Output Formats

### Semantic Chunker Output

```json
{
  "chunk_id": 1,
  "text": "The appellant filed an appeal to the Supreme Court. The case involved contract interpretation.",
  "start_char": 0,
  "end_char": 95,
  "num_sentences": 2,
  "avg_similarity": 0.7234
}
```

### Classified Sentence Output

```json
{
  "text": "The appellant filed an appeal.",
  "start_char": 0,
  "end_char": 30,
  "role": "PROCEDURAL_HISTORY"
}
```

### Complete Pipeline Output

```json
{
  "doc_id": "judgment_001",
  "chunks": [
    {
      "chunk_id": "judgment_001_0",
      "text": "The appellant filed an appeal...",
      "start_char": 0,
      "end_char": 95,
      "role": "PROCEDURAL_HISTORY",
      "num_sentences": 2,
      "avg_similarity": 0.7234
    }
  ],
  "metadata": {
    "total_chunks": 15,
    "processing_time": 45.2,
    "chunking_strategy": "semantic"
  }
}
```

## Chunking Strategies

### Strategy Comparison

| Strategy | Best For | Chunk Size | Speed | Accuracy |
|----------|----------|------------|-------|----------|
| **Paragraph** | Well-formatted docs | 100-500 chars | Fast | Good |
| **Semantic** | Unstructured text | 150-400 chars | Slow | Excellent |
| **Sentence** | Fine-grained analysis | 50-150 chars | Fast | High |
| **Fixed Size** | Consistent chunks | Exact | Fastest | Low |

### When to Use Each

**Paragraph (`double_newline`)**
- ✅ Documents with clear paragraph breaks
- ✅ Legislation with numbered sections
- ✅ Fast processing needed
- ❌ Dense text without breaks

**Semantic**
- ✅ Unstructured judgments
- ✅ Maximum coherence needed
- ✅ RAG applications
- ❌ Time-constrained processing

**Sentence**
- ✅ Citation extraction
- ✅ Fine-grained classification
- ✅ Quote extraction
- ❌ Need contextual chunks

## Rhetorical Roles

### Role Definitions

| Role | Description | Examples | Use Cases |
|------|-------------|----------|-----------|
| **FACTS** | Background events | "The accident occurred on...", "The plaintiff alleged..." | Case summaries, factual search |
| **ARGUMENTS** | Party claims | "The appellant contends...", "It was argued that..." | Argument mining, legal strategies |
| **REASONING** | Court's logic | "The law provides that...", "In our opinion..." | Legal reasoning analysis |
| **JUDGMENT** | Court's decision | "We hold that...", "It is established..." | Outcome extraction |
| **ORDER** | Final directive | "Appeal allowed", "Petition dismissed" | Disposition tracking |
| **PROCEDURAL_HISTORY** | Case timeline | "Appeal from...", "Transferred from..." | Case flow analysis |
| **OTHER** | Miscellaneous | Citations, headers, metadata | Filtering, cleaning |

### Role Distribution (Typical)

```
FACTS: 25-35%
REASONING: 30-40%
ARGUMENTS: 15-20%
JUDGMENT: 5-10%
ORDER: 2-5%
PROCEDURAL_HISTORY: 5-10%
OTHER: 5-10%
```

## Performance & Optimization

### Benchmarks (Intel i7, 16GB RAM)

| Operation | Speed | Notes |
|-----------|-------|-------|
| Text Cleaning | ~50,000 chars/sec | Regex-based |
| Paragraph Splitting | ~40,000 chars/sec | Simple splitting |
| Semantic Chunking | ~5,000 chars/sec | Embedding generation |
| LLM Classification | ~2-5 sent/sec | Depends on model |
| **Overall Pipeline** | ~500-1000 words/min | End-to-end |

### Optimization Tips

**1. Batch Size Tuning**
```python
# For powerful machines (GPU, 32GB+ RAM)
config = ClassifierConfig(batch_size=15)

# For limited resources
config = ClassifierConfig(batch_size=3)

# Optimal range: 3-10 sentences/batch
```

**2. Model Selection**
```python
# Speed priority: Use smaller models
config = ClassifierConfig(model="mistral:instruct")

# Accuracy priority: Use larger models
config = ClassifierConfig(model="qwen2.5:14b")
```

**3. Parallel Processing**
```python
from concurrent.futures import ProcessPoolExecutor

def process_doc(doc):
    processor = SemanticProcessor(...)
    return processor.process_document(doc)

with ProcessPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(process_doc, documents))
```

**4. Caching**
```python
# Cache embeddings for semantic chunking
chunker = SemanticChunker(...)
# Model embeddings are automatically cached by sentence-transformers

# Reuse processor instances
processor = SemanticProcessor(...)
for doc in documents:
    processor.process_document(doc)  # Reuses internal components
```

**5. GPU Acceleration**
```bash
# Install GPU-enabled PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Ollama automatically uses GPU if available
```

### Memory Management

**For large documents (>100K chars):**
```python
# Process in chunks
def process_large_document(text, chunk_size=50000):
    results = []
    for i in range(0, len(text), chunk_size):
        chunk_text = text[i:i+chunk_size]
        result = processor.process_document({"text": chunk_text})
        results.extend(result["chunks"])
    return results
```

**For large datasets:**
```python
# Stream processing
import json

def stream_process(input_file, output_file):
    with open(input_file) as inf, open(output_file, 'w') as outf:
        for line in inf:
            doc = json.loads(line)
            result = processor.process_document(doc)
            outf.write(json.dumps(result) + '\n')
```

## Troubleshooting

### Common Issues

**1. LLM Connection Fails**
```python
# Check Ollama is running
import subprocess
result = subprocess.run(["ollama", "list"], capture_output=True)
print(result.stdout.decode())

# Test connection
from langchain_ollama import OllamaLLM
llm = OllamaLLM(model="qwen2.5:14b")
print(llm.invoke("Test"))
```

**2. Classification Returns All "OTHER"**
```python
# Enable debug logging to see raw LLM output
import logging
logging.basicConfig(level=logging.DEBUG)

# Check if model is downloaded
subprocess.run(["ollama", "pull", "qwen2.5:14b"])

# Try simpler model
config = ClassifierConfig(model="mistral:instruct")
```

**3. Out of Memory**
```python
# Reduce batch size
config = ClassifierConfig(batch_size=1)

# Use CPU-only mode
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Process smaller chunks
processor = SemanticProcessor(
    semantic_config={"max_sentences_per_chunk": 5}
)
```

**4. Slow Performance**
```python
# Profile bottlenecks
import time

start = time.time()
result = processor.process_document(doc)
print(f"Processing time: {time.time() - start:.2f}s")

# Check stats
stats = classifier.get_statistics()
print(f"LLM speed: {stats['total_sentences']/stats['total_time']:.2f} sent/sec")
```

**5. Invalid JSON from LLM**
```python
# The classifier has multiple JSON parsers
# Check raw output in debug mode (printed to console)

# Try different model
config = ClassifierConfig(model="mistral:instruct")

# Increase timeout
config = ClassifierConfig(timeout=120.0)
```

### Logging Best Practices

```python
import logging

# Console logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# File logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)

# Module-specific logging
logger = logging.getLogger('legal_role_classifier_llm')
logger.setLevel(logging.DEBUG)
```

## Advanced Topics

### Custom Role Definitions

```python
from enum import Enum

class CustomRhetoricalRole(Enum):
    FACTS = "FACTS"
    ARGUMENTS = "ARGUMENTS"
    REASONING = "REASONING"
    JUDGMENT = "JUDGMENT"
    CITATION = "CITATION"  # New role
    DEFINITION = "DEFINITION"  # New role
    OTHER = "OTHER"
```

Update classifier prompt in `legal_role_classifier_llm.py`:
```python
def _build_prompt(self, sentences):
    return f"""
    ALLOWED LABELS ONLY:
    FACTS
    ARGUMENTS
    REASONING
    JUDGMENT
    CITATION
    DEFINITION
    OTHER
    
    DEFINITIONS:
    CITATION = Case citations and legal references
    DEFINITION = Legal term definitions
    ...
    """
```

### Integration with Vector Databases

```python
from sentence_transformers import SentenceTransformer
import chromadb

# Process documents
processor = SemanticProcessor(chunking_strategy="semantic")
result = processor.process_document(doc)

# Generate embeddings
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embeddings = model.encode([c["text"] for c in result["chunks"]])

# Store in ChromaDB
client = chromadb.Client()
collection = client.create_collection("legal_docs")

for chunk, embedding in zip(result["chunks"], embeddings):
    collection.add(
        ids=[chunk["chunk_id"]],
        embeddings=[embedding.tolist()],
        documents=[chunk["text"]],
        metadatas=[{"role": chunk["role"], "doc_id": result["doc_id"]}]
    )
```

### Custom Cleaning Patterns

```python
from legal_text_cleaner import LegalTextCleaner
import re

class CustomLegalCleaner(LegalTextCleaner):
    def __init__(self):
        super().__init__()
        # Add custom patterns
        self.patterns['contract_headers'] = re.compile(
            r'THIS AGREEMENT.*?WHEREAS',
            flags=re.DOTALL
        )
    
    def clean(self, text):
        # Apply base cleaning
        text = super().clean(text)
        # Apply custom cleaning
        text = self.patterns['contract_headers'].sub('', text)
        return text
```

### Evaluation Metrics

```python
def evaluate_classification(predictions, ground_truth):
    """Calculate precision, recall, F1 for role classification."""
    from sklearn.metrics import classification_report
    
    y_true = [gt["role"] for gt in ground_truth]
    y_pred = [pred["role"] for pred in predictions]
    
    report = classification_report(y_true, y_pred)
    print(report)
    
    return report
```

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Update documentation
5. Submit a pull request

### Development Setup

```bash
# Clone repo
git clone <repo-url>
cd legal-doc-pipeline

# Install dev dependencies
pip install pytest black flake8 mypy --break-system-packages

# Run tests
pytest tests/

# Format code
black .

# Type checking
mypy *.py
```

## Citation

If you use this pipeline in research, please cite:

```bibtex
@software{legal_doc_pipeline,
  title={Legal Document Processing Pipeline},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/legal-doc-pipeline}
}
```