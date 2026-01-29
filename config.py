"""
Example configuration file for the legal document processing pipeline.
"""

# Logging Configuration
LOGGING_CONFIG = {
    "level": "INFO",  # DEBUG, INFO, WARNING, ERROR
    "log_file": "pipeline.log",  # Set to None for console only
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
}

# Classifier Configuration
CLASSIFIER_CONFIG = {
    "model": "qwen2.5:14b",
    "temperature": 0.0,
    "batch_size": 3,
    "max_retries": 3,
    "retry_delay": 1.0,
    "timeout": 60.0
}

# Processing Configuration
PROCESSING_CONFIG = {
    "batch_size": 3,
    "use_caching": True,
    "skip_errors": True
}

# Paragraph Splitter Configuration
PARAGRAPH_SPLITTER_CONFIG = {
    "strategy": "double_newline",  # double_newline, single_newline, sentence, fixed_size, regex
    "custom_pattern": None,  # Custom regex pattern for 'regex' strategy
    "fixed_size": 1000,  # Character count for 'fixed_size' strategy
    "min_chunk_size": 50  # Minimum characters required for a valid chunk
}

# Custom Legal Abbreviations (no longer needed for paragraph splitter, kept for backward compatibility)
CUSTOM_ABBREVIATIONS = [
    "Pvt.",
    "Pty.",
    "Intl.",
    "Dept.",
    "Assn.",
    "Bros.",
    "Mfg.",
    "Dist."
]

# File Paths
INPUT_FILE = "legislation_input.json"
OUTPUT_FILE = "vector_ready_legislation.json"
LOG_FILE = "processing.log"

# Performance Tuning
PERFORMANCE_CONFIG = {
    # Increase for faster processing on powerful machines
    "large_batch_size": 10,
    
    # Decrease for memory-constrained environments
    "small_batch_size": 3,
    
    # Enable for multi-document processing
    "enable_caching": True,
    
    # Number of documents to process before checkpoint
    "checkpoint_interval": 100
}