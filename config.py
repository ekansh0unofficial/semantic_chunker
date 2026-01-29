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

# Custom Legal Abbreviations (add to default list)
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
