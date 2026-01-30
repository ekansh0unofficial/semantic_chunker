from config import CLASSIFIER_CONFIG, PROCESSING_CONFIG, PARAGRAPH_SPLITTER_CONFIG
from depreciated.legal_role_classifier_llm import ClassifierConfig


def load_classifier_config() -> ClassifierConfig:
    return ClassifierConfig(
        model=CLASSIFIER_CONFIG["model"],
        temperature=CLASSIFIER_CONFIG["temperature"],
        batch_size=CLASSIFIER_CONFIG["batch_size"],
        max_retries=CLASSIFIER_CONFIG["max_retries"],
        retry_delay=CLASSIFIER_CONFIG["retry_delay"],
        timeout=CLASSIFIER_CONFIG["timeout"],
    )


def load_processing_config():
    return PROCESSING_CONFIG


def load_paragraph_splitter_config():
    return PARAGRAPH_SPLITTER_CONFIG