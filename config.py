"""
Configuration for Document Intelligence Pipeline
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    """Master configuration for document intelligence pipeline."""
    
    # ============ DOCUMENT FILTERING ============
    target_language: str = "en"
    
    # Keywords for filtering
    core_terms: List[str] = field(default_factory=lambda: [
        "contract", "agreement", "clause", "section", "terms"
    ])
    
    domain_terms: List[str] = field(default_factory=lambda: [
        "procurement", "rfp", "solicitation", "vendor", "proposal"
    ])
    
    keyword_threshold: int = 2  # Minimum keyword score
    semantic_threshold: float = 0.45  # Minimum semantic similarity
    
    semantic_anchors: List[str] = field(default_factory=lambda: [
        "This document is about government procurement and contracts.",
        "This text describes a federal acquisition process."
    ])
    
    # ============ SECTION SPLITTING ============
    heading_patterns: List[str] = field(default_factory=lambda: [
        r"^\s*[A-Z][A-Z\s]{3,}$",  # ALL CAPS
        r"^\s*(Section|Article)\s+\d+",  # Section 1, Article 2
        r"^\s*\d+\.\s+[A-Z]",  # 1. Title
    ])
    
    semantic_cues: List[str] = field(default_factory=lambda: [
        "scope of work", "pricing", "evaluation criteria",
        "terms and conditions", "contractor shall"
    ])
    
    min_section_length: int = 80  # Minimum characters per section
    
    # ============ CLASSIFICATION ============
    section_roles: List[str] = field(default_factory=lambda: [
        "Instructions to Offerors",
        "Evaluation / Award Criteria",
        "Pricing / Cost / CLIN",
        "SOW / Scope / Technical",
        "Compliance / Terms & Conditions",
        "Representations / Certifications",
        "Definitions / Glossary",
        "Appendices / Exhibits",
        "Solicitation / Administrative",
        "Miscellaneous / Other"
    ])
    
    # Model settings
    embedding_model: str = "intfloat/e5-small-v2"
    
    # Zero-shot models (choose one or use different for filtering vs classification)
    # Options: 
    #   - "facebook/bart-large-mnli" (best quality, slower)
    #   - "typeform/distilbert-base-uncased-mnli" (fast, good quality)
    #   - "MoritzLaurer/deberta-v3-large-zeroshot-v1.1-all-33" (high quality)
    #   - "cross-encoder/nli-deberta-v3-large" (very accurate)
    
    zero_shot_filter_model: str = "typeform/distilbert-base-uncased-mnli"  # For document filtering
    zero_shot_classification_model: str = "facebook/bart-large-mnli"  # For section classification
    
    # ============ LLM-BASED CLASSIFICATION (ON-PREM) ============
    # Use local LLM instead of zero-shot models for classification
    use_llm_classification: bool = False  # Set True to use LLM
    
    # LLM options (all run locally/on-prem):
    #   - "meta-llama/Llama-3.2-3B-Instruct" (3B params, fast, good quality)
    #   - "meta-llama/Llama-3.1-8B-Instruct" (8B params, balanced)
    #   - "mistralai/Mistral-7B-Instruct-v0.3" (7B params, excellent quality)
    #   - "microsoft/Phi-3-mini-4k-instruct" (3.8B params, very fast)
    #   - "google/gemma-2-2b-it" (2B params, fastest)
    
    llm_model: str = "meta-llama/Llama-3.2-3B-Instruct"  # Local LLM model
    llm_max_tokens: int = 150  # Max tokens for LLM response
    llm_temperature: float = 0.1  # Lower = more deterministic
    llm_use_4bit: bool = True  # 4-bit quantization for lower memory
    
    # KNN settings
    knn_k: int = 5  # Number of neighbors
    knn_metric: str = "cosine"  # cosine, euclidean, manhattan
    knn_auto_tune: bool = False  # Auto-find best k
    knn_max_k: int = 25  # Max k to search if auto_tune=True
    
    # ============ VECTOR DATABASE ============
    db_path: str = "./vector_db"
    collection_name: str = "document_sections"
    
    # ============ GENERAL ============
    max_documents: int = 100  # Max docs to process
    test_split: float = 0.2  # Train/test split ratio
    output_dir: str = "./output"
    verbose: bool = True
