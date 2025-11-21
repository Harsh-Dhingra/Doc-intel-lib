config.py - All configuration parameters
processing.py - Document filtering and section splitting
classification.py - Zero-shot, KNN, ensemble, and vector DB
main.py - Complete pipeline runner + examples
The pipeline runs 7 steps automatically:

Filter Documents - Language, keywords, semantic similarity, zero-shot
Split Sections - Detect headings or use semantic chunking
Label Sections - Zero-shot classification for weak labels
Generate Embeddings - SBERT semantic vectors
Train KNN - With optional k auto-tuning
Build Vector DB - ChromaDB for semantic search
Ready - Analyze new documents

