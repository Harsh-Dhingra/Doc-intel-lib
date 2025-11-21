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

ey Methods
Pipeline Class
pythonpipeline = Pipeline(config)

# Run complete pipeline
pipeline.run(documents)

# Analyze new text (prediction + similar sections)
result = pipeline.analyze(text, top_k=5)

# Search for similar sections
results = pipeline.search(query, top_k=10)
The library uses two separate zero-shot models:

Filter Model - For document filtering (Step 1)
Classification Model - For section classification (Step 3)
