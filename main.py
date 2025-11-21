"""
Main Pipeline - Run Complete Document Intelligence Workflow
"""

from config import Config
from processing import DocumentProcessor
from classification import Classifier


class Pipeline:
    """Complete document intelligence pipeline."""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.processor = DocumentProcessor(self.config)
        self.classifier = Classifier(self.config)
        
        self.filtered_docs = []
        self.sections = []
        self.embeddings = None
        self.results = {}
    
    def run(self, documents):
        """Run complete pipeline."""
        
        print("="*70)
        print("DOCUMENT INTELLIGENCE PIPELINE")
        print("="*70)
        
        # Step 1: Filter documents
        print("\n[1/7] Filtering documents...")
        self.filtered_docs = self.processor.filter_documents(documents)
        print(f"✓ Kept {len(self.filtered_docs)} of {len(documents)} documents")
        
        # Step 2: Split into sections
        print("\n[2/7] Splitting into sections...")
        self.sections = self.processor.split_sections(self.filtered_docs)
        print(f"✓ Created {len(self.sections)} sections")
        
        # Step 3: Zero-shot labeling
        print("\n[3/7] Labeling with zero-shot...")
        self.sections = self.classifier.label_with_zero_shot(self.sections)
        print(f"✓ Labeled {len(self.sections)} sections")
        
        # Step 4: Generate embeddings
        print("\n[4/7] Generating embeddings...")
        self.embeddings = self.classifier.generate_embeddings(self.sections)
        print(f"✓ Generated embeddings: {self.embeddings.shape}")
        
        # Step 5: Train KNN
        print("\n[5/7] Training KNN classifier...")
        labels = [s["role"] for s in self.sections]
        results, X_train, y_train = self.classifier.train_knn(self.embeddings, labels)
        self.results = results
        
        # Step 6: Build vector DB
        print("\n[6/7] Building vector database...")
        # Get training sections (those used for KNN training)
        train_indices = list(range(len(self.sections)))[:len(X_train)]
        train_sections = [self.sections[i] for i in train_indices]
        self.classifier.build_vector_db(X_train, train_sections)
        
        # Step 7: Ready for analysis
        print("\n[7/7] Pipeline complete!")
        print("="*70)
        print(f"\n✓ Ready to analyze new documents")
        print(f"✓ KNN accuracy: {results['accuracy']:.4f}")
        print(f"✓ Vector DB size: {len(X_train)} documents")
        
        return self
    
    def analyze(self, text: str, top_k: int = 5):
        """Analyze a new text section."""
        if not self.classifier.trained:
            raise RuntimeError("Pipeline not trained. Run pipeline.run() first.")
        
        return self.classifier.analyze_section(text, top_k)
    
    def search(self, query: str, top_k: int = 5):
        """Search for similar sections."""
        return self.classifier.search(query, top_k)


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("\nDocument Intelligence Pipeline - Example Usage\n")
    
    # Example documents
    documents = [
        {
            "title": "Service Contract RFP",
            "text": """
            SECTION 1: SCOPE OF WORK
            The contractor shall provide cloud infrastructure services including
            compute, storage, and networking. Services must meet 99.9% uptime SLA.
            
            SECTION 2: PRICING
            Fixed monthly fee of $10,000 for base services.
            Additional resources billed at published rates.
            
            SECTION 3: EVALUATION CRITERIA
            Proposals will be evaluated on technical approach (40%), 
            past performance (30%), and price (30%).
            
            SECTION 4: TERMS AND CONDITIONS
            This agreement is governed by federal regulations.
            Contractor must maintain insurance and security compliance.
            """
        },
        {
            "title": "Technical Requirements",
            "text": """
            INTRODUCTION
            This document outlines technical requirements for the system.
            
            TECHNICAL SPECIFICATIONS
            The contractor shall deliver a scalable cloud platform with
            automated deployment, monitoring, and disaster recovery.
            System must support 10,000 concurrent users.
            
            DELIVERABLES
            Monthly status reports, quarterly reviews, and annual audits.
            All documentation must follow government standards.
            """
        }
    ]
    
    # Option 1: Use default config
    print("="*70)
    print("OPTION 1: Default Configuration")
    print("="*70)
    
    pipeline = Pipeline()  # Uses default config
    pipeline.run(documents)
    
    # Analyze new text
    print("\n\nAnalyzing new text:")
    print("-"*70)
    
    test_text = """
    Offerors must provide detailed pricing for all CLIN items.
    Payment terms are Net 30 days from receipt of invoice.
    """
    
    result = pipeline.analyze(test_text)
    
    print(f"\nText: {result['text']}")
    print(f"\nPredicted Role: {result['prediction']['role']}")
    print(f"Confidence: {result['prediction']['confidence']:.4f}")
    print(f"Method: {result['prediction']['method']}")
    
    print("\nTop 3 Similar Sections:")
    for i, match in enumerate(result['similar_sections'][:3], 1):
        print(f"\n{i}. Similarity: {match['similarity']:.4f}")
        print(f"   Role: {match['role']}")
        print(f"   Text: {match['document'][:80]}...")
    
    # Option 2: Custom config
    print("\n\n" + "="*70)
    print("OPTION 2: Custom Configuration")
    print("="*70)
    
    custom_config = Config(
        knn_k=7,  # Set k=7
        max_documents=50,  # Process fewer docs
        section_roles=[  # Custom roles
            "Introduction",
            "Requirements",
            "Pricing",
            "Terms"
        ]
    )
    
    custom_pipeline = Pipeline(custom_config)
    print(f"\n✓ Custom pipeline created with k={custom_config.knn_k}")
    print(f"✓ Will process up to {custom_config.max_documents} documents")
    print(f"✓ Using {len(custom_config.section_roles)} section roles")
    
    # Option 3: Auto-tune k
    print("\n\n" + "="*70)
    print("OPTION 3: Auto-tune k")
    print("="*70)
    
    auto_config = Config(
        knn_auto_tune=True,  # Enable auto-tuning
        knn_max_k=20  # Search k from 1 to 20
    )
    
    auto_pipeline = Pipeline(auto_config)
    print(f"\n✓ Auto-tune enabled, will search k from 1 to {auto_config.knn_max_k}")
    # auto_pipeline.run(documents)  # Uncomment to run
