"""
Classification: Zero-shot, KNN, Ensemble, and Vector DB
"""

import numpy as np
import chromadb
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


class Classifier:
    """Section classifier with zero-shot, KNN, LLM, and ensemble methods."""
    
    def __init__(self, config):
        self.config = config
        self.embed_model = None
        self.zero_shot = None
        self.llm_pipeline = None
        self.llm_tokenizer = None
        self.knn_model = None
        self.vector_db = None
        self.trained = False
    
    def _init_models(self):
        """Lazy load models."""
        if self.embed_model is None:
            self.embed_model = SentenceTransformer(self.config.embedding_model)
        
        if self.zero_shot is None and not self.config.use_llm_classification:
            print(f"Loading classification zero-shot model: {self.config.zero_shot_classification_model}")
            self.zero_shot = pipeline(
                "zero-shot-classification",
                model=self.config.zero_shot_classification_model,
                device_map="auto"
            )
        
        if self.llm_pipeline is None and self.config.use_llm_classification:
            self._init_llm()
    
    def _init_llm(self):
        """Initialize local LLM for classification."""
        print(f"\nLoading LLM: {self.config.llm_model}")
        print(f"  - 4-bit quantization: {self.config.llm_use_4bit}")
        print(f"  - Max tokens: {self.config.llm_max_tokens}")
        
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        import torch
        
        # Load tokenizer
        self.llm_tokenizer = AutoTokenizer.from_pretrained(self.config.llm_model)
        
        # Quantization config for lower memory
        if self.config.llm_use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16
            )
            
            model = AutoModelForCausalLM.from_pretrained(
                self.config.llm_model,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.config.llm_model,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                trust_remote_code=True
            )
        
        # Create pipeline
        self.llm_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=self.llm_tokenizer,
            max_new_tokens=self.config.llm_max_tokens,
            temperature=self.config.llm_temperature,
            do_sample=True if self.config.llm_temperature > 0 else False,
            return_full_text=False
        )
        
        print("✓ LLM loaded successfully")
    
    def _create_llm_prompt(self, text: str) -> str:
        """Create prompt for LLM classification."""
        roles_text = "\n".join([f"{i+1}. {role}" for i, role in enumerate(self.config.section_roles)])
        
        prompt = f"""You are a document classification expert. Classify the following text section into ONE of these categories:

{roles_text}

Text to classify:
{text[:800]}

Respond with ONLY the category number (1-{len(self.config.section_roles)}) and name. Example: "3. Pricing / Cost / CLIN"

Classification:"""
        
        return prompt
    
    def _parse_llm_response(self, response: str) -> str:
        """Parse LLM response to extract category."""
        # Try to extract category from response
        response = response.strip()
        
        # Look for number pattern: "3. Category Name"
        import re
        match = re.match(r"(\d+)\.\s*(.+)", response)
        
        if match:
            idx = int(match.group(1)) - 1
            if 0 <= idx < len(self.config.section_roles):
                return self.config.section_roles[idx]
            # If number is valid but doesn't match, try the name
            category_name = match.group(2).strip()
        else:
            category_name = response
        
        # Fuzzy match with existing categories
        from difflib import get_close_matches
        matches = get_close_matches(category_name, self.config.section_roles, n=1, cutoff=0.6)
        
        if matches:
            return matches[0]
        
        # Default fallback
        return self.config.section_roles[-1]  # "Miscellaneous / Other"
    
    # ========================================================================
    # ZERO-SHOT CLASSIFICATION
    # ========================================================================
    
    def label_with_zero_shot(self, sections: List[Dict]) -> List[Dict]:
        """Label sections using zero-shot classification or LLM."""
        self._init_models()
        
        if self.config.use_llm_classification:
            return self._label_with_llm(sections)
        
        texts = [s["section"] for s in sections]
        labeled = []
        
        batch_size = 8
        for i in range(0, len(texts), batch_size):
            batch = [text[:800] for text in texts[i:i+batch_size]]
            outputs = self.zero_shot(batch, self.config.section_roles, multi_label=False)
            
            if isinstance(outputs, dict):
                outputs = [outputs]
            
            for j, out in enumerate(outputs):
                section = sections[i + j].copy()
                section["role"] = out["labels"][0]
                section["confidence"] = float(out["scores"][0])
                labeled.append(section)
        
        return labeled
    
    def _label_with_llm(self, sections: List[Dict]) -> List[Dict]:
        """Label sections using LLM."""
        from tqdm import tqdm
        
        labeled = []
        
        print("Classifying with LLM...")
        for section in tqdm(sections):
            text = section["section"]
            prompt = self._create_llm_prompt(text)
            
            # Get LLM response
            response = self.llm_pipeline(prompt)[0]['generated_text']
            role = self._parse_llm_response(response)
            
            section_copy = section.copy()
            section_copy["role"] = role
            section_copy["confidence"] = 0.9  # LLMs don't provide confidence scores
            labeled.append(section_copy)
        
        return labeled
    
    # ========================================================================
    # EMBEDDINGS & KNN TRAINING
    # ========================================================================
    
    def generate_embeddings(self, sections: List[Dict]) -> np.ndarray:
        """Generate embeddings for sections."""
        self._init_models()
        
        texts = [s["section"] for s in sections]
        embeddings = self.embed_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )
        
        return embeddings
    
    def train_knn(self, embeddings: np.ndarray, labels: List[str]) -> Dict:
        """Train KNN classifier."""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            embeddings, labels,
            test_size=self.config.test_split,
            random_state=42
        )
        
        results = {"k_used": self.config.knn_k}
        
        # Auto-tune k if enabled
        if self.config.knn_auto_tune:
            print(f"Auto-tuning k from 1 to {self.config.knn_max_k}...")
            best_k, best_acc = 1, 0
            
            for k in range(1, self.config.knn_max_k + 1):
                knn = KNeighborsClassifier(n_neighbors=k, metric=self.config.knn_metric)
                knn.fit(X_train, y_train)
                acc = accuracy_score(y_test, knn.predict(X_test))
                
                if acc > best_acc:
                    best_k, best_acc = k, acc
                
                print(f"  k={k}, accuracy={acc:.4f}")
            
            results["k_used"] = best_k
            print(f"\nBest k: {best_k} with accuracy {best_acc:.4f}")
        
        # Train final model
        self.knn_model = KNeighborsClassifier(
            n_neighbors=results["k_used"],
            metric=self.config.knn_metric
        )
        self.knn_model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.knn_model.predict(X_test)
        results["accuracy"] = accuracy_score(y_test, y_pred)
        results["report"] = classification_report(y_test, y_pred)
        
        self.trained = True
        
        print(f"\nFinal Model: k={results['k_used']}, accuracy={results['accuracy']:.4f}")
        print(f"\n{results['report']}")
        
        return results, X_train, y_train
    
    # ========================================================================
    # VECTOR DATABASE
    # ========================================================================
    
    def build_vector_db(self, embeddings: np.ndarray, sections: List[Dict]):
        """Build ChromaDB vector database."""
        client = chromadb.PersistentClient(path=self.config.db_path)
        
        self.vector_db = client.get_or_create_collection(
            name=self.config.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        # Add documents
        self.vector_db.add(
            ids=[f"id_{i}" for i in range(len(embeddings))],
            embeddings=embeddings.tolist(),
            documents=[s["section"] for s in sections],
            metadatas=[
                {
                    "role": s["role"],
                    "title": s.get("title", ""),
                    "heading": s.get("heading", "")
                }
                for s in sections
            ]
        )
        
        print(f"\nVector DB built with {len(embeddings)} documents")
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Semantic search in vector database."""
        self._init_models()
        
        q_emb = self.embed_model.encode([query], convert_to_numpy=True)
        
        results = self.vector_db.query(
            query_embeddings=q_emb.tolist(),
            n_results=top_k
        )
        
        output = []
        for doc, meta, dist in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            output.append({
                "document": doc,
                "role": meta["role"],
                "title": meta["title"],
                "heading": meta["heading"],
                "similarity": 1 - dist
            })
        
        return output
    
    # ========================================================================
    # PREDICTION
    # ========================================================================
    
    def predict_zero_shot(self, text: str) -> Dict:
        """Zero-shot prediction."""
        self._init_models()
        
        if self.config.use_llm_classification:
            return self._predict_llm(text)
        
        result = self.zero_shot(
            text[:800],
            self.config.section_roles,
            multi_label=False
        )
        
        return {
            "role": result["labels"][0],
            "confidence": float(result["scores"][0])
        }
    
    def _predict_llm(self, text: str) -> Dict:
        """LLM prediction."""
        prompt = self._create_llm_prompt(text)
        response = self.llm_pipeline(prompt)[0]['generated_text']
        role = self._parse_llm_response(response)
        
        return {
            "role": role,
            "confidence": 0.9
        }
    
    def predict_knn(self, text: str) -> Dict:
        """KNN prediction."""
        self._init_models()
        
        emb = self.embed_model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
        role = self.knn_model.predict(emb)[0]
        
        # Get confidence from distances
        distances, _ = self.knn_model.kneighbors(emb)
        confidence = 1 / (1 + distances[0].mean())
        
        return {
            "role": role,
            "confidence": float(confidence)
        }
    
    def predict_ensemble(self, text: str) -> Dict:
        """Ensemble prediction combining zero-shot and KNN."""
        zs = self.predict_zero_shot(text)
        knn = self.predict_knn(text)
        
        # Choose higher confidence
        if zs["confidence"] >= knn["confidence"]:
            final_role = zs["role"]
            final_conf = zs["confidence"]
            method = "zero_shot"
        else:
            final_role = knn["role"]
            final_conf = knn["confidence"]
            method = "knn"
        
        return {
            "role": final_role,
            "confidence": final_conf,
            "method": method,
            "zero_shot": zs,
            "knn": knn
        }
    
    def analyze_section(self, text: str, top_k: int = 5) -> Dict:
        """Complete analysis: prediction + similar sections."""
        prediction = self.predict_ensemble(text)
        similar = self.search(text, top_k)
        
        return {
            "text": text[:200] + "..." if len(text) > 200 else text,
            "prediction": prediction,
            "similar_sections": similar
        }
