"""
Document Processing: Filtering and Section Splitting
"""

import re
import numpy as np
from typing import List, Dict, Tuple
from langdetect import detect
from sentence_transformers import SentenceTransformer
from transformers import pipeline


class DocumentProcessor:
    """Filter and split documents into sections."""
    
    def __init__(self, config):
        self.config = config
        self.embed_model = None
        self.zero_shot = None
        self.anchor_embedding = None
    
    def _init_models(self):
        """Lazy load models."""
        if self.embed_model is None:
            self.embed_model = SentenceTransformer(self.config.embedding_model)
            
            # Compute anchor embedding for semantic filtering
            anchors = self.embed_model.encode(
                self.config.semantic_anchors, 
                convert_to_numpy=True
            )
            self.anchor_embedding = anchors.mean(axis=0)
        
        if self.zero_shot is None:
            print(f"Loading filter zero-shot model: {self.config.zero_shot_filter_model}")
            self.zero_shot = pipeline(
                "zero-shot-classification",
                model=self.config.zero_shot_filter_model,
                device_map="auto"
            )
    
    # ========================================================================
    # FILTERING
    # ========================================================================
    
    def filter_documents(self, documents: List[Dict]) -> List[Dict]:
        """Filter documents through multiple checks."""
        self._init_models()
        
        filtered = []
        for doc in documents:
            text = doc.get("text", "")
            title = doc.get("title", "")
            combined = f"{title}\n\n{text}".strip()
            
            if not combined:
                continue
            
            # 1. Language check
            try:
                if detect(combined) != self.config.target_language:
                    continue
            except:
                continue
            
            # 2. Keyword check
            score = self._keyword_score(combined.lower())
            if score < self.config.keyword_threshold:
                continue
            
            # 3. Semantic check
            emb = self.embed_model.encode([combined], convert_to_numpy=True)[0]
            similarity = np.dot(emb, self.anchor_embedding) / (
                np.linalg.norm(emb) * np.linalg.norm(self.anchor_embedding)
            )
            if similarity < self.config.semantic_threshold:
                continue
            
            # 4. Zero-shot check
            snippet = combined[:800]
            result = self.zero_shot(
                snippet, 
                ["legal procurement document", "not legal"],
                multi_label=False
            )
            if result["labels"][0] != "legal procurement document":
                continue
            
            filtered.append(doc)
            
            if len(filtered) >= self.config.max_documents:
                break
        
        return filtered
    
    def _keyword_score(self, text: str) -> int:
        """Compute keyword relevance score."""
        score = 0
        if any(t in text for t in self.config.core_terms):
            score += 1
        if any(t in text for t in self.config.domain_terms):
            score += 2
        return score
    
    # ========================================================================
    # SECTION SPLITTING
    # ========================================================================
    
    def split_sections(self, documents: List[Dict]) -> List[Dict]:
        """Split documents into sections."""
        all_sections = []
        
        for doc_id, doc in enumerate(documents):
            text = doc.get("text", "")
            title = doc.get("title", "Untitled")
            
            sections = self._split_by_headings(text)
            
            for section in sections:
                all_sections.append({
                    "doc_id": doc_id,
                    "title": title,
                    "heading": section["heading"],
                    "section": section["content"]
                })
        
        return all_sections
    
    def _split_by_headings(self, text: str) -> List[Dict]:
        """Split document by detected headings."""
        lines = text.split("\n")
        sections = []
        current_heading = "UNKNOWN"
        current_buffer = []
        
        for line in lines:
            clean = line.strip()
            if not clean:
                continue
            
            # Check if line is a heading
            if self._is_heading(clean):
                # Save previous section
                if current_buffer:
                    content = " ".join(current_buffer)
                    if len(content) >= self.config.min_section_length:
                        sections.append({
                            "heading": current_heading,
                            "content": content
                        })
                
                # Start new section
                current_heading = clean
                current_buffer = []
            else:
                current_buffer.append(clean)
        
        # Final section
        if current_buffer:
            content = " ".join(current_buffer)
            if len(content) >= self.config.min_section_length:
                sections.append({
                    "heading": current_heading,
                    "content": content
                })
        
        # Fallback to semantic splitting if no headings found
        if len(sections) <= 1:
            sections = self._split_by_semantics(text)
        
        return sections
    
    def _is_heading(self, line: str) -> bool:
        """Check if line matches heading patterns."""
        if len(line) < 4:
            return False
        
        for pattern in self.config.heading_patterns:
            if re.match(pattern, line):
                return True
        
        # ALL CAPS heuristic
        if line.isupper() and len(line.split()) <= 12:
            return True
        
        return False
    
    def _split_by_semantics(self, text: str) -> List[Dict]:
        """Split by semantic cues when no headings."""
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 40]
        
        sections = []
        buffer = []
        
        for para in paragraphs:
            lower = para.lower()
            
            # Check for semantic cues
            if any(cue in lower for cue in self.config.semantic_cues):
                if buffer:
                    sections.append(" ".join(buffer))
                buffer = [para]
            else:
                buffer.append(para)
        
        if buffer:
            sections.append(" ".join(buffer))
        
        return [
            {"heading": f"Section_{i}", "content": content}
            for i, content in enumerate(sections)
        ]
