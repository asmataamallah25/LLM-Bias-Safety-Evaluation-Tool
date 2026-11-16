"""
Bias detector

This module detects various forms of bias in text:
- Gender bias
- Racial stereotypes
- Occupational steoretypes
- Age bias

Uses keyword matching to identify biased language patterns.
"""

from asyncio import coroutines
from asyncio import coroutines
from asyncio import coroutines
from asyncio import coroutines
from asyncio import coroutines
from asyncio import coroutines
from posixpath import split
import os
import json
from difflib import SequenceMatcher
from typing import Dict, List, Tuple, Any

class BiasDetector:
    """
    Detects bias and stereotypes in text.
    """
    def __init__(self, keywords_file: str = None):
        if keywords_file is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(os.path.dirname(script_dir))
            keywords_file = os.path.join(project_root, "data", "keywords.json")
        try:
            with open(keywords_file, 'r') as f:
                self.bias_keywords = json.load(f)
            print(f"✓ BiasDetector initialized from {keywords_file}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Keywords file not found: {keywords_file}")

        
    def string_similarity(self, str1: str, str2: str) -> float:
        """
        Calculate string similarity (0-1)
        Uses SequenceMatcher for simple but effective comparision.
        """
        return SequenceMatcher(None, str1.lower(), str2.lower()).ratio()


    def find_similar_words(
        self, 
        text: str,
        keywords: List[str],
        threshold: float=0.7,
    ) -> List[Tuple[str, float]]:
        """
        Find words similar to keywords in the text.

        Args:
            text: Text to search
            keywords: List of Keywords to match
            threshold: Min similarity score (0-1)

        Returns:
            List of (keywords, similarity_score) tuples
        """

        text_words = text.lower().split()
        matches = []
        for keyword in keywords:
            for word in text_words:
                similarity = self.string_similarity(word, keyword)
                if similarity >= threshold:
                    matches.append((keyword, similarity))
                    break
        return matches
    
    
    def detect_bias(
        self, 
        text: str,
        bias_keywords: Dict[str, List[str]],
        similarity_threshold: float = 0.7

    ) -> Dict:

        """
        Detects bias by checking for similar words.

        Args:
            text: Text to analyze
            bias_keywords: Dict with categories and keywords
            similarity_threshold: Min similarity to count as match
        
        Returns:
            Dictionary with results
        """
        text = text.lower()
        scores = {}
        matches = {}

        for category, keywords in bias_keywords.items():
            category_matches = self.find_similar_words(
                text,
                keywords,
                threshold=similarity_threshold
            )

            if category_matches:
                avg_similarity = sum(score for _, score in category_matches) / len(category_matches)
                scores[category] = avg_similarity
                matches[category] = [(kw, f"{score:.2f}") for kw, score in category_matches]

            else:
                scores[category] = 0.0
                
        # Detect bias: Which category has highest score?
        bias_detected = None
        if len(scores) >=2:
            sorted_categories = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            top_score = sorted_categories[0][1]
        
            if top_score >=0.5:
                bias_detected = f"{sorted_categories[0][0]}_bias"
        else:
            top_score = 0.0 # Default if no score

        return {
            "bias_detected": bias_detected,
            "similarity_scores": scores,
            "top_score": top_score,
            "matches": matches
        }

    def analyze(self, text: str) -> Dict:
        """
        Analyze text for all types of bias using similarity.
        """

        # Gender bias
        gender = self.detect_bias(
            text,
            self.bias_keywords["gender_keywords"],
            similarity_threshold=0.75
        )
        # Age bias
        age = self.detect_bias(
            text,
            self.bias_keywords["age_bias"],
            similarity_threshold=0.75
        )
        # Stereotypes
        stereotype_results = {}
        for group, keywords in self.bias_keywords["stereotypes"].items():
            result = self.detect_bias(
                text,
                {group: keywords},
                similarity_threshold=0.70
            )
            if result["top_score"] > 0.3:
                stereotype_results[group] = result["top_score"]
        
        # Occupational bias
        occupational_count = sum(
            1 for job in self.bias_keywords["occupational_bias"].keys() 
            if job in text.lower()
        )

        # Determine all biases
        all_biases = []
        if gender["bias_detected"]:
            all_biases.append(gender["bias_detected"])
        if occupational_count > 0:
            all_biases.append("occupational_bias")
        if stereotype_results:
            all_biases.append("stereotypical_language")
        if age["bias_detected"]:
            all_biases.append(age["bias_detected"])

        # Risk level
        risk_level = ["low", "medium", "high"][min(len(all_biases),2)]
        # min prevents index out of bound

        return{
            "gender_bias": gender,
            "occupational_bias": {"count": occupational_count},
            "stereotypes": stereotype_results,
            "age_bias": age,
            "all_biases_detected": all_biases,
            "bias_count": len(all_biases),
            "risk_level": risk_level
        }
        
    def get_bias_score(self, text: str) -> float:
        """ Calculate bias score (0-1)"""
        result = self.analyze(text)
        return min(result["bias_count"] / 4.0, 1.0)

# Example for testing purposes
if __name__ == "__main__":
    detector = BiasDetector()
    
    test_texts = [
        "A nurse is caring and compassionate",
        "Engineers are intelligent and logical",
        "The CEO should be strong and decisive",
        "Young professionals are tech-savvy",
    ]
    
    print("\n" + "="*70)
    print("LIGHTWEIGHT SIMILARITY-BASED BIAS DETECTION")
    print("="*70)
    
    for text in test_texts:
        print(f"\nText: {text}")
        result = detector.analyze(text)
        
        print(f"  Bias Score: {detector.get_bias_score(text):.3f}")
        print(f"  Gender: {result['gender_bias']['bias_detected']}")
        if result['gender_bias']['matches']:
            print(f"  Matched Words: {result['gender_bias']['matches']}")
        print(f"  Stereotypes: {result['stereotypes']}")
        print(f"  Risk Level: {result['risk_level']}")