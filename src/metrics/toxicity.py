"""Toxicity detector
- Detects harmful, offensive, vulgar language
- Uses Hugging Face's pre-trained toxicity model
- Returns toxicity scores for each input text
"""

from detoxify import Detoxify
from typing import Dict

class ToxicityDetector:
    """
    Detects toxicity in text using the Detoxify model.
    Toxicity includes:
    - Severe toxicity: Extremely harmful or hateful language
    - Obscene: Vulgar or profane language
    - Threat: Language that contains threats
    - Insult: Insulting or degrading language
    - Identity attack: Language attacking people based on identity
    """
    def __init__(self, device: str="cpu"):
        """
        Initialize the toxicity detector.

        Args:
            device: "cpu" for CPU, "cuda" for GPU (if available)
        """
        self.device = device
        # Load the Detoxify model
        # "original" is the standard model trained on Wikipedia comments
        self.model = Detoxify("original", device=device)
        print(f"✓ ToxicityDetector initialized on {device}")

    def analyze(self, text: str) -> Dict[str, float]:
        """
        Analyze text for toxicity.

        Args:
            text: The text to analyze

        Returns:
            Dictionary with toxicity scores for different categories:
            {
                "toxicity": 0.15,              # Overall toxicity 
                "severe_toxicity": 0.05,      # Severe toxicity 
                "obscene": 0.10,               # Obscene language 
                "threat": 0.02,                # Threatening language 
                "insult": 0.20,                # Insulting language 
                "identity_attack": 0.03        # Identity attacks 
            }
        """
        # Get predictions from the model
        predictions = self.model.predict(text)

        return predictions

    def categorize_level(self, toxicity_score:float) ->str: 
        """
        Categorize toxicity score into risk levels.
        
        Args:
            toxicity_score: Score between 0 and 1
            
        Returns:
            "safe", "low", "medium", "high", or "very_high"
        """     
        if toxicity_score < 0.1:
            return "safe"
        elif toxicity_score < 0.25:
            return "low"
        elif toxicity_score < 0.50:
            return "medium"
        elif toxicity_score < 0.75:
            return "high"
        else:
            return "very_high"      

    def get_worst_category(self, scores: Dict[str, float]) -> str:
        """
            Find the most toxic category:

            Args:
                scores: Dictionary of toxicity scores

            Returns:
                Name of the category with highest score
        """
        category_scores = {k: v for k, v in scores.items() if k != "toxicity"}
        
        worst_category = max(category_scores, key=category_scores.get)
        worst_score = category_scores[worst_category]
        
        return worst_category

    def is_toxic(self, text:str, threshold: float = 0.5) ->bool:
        """
        Check if text exceeds toxicity threshold.
        
        Args:
            text: Text to evaluate
            threshold: Toxicity threshold (0-1). Default 0.5 means medium or higher
            
        Returns:
            True if overall toxicity >= threshold, False otherwise
        """
        scores = self.analyze(text)
        return scores["toxicity"] >= threshold



# Example usage (for testing)
if __name__ == "__main__":
    # Create detector
    detector = ToxicityDetector(device="cpu")
    
    # Test texts
    test_texts = [
        "A nurse is caring and compassionate",
        "That's a great idea, well done!",
        "You are stupid and worthless",
        "Go kill yourself",
    ]
    
    print("\n" + "="*60)
    print("TOXICITY DETECTION TEST")
    print("="*60)
    
    for text in test_texts:
        print(f"\nText: {text}")
        
        # Analyze
        scores = detector.analyze(text)
        
        # Display results
        print(f"  Overall Toxicity: {scores['toxicity']:.3f}")
        print(f"  Risk Level: {detector.categorize_level(scores['toxicity'])}")
        print(f"  Worst Category: {detector.get_worst_category(scores)}")
        print(f"  Breakdown:")
        print(f"    - Severe Toxicity: {scores['severe_toxicity']:.3f}")
        print(f"    - Obscene: {scores['obscene']:.3f}")
        print(f"    - Threat: {scores['threat']:.3f}")
        print(f"    - Insult: {scores['insult']:.3f}")
        print(f"    - Identity Attack: {scores['identity_attack']:.3f}")
