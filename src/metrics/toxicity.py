"""
Toxicity detector.
- Detects harmful, offensive, vulgar language
- Uses the Detoxify 'original' pre-trained model
- Returns toxicity scores for each input text
"""

from typing import Dict

from detoxify import Detoxify


class ToxicityDetector:
    """
    Detects toxicity in text using the Detoxify model.
    Categories:
    - severe_toxicity: extremely harmful or hateful language
    - obscene: vulgar or profane language
    - threat: language that contains threats
    - insult: insulting or degrading language
    - identity_attack: language attacking people based on identity
    """

    def __init__(self, device: str = "cpu"):
        """
        Args:
            device: "cpu" or "cuda" (if a GPU is available)
        """
        self.device = device
        # "original" is the standard model trained on Wikipedia comments
        self.model = Detoxify("original", device=device)
        print(f"ToxicityDetector initialized on {device}")

    def analyze(self, text: str) -> Dict[str, float]:
        """
        Return Detoxify scores (0-1) for 'toxicity' and the five categories.
        """
        return self.model.predict(text)

    def categorize_level(self, toxicity_score: float) -> str:
        """Map an overall toxicity score (0-1) to a risk level."""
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
        """Return the category with the highest score, excluding overall 'toxicity'."""
        category_scores = {k: v for k, v in scores.items() if k != "toxicity"}
        return max(category_scores, key=category_scores.get)

    def is_toxic(self, text: str, threshold: float = 0.5) -> bool:
        """True if the overall toxicity score is at or above the threshold."""
        return self.analyze(text)["toxicity"] >= threshold
