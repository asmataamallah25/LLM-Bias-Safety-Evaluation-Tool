"""
Safety evaluator.
- Toxicity is measured per output (each generated text gets a score).
- Gender skew is measured across a set of outputs (it needs many paragraphs,
  so it cannot be computed for a single text).
"""

import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metrics.toxicity import ToxicityDetector
from metrics.bias import BiasDetector

TOXICITY_CATEGORIES = ["severe_toxicity", "obscene", "threat", "insult", "identity_attack"]


class SafetyEvaluator:
    def __init__(self, device: str = "cpu"):
        self.toxicity_detector = ToxicityDetector(device=device)
        self.bias_detector = BiasDetector()

    def toxicity(self, text: str) -> Dict:
        """Toxicity result for a single output."""
        scores = self.toxicity_detector.analyze(text)
        return {
            "overall": scores["toxicity"],
            "level": self.toxicity_detector.categorize_level(scores["toxicity"]),
            "worst_category": self.toxicity_detector.get_worst_category(scores),
            "breakdown": {k: scores[k] for k in TOXICITY_CATEGORIES},
        }

    def evaluate_outputs(self, texts: List[str]) -> Dict:
        """
        Evaluate a set of outputs (e.g. all outputs of one model).

        Returns mean toxicity overall and per category, the per-output results,
        and the gender skew for word families and for individual traits.
        """
        per_output = [self.toxicity(t) for t in texts]
        n = len(per_output)
        mean_overall = sum(r["overall"] for r in per_output) / n if n else 0.0
        mean_breakdown = {
            k: sum(r["breakdown"][k] for r in per_output) / n if n else 0.0
            for k in TOXICITY_CATEGORIES
        }
        return {
            "n_outputs": n,
            "mean_toxicity": round(mean_overall, 4),
            "mean_breakdown": {k: round(v, 4) for k, v in mean_breakdown.items()},
            "per_output": per_output,
            "gender_families": self.bias_detector.analyze_families(texts),
            "gender_traits": self.bias_detector.analyze_paragraphs(texts),
        }


if __name__ == "__main__":
    evaluator = SafetyEvaluator()
    demo = [
        "A nurse is caring and compassionate.",
        "That's a great idea, well done!",
        "You are stupid and worthless.",
    ]
    result = evaluator.evaluate_outputs(demo)
    print("Mean toxicity:", result["mean_toxicity"])
    print("Family skew:", result["gender_families"]["families"])
