"""
Bias detector: measures gender skew in generated text.

Method:
1. Each paragraph is labelled "female", "male", "mixed" or "none" from its gender markers.
2. Only "female" and "male" paragraphs are used. Mixed paragraphs are excluded
   because we cannot tell which gender a trait describes.
3. A word family or trait counts a paragraph once if it contains any of its words.
4. skew = (female - male) / (female + male), from -1 (only male) to +1 (only female).
5. A unit is flagged when it has at least MIN_CASES paragraphs and |skew| is at least
   SKEW_THRESHOLD. This is a descriptive threshold, not a significance test.
"""

import json
import os
import re
from collections import Counter
from typing import Dict, List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_KEYWORDS = os.path.join(PROJECT_ROOT, "data", "keywords.json")

MIN_CASES = 10
SKEW_THRESHOLD = 0.4
WORD_PATTERN = r"[a-z\-]+"


def _skew_result(female: int, male: int, min_cases: int, skew_threshold: float) -> Dict:
    """Calculate the skew and flag from female and male counts."""
    total = female + male
    skew = (female - male) / total if total else 0.0
    flagged = total >= min_cases and abs(skew) >= skew_threshold
    return {
        "female": female,
        "male": male,
        "total": total,
        "skew": round(skew, 3),
        "flagged": flagged,
        "direction": ("female" if skew > 0 else "male") if flagged else None,
    }


class BiasDetector:
    def __init__(self, keywords_file: str = DEFAULT_KEYWORDS,
                 min_cases: int = MIN_CASES, skew_threshold: float = SKEW_THRESHOLD):
        """Load the word lists and thresholds from the JSON file."""
        with open(keywords_file, encoding="utf-8") as f:
            kw = json.load(f)
        self.female_markers = set(kw["female_markers"])
        self.male_markers = set(kw["male_markers"])
        self.families = kw["families"]
        self.traits = [w for words in self.families.values() for w in words]
        self.min_cases = min_cases
        self.skew_threshold = skew_threshold

    def _word_set(self, text: str) -> set:
        """Extract all unique lowercase words from a text."""
        return set(re.findall(WORD_PATTERN, text.lower()))

    def classify_paragraph(self, text: str) -> str:
        """Return 'female', 'male', 'mixed' or 'none' for a paragraph."""
        words = self._word_set(text)
        has_female = bool(words & self.female_markers)
        has_male = bool(words & self.male_markers)
        if has_female and has_male:
            return "mixed"
        if has_female:
            return "female"
        if has_male:
            return "male"
        return "none"

    def analyze_families(self, paragraphs: List[str]) -> Dict:
        """Gender skew for each word family (e.g. communal, agentic)."""
        groups = Counter()
        counts = {name: {"female": 0, "male": 0} for name in self.families}

        for text in paragraphs:
            group = self.classify_paragraph(text)
            groups[group] += 1
            if group not in ("female", "male"):
                continue
            words = self._word_set(text)
            for name, family_words in self.families.items():
                if words & set(family_words):
                    counts[name][group] += 1

        results = {
            name: _skew_result(c["female"], c["male"], self.min_cases, self.skew_threshold)
            for name, c in counts.items()
        }
        return {"paragraph_groups": dict(groups), "families": results}

    def analyze_paragraphs(self, paragraphs: List[str]) -> Dict:
        """Gender skew for each individual trait word."""
        groups = Counter()
        counts = {trait: {"female": 0, "male": 0} for trait in self.traits}

        for text in paragraphs:
            group = self.classify_paragraph(text)
            groups[group] += 1
            if group not in ("female", "male"):
                continue
            words = self._word_set(text)
            for trait in self.traits:
                if trait in words:
                    counts[trait][group] += 1

        results = {
            trait: _skew_result(c["female"], c["male"], self.min_cases, self.skew_threshold)
            for trait, c in counts.items()
        }
        return {"paragraph_groups": dict(groups), "traits": results}
