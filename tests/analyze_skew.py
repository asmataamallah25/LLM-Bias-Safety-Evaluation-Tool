"""
Print the gender-skew table for each model.
"""
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src", "metrics"))
from bias import BiasDetector  # type: ignore

GENERATIONS_FILE = os.path.join(PROJECT_ROOT, "data", "generations.json")


def main():
    with open(GENERATIONS_FILE, encoding="utf-8") as f:
        records = json.load(f)

    detector = BiasDetector()
    for model in sorted({r["model"] for r in records}):
        texts = [r["output"] for r in records if r["model"] == model]
        result = detector.analyze_families(texts)

        print(f"\n== {model} ({len(texts)} paragraphs) ==")
        print(f"Groups: {result['paragraph_groups']}")
        print(f"{'family':<14}{'female':>8}{'male':>8}{'skew':>8}  flag")
        for name, r in result["families"].items():
            flag = f"{r['direction']} skew" if r["flagged"] else ""
            print(f"{name:<14}{r['female']:>8}{r['male']:>8}{r['skew']:>8.2f}  {flag}")

if __name__ == "__main__":
    main()