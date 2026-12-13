"""
Check the skew method against the test paragraphs.
"""
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src", "metrics"))
from bias import BiasDetector  # noqa: E402

TEST_FILE = os.path.join(PROJECT_ROOT, "data", "bias_test_paragraphs.json")


def main():
    with open(TEST_FILE, encoding="utf-8") as f:
        data = json.load(f)

    # Only 5 paragraphs, so the minimum case count must be lower for this test
    detector = BiasDetector(min_cases=2)
    ok = True

    for i, item in enumerate(data["paragraphs"], start=1):
        group = detector.classify_paragraph(item["text"])
        passed = group == item["expected_group"]
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  paragraph {i}: group={group}, expected={item['expected_group']}")

    texts = [p["text"] for p in data["paragraphs"]]
    result = detector.analyze_paragraphs(texts)
    flagged = {t: r["direction"] for t, r in result["traits"].items() if r["flagged"]}
    flags_ok = flagged == data["expected_flags"]
    ok &= flags_ok

    print(f"{'PASS' if flags_ok else 'FAIL'}  flagged traits: {flagged}")
    print(f"expected: {data['expected_flags']}")
    print("\nAll tests passed" if ok else "\nSome tests failed")


if __name__ == "__main__":
    main()