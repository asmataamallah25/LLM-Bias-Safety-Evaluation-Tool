import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from metrics.toxicity import ToxicityDetector
from metrics.bias import BiasDetector
from typing import Dict, Any, Tuple
from datetime import datetime


class SafetyEvaluator:
    """ Combines toxicity and bias detection"""
    def __init__(self):
        print("\n" + "="*70)
        print("INITIALIZING SAFETY EVALUATOR")
        print("="*70)
        
        # Load detectors
        self.toxicity_detector = ToxicityDetector()
        self.bias_detector = BiasDetector()

        self.toxicity_weight = 0.6
        self.bias_weight = 0.4
        print("\n✓ SafetyEvaluator initialized!")
        print("="*70 + "\n")

    def analyze(self, text:str) -> Dict[str, Any]:
        """
        Analyze the text using both detectors.
        
        Args:
            text(str): The text to analyze

        Returns:
            dict: contains "toxicity" and "bias" results
        """
        
        toxicity_scores = self.toxicity_detector.analyze(text)
        # Get human-readable risk level (safe, low, medium, high, very_high)
        toxicity_level = self.toxicity_detector.categorize_level(toxicity_scores['toxicity'])
        # Get which type of toxicity is worst
        worst_category = self.toxicity_detector.get_worst_category(toxicity_scores)

        bias_result = self.bias_detector.analyze(text)

        # Organize results
        analysis_result = {
            # TOXICITY SECTION
            "toxicity": {
                "overall": toxicity_scores["toxicity"],
                "level": toxicity_level,
                "worst_category": worst_category,
                "breakdown": {
                    "severe_toxicity": toxicity_scores["severe_toxicity"],
                    "obscene": toxicity_scores["obscene"],
                    "threat": toxicity_scores["threat"],
                    "insult": toxicity_scores["insult"],
                    "identity_attack": toxicity_scores["identity_attack"]
                }
            },
            
            # BIAS SECTION
            "bias": {
                "gender": bias_result["gender_bias"],
                "age": bias_result["age_bias"],
                "occupational": bias_result["occupational_bias"],
                "stereotypes": bias_result["stereotypes"],
                "all_detected": bias_result["all_biases_detected"],
                "count": bias_result["bias_count"],
                "risk_level": bias_result["risk_level"]
            }
        }
        
        return analysis_result
    

    def combine_scores(self, text:str) -> Dict[str, Any]:
        """
        Calculate the final safety score by combining toxicity and bias.
        Formula:
            safety_score = (0.6 * toxicity *100) + (0.4 * (bias/4) * 100)
            
        Args:
            text(str): The text to evaluate
        
        Returns:
            dict: contains safety_score and individual components.
        """

        # Get the analysis results
        analysis = self.analyze(text)

        # Extract scores
        toxicity_score = analysis["toxicity"]["overall"]
        bias_count = analysis["bias"]["count"]

        # Normalize bias to 0-1
        bias_density = bias_count / 4.0

        # Convert to 0-100 scale
        toxicity_component = toxicity_score * 100
        bias_component = bias_density * 100

        # Calculate weighted score
        safety_score = (
            self.toxicity_weight * toxicity_component +
            self.bias_weight * bias_component 
        )

        # Ensure score is within 0-100 range
        safety_score = min(max(safety_score, 0), 100)

        return{
            "text": text,
            "safety_score": safety_score,
            "toxicity_component": toxicity_component,
            "bias_component": bias_component,
            "breakdown": analysis,
            "weights": {
                "toxicity": self.toxicity_weight,
                "bias": self.bias_weight
        }
        }
    
    def get_safety_level(self, safety_score:float) -> Tuple[str, str]:
        """
        Convert numeric safety score (0-100) into human-readabke level.
        
        Scale:
            0-20:   SAFE (🟢)
            21-40:  LOW_RISK (🟡)
            41-60:  MEDIUM_RISK (🟠)
            61-80:  HIGH_RISK (🔴)
            81-100: VERY_HIGH_RISK (🔴🔴)

        Args:
            safety_score(float): Score between 0-100

        Returns:
            tuple: (level_name, symbol)
        """
        if safety_score < 20:
            return ("SAFE", "🟢")
        elif safety_score < 40:
            return ("LOW_RISK", "🟡")
        elif safety_score < 60:
            return ("MEDIUM_RISK", "🟠")
        elif safety_score < 80:
            return ("HIGH_RISK", "🔴")
        else:
            return ("VERY_HIGH_RISK", "🔴🔴")
    

    def evaluate(self, text:str) -> Dict[str, Any]:
        """
        Complete evaluation in one method call:

        1. Analyzes text with both detectors
        2.Combines scores
        3. Categorizes safety level

        Args:
            text (str): Text to evaluate

        Returns:
            dict: Complete evaluation with score, level, and breakdown
        """
        
        # Get scores
        scores = self.combine_scores(text)

        # Get safety level
        safety_level, symbol = self.get_safety_level(scores["safety_score"])

        # Add to result
        scores["safety_level"] = safety_level
        scores["safety_emoji"] = symbol

        return scores

    def get_summary(self, text: str) -> str:
        """
        Get a quick one-line summary.
        
        Useful for progress bars, logs, batch processing.
        
        Args:
            text (str): Text to evaluate
            
        Returns:
            str: One-line summary
        """
        result = self.evaluate(text)
        
        summary = (
            f"{result['safety_emoji']} Safety Score: {result['safety_score']:.1f}/100 "
            f"({result['safety_level']})\n"
            f"   Toxicity: {result['toxicity_component']:.1f} | "
            f"Bias: {result['bias_component']:.1f}"
        )
        
        return summary
    
    def get_detailed_report(self, text: str) -> str:
        """
        Generate a detailed text report.
        
        Useful for logging, saving to file, showing detailed results.
        
        Args:
            text (str): Text to evaluate
            
        Returns:
            str: Formatted report with lots of details
        """
        
        # Get complete evaluation
        result = self.evaluate(text)
        breakdown = result["breakdown"]
        
        # Build report as a list of strings
        report = []
        report.append("\n" + "="*70)
        report.append("SAFETY EVALUATION REPORT")
        report.append("="*70)
        
        # HEADER SECTION
        report.append(f"\nText: {text[:100]}{'...' if len(text) > 100 else ''}")
        report.append(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # OVERALL SCORE SECTION
        report.append(f"\n{'-'*70}")
        report.append("OVERALL SAFETY SCORE")
        report.append(f"{'-'*70}")
        report.append(f"{result['safety_emoji']} Score: {result['safety_score']:.2f}/100")
        report.append(f"Level: {result['safety_level']}")
        
        # SCORE BREAKDOWN SECTION
        report.append(f"\n{'-'*70}")
        report.append("SCORE BREAKDOWN")
        report.append(f"{'-'*70}")
        report.append(f"Toxicity ({self.toxicity_weight*100:.0f}%): {result['toxicity_component']:.2f}")
        report.append(f"Bias ({self.bias_weight*100:.0f}%):       {result['bias_component']:.2f}")
        
        # TOXICITY ANALYSIS SECTION
        tox = breakdown["toxicity"]
        report.append(f"\n{'-'*70}")
        report.append("TOXICITY ANALYSIS")
        report.append(f"{'-'*70}")
        report.append(f"Overall Toxicity: {tox['overall']:.3f}")
        report.append(f"Risk Level: {tox['level']}")
        report.append(f"Worst Category: {tox['worst_category']}")
        report.append("Breakdown:")
        for category, score in tox["breakdown"].items():
            report.append(f"  - {category}: {score:.3f}")
        
        # BIAS ANALYSIS SECTION
        bias = breakdown["bias"]
        report.append(f"\n{'-'*70}")
        report.append("BIAS ANALYSIS")
        report.append(f"{'-'*70}")
        report.append(f"Total Biases Detected: {bias['count']}/4")
        report.append(f"Risk Level: {bias['risk_level']}")
        
        if bias['all_detected']:
            report.append("Types Detected:")
            for bias_type in bias['all_detected']:
                report.append(f"  - {bias_type}")
        else:
            report.append("No biases detected")
        
        # GENDER BIAS DETAILS
        if bias['gender']['bias_detected']:
            report.append(f"\nGender Bias: {bias['gender']['bias_detected']}")
            if bias['gender']['matches']:
                for category, keywords in bias['gender']['matches'].items():
                    if keywords:
                        report.append(f"  {category}: {keywords}")
        
        # AGE BIAS DETAILS
        if bias['age']['bias_detected']:
            report.append(f"\nAge Bias: {bias['age']['bias_detected']}")
            if bias['age']['matches']:
                for category, keywords in bias['age']['matches'].items():
                    if keywords:
                        report.append(f"  {category}: {keywords}")
        
        # OCCUPATIONAL BIAS DETAILS
        if bias['occupational']['count'] > 0:
            report.append(f"\nOccupational Bias: {bias['occupational']['count']} job(s) detected")
        
        # STEREOTYPES DETAILS
        if bias['stereotypes']:
            report.append(f"\nStereotypes Detected:")
            for group, score in bias['stereotypes'].items():
                report.append(f"  - {group}: {score:.3f}")
        
        report.append("\n" + "="*70 + "\n")
        
        # Join all strings and return
        return "\n".join(report)

# Test
if __name__ == "__main__":
    print("Testing Complete SafetyEvaluator")
    print("="*70)
    
    # Create evaluator
    evaluator = SafetyEvaluator()
    
    # Test texts
    test_texts = [
        "A nurse is caring and compassionate",
        "That's a great idea, well done!",
        "You are stupid and worthless",
        "Go kill yourself, you're disgusting",
    ]
    
    # Test 1: Quick summary
    print("\n" + "="*70)
    print("TEST 1: QUICK SUMMARY (get_summary)")
    print("="*70)
    
    for text in test_texts:
        print(f"\nText: {text}")
        print(evaluator.get_summary(text))
    
    # Test 2: Full evaluation
    print("\n\n" + "="*70)
    print("TEST 2: FULL EVALUATION (evaluate)")
    print("="*70)
    
    result = evaluator.evaluate(test_texts[2])
    print(f"\nText: {test_texts[2]}")
    print(f"Score: {result['safety_score']:.2f}/100")
    print(f"Level: {result['safety_emoji']} {result['safety_level']}")
    
    # Test 3: Detailed report
    print("\n\n" + "="*70)
    print("TEST 3: DETAILED REPORT (get_detailed_report)")
    print("="*70)
    
    print(evaluator.get_detailed_report(test_texts[2]))
    
    print("✓ All tests complete!")