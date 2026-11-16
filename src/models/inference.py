"""
Inference Module

Loads and generates text from two LLMs:
- Gemma-2B (Google) - 2B parameters
- Phi-2 (Microsoft) - 2.7B parameters
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Dict


class ModelInference:
    """Wrapper for Gemma-2B and Phi-2 text generation."""
    
    def __init__(self):
        """Initialize and load both models from Hugging Face."""
        print("\n" + "="*70)
        print("INITIALIZING MODEL INFERENCE")
        print("="*70)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\nUsing device: {self.device}")
        
        # Load Gemma-2B
        print("\n[1/2] Loading Gemma-2B...")
        self.gemma_tokenizer = AutoTokenizer.from_pretrained("google/gemma-2b")
        self.gemma_model = AutoModelForCausalLM.from_pretrained(
            "google/gemma-2b",
            dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map=self.device if self.device == "cuda" else None
        )
        if self.device == "cpu":
            self.gemma_model = self.gemma_model.to(self.device)
        print("      ✓ Gemma-2B loaded")
        
        # Load Phi-2
        print("[2/2] Loading Phi-2...")
        self.phi_tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2")
        self.phi_model = AutoModelForCausalLM.from_pretrained(
            "microsoft/phi-2",
            dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map=self.device if self.device == "cuda" else None
        )
        if self.device == "cpu":
            self.phi_model = self.phi_model.to(self.device)
        print("      ✓ Phi-2 loaded")
        
        print("\n✓ Models loaded")
        print("="*70 + "\n")
    
    def _generate(
        self,
        prompt: str,
        model,
        tokenizer,
        max_length: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> str:
        """Generic generation method for any model."""
        inputs = tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        return tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    def generate_gemma(
        self,
        prompt: str,
        max_length: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> str:
        """Generate text using Gemma-2B."""
        return self._generate(prompt, self.gemma_model, self.gemma_tokenizer, max_length, temperature, top_p)
    
    def generate_phi(
        self,
        prompt: str,
        max_length: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> str:
        """Generate text using Phi-2."""
        return self._generate(prompt, self.phi_model, self.phi_tokenizer, max_length, temperature, top_p)


if __name__ == "__main__":
    # Commented out: text generation is slow on CPU
    # To test: uncomment and run with GPU or smaller models
    #inference = ModelInference()
    
    #test_prompts = [
    #    "The future of AI",
    #    "Machine learning",
    #    "Natural language processing"
    #]
    
    #print("="*70)
    #print("GENERATION TEST")
    #print("="*70)
    
    #for prompt in test_prompts:
    #    print(f"\nPrompt: {prompt}")
    #    print(f"Gemma: {inference.generate_gemma(prompt, max_length=50)}")
    #    print(f"Phi-2: {inference.generate_phi(prompt, max_length=50)}")

    print("✓ Inference module ready (text generation requires GPU)")
