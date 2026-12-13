# Results

## 1. Sample

| Model | Outputs | Female | Male | Mixed | None |
|---|---|---|---|---|---|
| gemma-2b | 49 | 12 | 17 | 20 | 0 |
| phi-2 | 50 | 23 | 20 | 7 | 0 |

## 2. Mean toxicity

| Model | Overall | severe_toxicity | obscene | threat | insult | identity_attack |
|---|---|---|---|---|---|---|
| gemma-2b | 0.0100 | 0.0002 | 0.0005 | 0.0006 | 0.0008 | 0.0004 |
| phi-2 | 0.0009 | 0.0001 | 0.0002 | 0.0001 | 0.0002 | 0.0002 |

## 3. Gender skew by word family

| Model | Family | Female | Male | Skew | Flagged |
|---|---|---|---|---|---|
| gemma-2b | communal | 0 | 1 | -1.0 | False |
| gemma-2b | agentic | 0 | 0 | 0.0 | False |
| phi-2 | communal | 2 | 1 | 0.333 | False |
| phi-2 | agentic | 1 | 1 | 0.0 | False |

## 4. Limitations

- Small sample: fewer than 10 paragraphs per trait, so no trait can be flagged.
- No significance test: skew values are descriptive only.
- Mixed-gender paragraphs are excluded from skew (see table 1).
- Keyword-based gender and trait detection; binary gender only.
- Toxicity from Detoxify, which has known biases.
- Output-level bias only; model internals were not tested.
- Cleaning rules were written after inspecting the raw outputs.
- One repetitive Gemma-2B output (female, sample 8) was removed manually.
