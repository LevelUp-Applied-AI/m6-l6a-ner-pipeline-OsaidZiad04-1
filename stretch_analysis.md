# Stretch Assignment: Multilingual NER Comparison

**Label Mapping Strategy:** 
We opted for **Option A (Keep Native Labels)**. Both multilingual models (`xx_ent_wiki_sm` and `xlm-roberta`) natively emit the exact same label schema (`PER`, `ORG`, `LOC`, `MISC`), making direct cross-model and cross-lingual comparisons straightforward without the need to map back to English-specific labels like `GPE` or `DATE`.

## 1. Comparison Tables

**Table 1: Overall Performance & Density**
| Model & Language | Total Words | Total Entities | Entity Density (per 100 words) |
| :--- | :--- | :--- | :--- |
| **spaCy** - English | 1221 | 93 | 7.62 |
| **spaCy** - Arabic | 930 | 20 | 2.15 |
| **HF (RoBERTa)** - English| 1221 | 93 | 7.62 |
| **HF (RoBERTa)** - Arabic| 930 | 64 | 6.88 |

**Table 2: Entity Types Distribution**
| Model & Language | PER | ORG | LOC | MISC |
| :--- | :--- | :--- | :--- | :--- |
| **spaCy** - English | 12 | 39 | 27 | 15 |
| **spaCy** - Arabic | 9 | 2 | 2 | 7 |
| **HF (RoBERTa)** - English| 10 | 55 | 28 | 0 |
| **HF (RoBERTa)** - Arabic| 2 | 33 | 29 | 0 |

**Table 3: Example Extraction**
| Model & Language | Example 1 | Example 2 | Example 3 |
| :--- | :--- | :--- | :--- |
| **spaCy** - English | `IPCC` (MISC) | `Sixth Assessment Report` (MISC)| `Celsius` (PER) *[Error]* |
| **spaCy** - Arabic | `وأكد التقرير` (PER) *[Error]* | `وقّع الأردن` (MISC) *[Error]* | `وأكد وزير` (PER) *[Error]* |
| **HF** - English | `Antonio Guterres` (PER) | `COP` (ORG) | `COP` (ORG) |
| **HF** - Arabic | `الهيئة الحكومية الدولية...` (ORG)| `الأردن` (LOC) | `البنك الدولي` (ORG) |

## 2. Cross-Lingual Analysis

Arabic Named Entity Recognition presents distinct challenges compared to English, primarily due to morphological complexity and the absence of casing (capital letters). In our results, the lightweight spaCy `xx_ent_wiki_sm` model struggled severely with Arabic boundaries; lacking capitalization cues, it incorrectly merged conjunctions and verbs into entity spans, labeling phrases like "وأكد التقرير" (And the report confirmed) or "وأكد وزير" (And a minister confirmed) as `PER` (Person). Conversely, the contextual depth of Hugging Face's `xlm-roberta` handled Arabic beautifully. It successfully captured long, complex multi-word expressions like "الهيئة الحكومية الدولية المعنية بتغير المناخ" (Intergovernmental Panel on Climate Change) as a single `ORG` entity, demonstrating an understanding of syntactic structure rather than relying on surface-level visual cues[cite: 3].

For bilingual NLP applications in the MENA region, these results emphasize that lightweight statistical models that work adequately for English will often fail catastrophically in Arabic[cite: 3]. Building reliable cross-lingual pipelines requires adopting deep transformer-based architectures (like RoBERTa) that can handle Arabic's rich affixation (such as attached prepositions and conjunctions) and contextual ambiguity[cite: 3]. Furthermore, engineers must expect significant density drops in basic models and prepare custom preprocessing pipelines (e.g., handling diacritics and tokenization) to ensure Arabic data is processed with the same fidelity as English.