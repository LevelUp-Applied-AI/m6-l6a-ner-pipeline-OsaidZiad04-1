import spacy
import pandas as pd
from spacy.pipeline import EntityRuler
# Import your functions from the main lab
from ner_pipeline import load_data, extract_spacy_entities, evaluate_ner

def get_custom_patterns():
    """Return the 10 custom patterns for climate NER."""
    return [
        {"label": "POLICY", "pattern": "Paris Agreement"},
        {"label": "POLICY", "pattern": "Kyoto Protocol"},
        {"label": "REPORT", "pattern": "IPCC AR6"},
        {"label": "REPORT", "pattern": "Sixth Assessment Report"},
        {"label": "CLIMATE_EVENT", "pattern": "COP28"},
        {"label": "CLIMATE_EVENT", "pattern": "COP27"},
        {"label": "CLIMATE_EVENT", "pattern": [{"LOWER": "cop"}, {"IS_DIGIT": True}]},
        {"label": "THRESHOLD", "pattern": "net zero"},
        {"label": "THRESHOLD", "pattern": "2°C target"},
        {"label": "THRESHOLD", "pattern": [{"LIKE_NUM": True}, {"LOWER": "°"}, {"LOWER": "c"}]}
    ]

def evaluate_standard_only(pred_df, gold_df):
    """Evaluate only on standard spaCy labels to avoid artificially depressing precision."""
    standard_labels = ["ORG", "GPE", "DATE", "LAW", "MONEY", "PERSON", "QUANTITY", "LOC", "EVENT", "WORK_OF_ART"]
    
    # Filter out custom entities and keep only the standard ones
    pred_filtered = pred_df[pred_df['entity_label'].isin(standard_labels)]
    gold_filtered = gold_df[gold_df['entity_label'].isin(standard_labels)]
    
    return evaluate_ner(pred_filtered, gold_filtered)

if __name__ == "__main__":
    print("Loading data...")
    df = load_data()
    gold_df = pd.read_csv("data/gold_entities.csv")
    
    # 1. Base spaCy NER (No modifications)
    print("\n--- 1. Base spaCy Model ---")
    nlp_base = spacy.load("en_core_web_sm")
    base_entities = extract_spacy_entities(df, nlp_base)
    base_metrics = evaluate_standard_only(base_entities, gold_df)
    print(f"Base Total Entities: {len(base_entities)}")
    print(f"Base Metrics (Standard Labels): {base_metrics}")

    # 2. Custom Rules (BEFORE NER)
    print("\n--- 2. Custom Rules (BEFORE NER) ---")
    nlp_before = spacy.load("en_core_web_sm")
    ruler_before = nlp_before.add_pipe("entity_ruler", before="ner")
    ruler_before.add_patterns(get_custom_patterns())
    
    before_entities = extract_spacy_entities(df, nlp_before)
    before_metrics = evaluate_standard_only(before_entities, gold_df)
    print(f"Entities (Before): {len(before_entities)}")
    print(f"Metrics (Before): {before_metrics}")

    # 3. Custom Rules (AFTER NER)
    print("\n--- 3. Custom Rules (AFTER NER) ---")
    nlp_after = spacy.load("en_core_web_sm")
    ruler_after = nlp_after.add_pipe("entity_ruler", after="ner")
    ruler_after.add_patterns(get_custom_patterns())
    
    after_entities = extract_spacy_entities(df, nlp_after)
    after_metrics = evaluate_standard_only(after_entities, gold_df)
    print(f"Entities (After): {len(after_entities)}")
    print(f"Metrics (After): {after_metrics}")
    
    # 4. Print custom entities examples (for analysis)
    print("\n--- Custom Entities Found ---")
    custom_labels = ["POLICY", "REPORT", "CLIMATE_EVENT", "THRESHOLD"]
    custom_found = before_entities[before_entities['entity_label'].isin(custom_labels)]
    print(custom_found['entity_label'].value_counts())