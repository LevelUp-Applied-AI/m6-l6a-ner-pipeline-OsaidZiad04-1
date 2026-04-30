"""
Module 6 Week A — Lab: NER Pipeline

Build and compare Named Entity Recognition pipelines using spaCy
and Hugging Face on climate-related text data.

Run: python ner_pipeline.py
"""

import pandas as pd
import numpy as np
import spacy
from transformers import pipeline as hf_pipeline
import unicodedata


def load_data(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    # TODO: Load the CSV and return the DataFrame
    return pd.read_csv(filepath)


def explore_data(df):
    """Summarize basic corpus statistics.

    Args:
        df: DataFrame returned by load_data.

    Returns:
        Dictionary with keys:
          'shape': tuple (n_rows, n_cols)
          'lang_counts': dict mapping language code -> row count
          'category_counts': dict mapping category -> row count
          'text_length_stats': dict with 'mean', 'min', 'max' word counts
    """
    # TODO: Compute shape, language/category value_counts, and word-count
    #       statistics on df['text']
    text_lengths = df["text"].fillna("").astype(str).str.split().str.len()

    return {
        "shape": tuple(df.shape),
        "lang_counts": {k: int(v) for k, v in df["language"].value_counts().to_dict().items()},
        "category_counts": {
            k: int(v) for k, v in df["category"].value_counts().to_dict().items()
        },
        "text_length_stats": {
            "mean": float(text_lengths.mean()),
            "min": int(text_lengths.min()),
            "max": int(text_lengths.max()),
        },
    }


def preprocess_text(text, nlp):
    """Preprocess a single text string for NLP analysis.

    Normalize Unicode, lowercase, remove punctuation, tokenize,
    and lemmatize using the injected spaCy pipeline.

    Args:
        text: Raw text string.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        List of cleaned, lemmatized token strings.
    """
    # TODO: NFC-normalize the text, run it through nlp(), drop
    #       punctuation/whitespace tokens, return lowercased lemmas
    normalized_text = unicodedata.normalize("NFC", str(text))
    doc = nlp(normalized_text)

    cleaned_tokens = []
    for token in doc:
        if token.is_punct or token.is_space:
            continue
        lemma = token.lemma_.strip().lower()
        if lemma:
            cleaned_tokens.append(lemma)

    return cleaned_tokens


def extract_spacy_entities(df, nlp):
    """Extract named entities from English texts using spaCy NER.

    Args:
        df: DataFrame with columns id, text, language, ...
        nlp: A loaded spaCy Language object.

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # TODO: Filter df to English rows, process each text with nlp,
    #       collect entities into rows, return as a DataFrame
    rows = []
    english_df = df[df["language"].astype(str).str.lower() == "en"]

    texts = english_df["text"].fillna("").astype(str).tolist()
    text_ids = english_df["id"].tolist()

    for text_id, doc in zip(text_ids, nlp.pipe(texts)):
        for ent in doc.ents:
            rows.append(
                {
                    "text_id": text_id,
                    "entity_text": ent.text,
                    "entity_label": ent.label_,
                    "start_char": ent.start_char,
                    "end_char": ent.end_char,
                }
            )

    return pd.DataFrame(
        rows,
        columns=["text_id", "entity_text", "entity_label", "start_char", "end_char"],
    )


def extract_hf_entities(df, ner_pipeline):
    """Extract named entities from English texts using Hugging Face NER.

    Uses the injected HF pipeline (expected: dslim/bert-base-NER).

    Args:
        df: DataFrame with columns id, text, language, ...
        ner_pipeline: A loaded Hugging Face `pipeline('ner', ...)` object.

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # TODO: Filter df to English rows, run each text through
    #       ner_pipeline, merge ## subword tokens, strip B-/I- prefix
    #       from labels (IOB format), return as a DataFrame
    def split_iob(label):
        if label.startswith("B-"):
            return "B", label[2:]
        if label.startswith("I-"):
            return "I", label[2:]
        return None, label

    rows = []
    english_df = df[df["language"].astype(str).str.lower() == "en"]

    for row in english_df.itertuples(index=False):
        text = "" if pd.isna(row.text) else str(row.text)
        predictions = ner_pipeline(text)

        current_entity = None
        for pred in predictions:
            raw_label = pred.get("entity_group") or pred.get("entity") or ""
            prefix, clean_label = split_iob(raw_label)
            start = pred.get("start")
            end = pred.get("end")

            if start is None or end is None:
                continue

            if (
                current_entity is not None
                and prefix == "I"
                and clean_label == current_entity["entity_label"]
            ):
                current_entity["end_char"] = end
                current_entity["entity_text"] = text[current_entity["start_char"]:end]
                continue

            if current_entity is not None:
                rows.append(current_entity)

            current_entity = {
                "text_id": row.id,
                "entity_text": text[start:end],
                "entity_label": clean_label,
                "start_char": start,
                "end_char": end,
            }

        if current_entity is not None:
            rows.append(current_entity)

    return pd.DataFrame(
        rows,
        columns=["text_id", "entity_text", "entity_label", "start_char", "end_char"],
    )


def compare_ner_outputs(spacy_df, hf_df):
    """Compare entity extraction results from spaCy and Hugging Face.

    Args:
        spacy_df: DataFrame of spaCy entities (from extract_spacy_entities).
        hf_df: DataFrame of HF entities (from extract_hf_entities).

    Returns:
        Dictionary with keys:
          'spacy_counts': dict of entity_label -> count for spaCy
          'hf_counts': dict of entity_label -> count for HF
          'total_spacy': int total entities from spaCy
          'total_hf': int total entities from HF
          'both': set of (text_id, entity_text) tuples found by both systems
          'spacy_only': set of (text_id, entity_text) tuples found only by spaCy
          'hf_only': set of (text_id, entity_text) tuples found only by HF
    """
    # TODO: Count entities per label for each system, compute totals,
    #       and derive the three overlap sets by matching on
    #       (text_id, entity_text)
    spacy_pairs = set(zip(spacy_df["text_id"], spacy_df["entity_text"]))
    hf_pairs = set(zip(hf_df["text_id"], hf_df["entity_text"]))

    return {
        "spacy_counts": {
            k: int(v) for k, v in spacy_df["entity_label"].value_counts().to_dict().items()
        },
        "hf_counts": {
            k: int(v) for k, v in hf_df["entity_label"].value_counts().to_dict().items()
        },
        "total_spacy": int(len(spacy_df)),
        "total_hf": int(len(hf_df)),
        "both": spacy_pairs & hf_pairs,
        "spacy_only": spacy_pairs - hf_pairs,
        "hf_only": hf_pairs - spacy_pairs,
    }


def evaluate_ner(predicted_df, gold_df):
    """Evaluate NER predictions against gold-standard annotations.

    Computes entity-level precision, recall, and F1. An entity is a
    true positive if both the entity text and label match a gold entry
    for the same text_id.

    Args:
        predicted_df: DataFrame with columns text_id, entity_text,
                      entity_label.
        gold_df: DataFrame with columns text_id, entity_text,
                 entity_label.

    Returns:
        Dictionary with keys: 'precision', 'recall', 'f1' (floats 0-1).
    """
    # TODO: Match predicted entities to gold entities by text_id +
    #       entity_text + entity_label, compute precision/recall/F1
    predicted_entities = set(
        zip(
            predicted_df["text_id"],
            predicted_df["entity_text"],
            predicted_df["entity_label"],
        )
    )
    gold_entities = set(
        zip(gold_df["text_id"], gold_df["entity_text"], gold_df["entity_label"])
    )

    true_positives = len(predicted_entities & gold_entities)
    precision = true_positives / len(predicted_entities) if predicted_entities else 0.0
    recall = true_positives / len(gold_entities) if gold_entities else 0.0
    f1 = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


if __name__ == "__main__":
    # Load spaCy and HF models once, reuse across functions
    nlp = spacy.load("en_core_web_sm")
    hf_ner = hf_pipeline("ner", model="dslim/bert-base-NER")

    # Load and explore
    df = load_data()
    if df is not None:
        summary = explore_data(df)
        if summary is not None:
            print(f"Shape: {summary['shape']}")
            print(f"Languages: {summary['lang_counts']}")
            print(f"Categories: {summary['category_counts']}")
            print(f"Text length (words): {summary['text_length_stats']}")

        # Preprocess a sample to verify your function
        sample_row = df[df["language"] == "en"].iloc[0]
        sample_tokens = preprocess_text(sample_row["text"], nlp)
        if sample_tokens is not None:
            print(f"\nSample preprocessed tokens: {sample_tokens[:10]}")

        # spaCy NER across the English corpus
        spacy_entities = extract_spacy_entities(df, nlp)
        if spacy_entities is not None:
            print(f"\nspaCy entities: {len(spacy_entities)} total")

        # HF NER across the English corpus
        hf_entities = extract_hf_entities(df, hf_ner)
        if hf_entities is not None:
            print(f"HF entities: {len(hf_entities)} total")

        # Compare the two systems
        if spacy_entities is not None and hf_entities is not None:
            comparison = compare_ner_outputs(spacy_entities, hf_entities)
            if comparison is not None:
                print(f"\nBoth systems agreed on {len(comparison['both'])} entities")
                print(f"spaCy-only: {len(comparison['spacy_only'])}")
                print(f"HF-only: {len(comparison['hf_only'])}")

        # Evaluate against gold standard
        gold = pd.read_csv("data/gold_entities.csv")
        if spacy_entities is not None:
            metrics = evaluate_ner(spacy_entities, gold)
            if metrics is not None:
                print(f"\nspaCy evaluation: {metrics}")
        # طباعة تفصيل الكيانات حسب النوع
        if spacy_entities is not None and hf_entities is not None:
            print("\nspaCy Entity Types:", comparison['spacy_counts'])
            print("HF Entity Types:", comparison['hf_counts'])

        # تقييم Hugging Face
        if hf_entities is not None:
            hf_metrics = evaluate_ner(hf_entities, gold)
            if hf_metrics is not None:
                print(f"HF evaluation: {hf_metrics}")
