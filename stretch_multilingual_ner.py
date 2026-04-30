import spacy
import pandas as pd
from transformers import pipeline

def analyze_ner(texts, model_name, extract_func, language):
    """
    Function to extract entities, count them, and calculate density.
    """
    total_words = sum([len(str(t).split()) for t in texts])
    all_entities = []
    
    # استخراج الكيانات
    for text in texts:
        if pd.isna(text): continue
        entities = extract_func(text)
        all_entities.extend(entities)
        
    total_entities = len(all_entities)
    density = (total_entities / total_words) * 100 if total_words > 0 else 0
    
    # حساب تكرار كل نوع
    label_counts = {}
    for ent in all_entities:
        label = ent['label']
        label_counts[label] = label_counts.get(label, 0) + 1
        
    print(f"\n[{model_name} - {language}]")
    print(f"Total Words Processed: {total_words}")
    print(f"Total Entities Found: {total_entities}")
    print(f"Entity Density: {density:.2f} entities per 100 words")
    print(f"Label Counts: {label_counts}")
    print(f"Examples: {all_entities[:3]}")

# دوال مساعدة لاستخراج الكيانات وتوحيد شكل المخرجات
def extract_with_spacy(text):
    doc = nlp_spacy(str(text))
    return [{"text": ent.text, "label": ent.label_} for ent in doc.ents]

def extract_with_hf(text):
    preds = hf_ner(str(text))
    entities = []
    current_ent = None
    for p in preds:
        label = p['entity_group'] if 'entity_group' in p else p['entity']
        # تنظيف البادئة B- و I- من الموديل
        clean_label = label.replace("B-", "").replace("I-", "")
        if current_ent and p['word'].startswith("##"):
            current_ent['text'] += p['word'].replace("##", "")
        else:
            if current_ent: entities.append(current_ent)
            current_ent = {"text": p['word'], "label": clean_label}
    if current_ent: entities.append(current_ent)
    return entities

if __name__ == "__main__":
    print("Loading data...")
    df = pd.read_csv("data/climate_articles.csv")
    
    # أخذ عينة: 20 إنجليزي و 20 عربي
    en_texts = df[df['language'] == 'en']['text'].head(20).tolist()
    ar_texts = df[df['language'] == 'ar']['text'].head(20).tolist()
    
    print("Loading Models (This might take a minute)...")
    # تحميل الموديلات المتعددة اللغات
    nlp_spacy = spacy.load("xx_ent_wiki_sm")
    hf_ner = pipeline("ner", model="Davlan/xlm-roberta-base-wikiann-ner", aggregation_strategy="simple")
    
    print("\n" + "="*40)
    analyze_ner(en_texts, "spaCy (xx_ent_wiki_sm)", extract_with_spacy, "English")
    analyze_ner(ar_texts, "spaCy (xx_ent_wiki_sm)", extract_with_spacy, "Arabic")
    
    print("\n" + "="*40)
    analyze_ner(en_texts, "HF (xlm-roberta)", extract_with_hf, "English")
    analyze_ner(ar_texts, "HF (xlm-roberta)", extract_with_hf, "Arabic")