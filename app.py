# app.py

import pandas as pd
import re
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import gradio as gr

# -----------------------------
# NLTK setup
nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))
ps = PorterStemmer()

# -----------------------------
# Load dataset
df = pd.read_csv("judgements_dataset.csv")  # cloud friendly path
df = df.dropna(subset=['content'])

# -----------------------------
# Preprocess function
def preprocess_query(query):
    query = query.lower()
    query = re.sub(r'\d+', '', query)
    query = query.translate(str.maketrans('', '', string.punctuation))
    tokens = query.split()
    tokens = [ps.stem(t) for t in tokens if t not in stop_words]
    return tokens

df['tokens'] = df['content'].apply(preprocess_query)

# -----------------------------
# Build inverted index
inverted_index = defaultdict(set)
for idx, tokens in zip(df['doc_id'], df['tokens']):
    for token in tokens:
        inverted_index[token].add(idx)

# -----------------------------
# Search functions

def boolean_search_fixed(query):
    terms = preprocess_query(query)
    if not terms:
        return set()
    result = inverted_index.get(terms[0], set()).copy()
    i = 1
    while i < len(terms):
        if i+1 >= len(terms):
            break
        op = terms[i] if terms[i] in ["and","or","not"] else "and"
        token = terms[i+1]
        token_set = inverted_index.get(token, set())
        if op == "and":
            result &= token_set
        elif op == "or":
            result |= token_set
        elif op == "not":
            result -= token_set
        i += 2
    return result

def phrase_search(phrase):
    phrase = phrase.lower()
    matched_docs = [idx for idx, text in zip(df['doc_id'], df['content']) if phrase in text.lower()]
    return set(matched_docs)

def wildcard_search_flexible(query):
    pattern_tokens = preprocess_query(query)
    matched_docs = set()
    for pt in pattern_tokens:
        regex = re.compile(pt.replace("*", ".*"))
        for token, doc_ids in inverted_index.items():
            if regex.search(token):
                matched_docs.update(doc_ids)
    return matched_docs

# -----------------------------
# TF-IDF and ranking
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df['content'])

def rank_docs(doc_ids, query):
    query_vec = vectorizer.transform([query])
    idx_list = [i-1 for i in doc_ids]  # doc_id starts from 1
    sub_matrix = tfidf_matrix[idx_list]
    cos_sim = cosine_similarity(query_vec, sub_matrix).flatten()
    ranked = sorted(zip(doc_ids, cos_sim), key=lambda x: x[1], reverse=True)
    return ranked

# -----------------------------
# Combined search
def search(query, mode="boolean"):
    mode = mode.lower()
    if mode == "boolean":
        doc_ids = boolean_search_fixed(query)
    elif mode == "phrase":
        doc_ids = phrase_search(query)
    elif mode == "wildcard":
        doc_ids = wildcard_search_flexible(query)
    else:
        return ["Invalid mode. Must be boolean, phrase, or wildcard."]

    if not doc_ids:
        return []

    ranked = rank_docs(doc_ids, query)
    results = []
    for doc_id, score in ranked:
        content = df.loc[df['doc_id']==doc_id, 'content'].values[0]
        snippet_lower = content.lower()
        query_lower = query.lower()
        first_idx = snippet_lower.find(query_lower)
        if first_idx != -1:
            start = max(first_idx-50, 0)
            end = min(first_idx+200, len(content))
            snippet = content[start:end].replace("\n"," ")
        else:
            snippet = content[:250].replace("\n"," ")
        results.append({
            "doc_id": doc_id,
            "file_name": df.loc[df['doc_id']==doc_id, 'file_name'].values[0],
            "score": round(score*100,2),
            "snippet": snippet
        })
    return results

# -----------------------------
# Gradio interface

def gradio_search(query, mode):
    if not query.strip():
        return "Please enter a search query."
    
    results = search(query.strip(), mode)
    
    if not results:
        return "No documents found for your query."
    
    # Format output as text
    output_text = f"Total documents found: {len(results)}\n\n"
    for i, r in enumerate(results[:10], start=1):
        output_text += f"Result {i}:\n"
        output_text += f"- Doc ID   : {r['doc_id']}\n"
        output_text += f"- File Name: {r['file_name']}\n"
        output_text += f"- Score    : {r['score']}%\n"
        output_text += f"- Snippet  : {r['snippet']}\n"
        output_text += "-"*40 + "\n"
    return output_text

# Define Gradio interface
iface = gr.Interface(
    fn=gradio_search,
    inputs=[
        gr.Textbox(label="Enter your query"),
        gr.Dropdown(["boolean", "phrase", "wildcard"], label="Select search mode")
    ],
    outputs=gr.Textbox(label="Search Results"),
    title="Judicial Search Engine",
    description="Search judgments using Boolean, Exact Phrase, or Wildcard queries."
)

iface.launch()
