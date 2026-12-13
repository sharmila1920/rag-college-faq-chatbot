"""
load_data.py

Reads the college FAQ dataset, cleans it up a bit (drop dupes, drop empty rows)
and turns every row into a single chunk of text that we can later embed.

Run this file directly to sanity check that the dataset is loading fine:
    python load_data.py
"""

import pandas as pd
import os

DATA_PATH = os.path.join("data", "college_faq.csv")


def load_dataset(path=DATA_PATH):
    df = pd.read_csv(path)

    # basic cleaning - get rid of exact duplicate rows and rows missing the
    # important fields. not expecting much junk here since the csv is
    # hand curated, but doing it anyway since the assignment asks for it
    before = len(df)
    df = df.drop_duplicates(subset=["question", "answer"])
    df = df.dropna(subset=["question", "answer"])
    after = len(df)

    if before != after:
        print(f"Dropped {before - after} duplicate/empty rows")

    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()

    return df.reset_index(drop=True)


def build_documents(df):
    """
    Converts each row into one text chunk. Keeping it simple - just combine
    the category, question and answer into a single block of text. This is
    what actually gets embedded and searched.
    """
    docs = []
    for _, row in df.iterrows():
        text = f"Category: {row['category']}\nQ: {row['question']}\nA: {row['answer']}"
        docs.append({
            "id": row["id"],
            "text": text,
            "question": row["question"],
            "answer": row["answer"],
            "category": row["category"],
        })
    return docs


if __name__ == "__main__":
    df = load_dataset()
    print(f"Loaded {len(df)} rows from {DATA_PATH}")
    print(df.head())

    docs = build_documents(df)
    print("\nSample document chunk:\n")
    print(docs[0]["text"])
