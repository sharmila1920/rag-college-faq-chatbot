# College FAQ RAG Chatbot

A simple Retrieval-Augmented Generation chatbot that answers questions about
a college (admissions, fees, hostel, placements, etc.) using only the data
present in `data/college_faq.csv`. If a question isn't covered in the
dataset, the bot says so instead of making something up.

## How it works

1. `load_data.py` reads the CSV, drops duplicate/empty rows, and turns each
   row into a text chunk (category + question + answer).
2. `build_index.py` embeds every chunk using the `all-MiniLM-L6-v2`
   sentence-transformers model and stores the vectors in a FAISS index.
3. When a user asks something, we embed the question the same way and pull
   the top-k most similar chunks from the index.
4. `llm.py` sends only those retrieved chunks (not the whole dataset) plus
   the question to a Groq-hosted LLaMA model, with a system prompt that
   tells it to answer strictly from the given context and to say
   "I could not find this information in the provided dataset." otherwise.
5. `app.py` wraps all of this in a Streamlit chat interface.

## Setup

1. Create a virtual environment (optional but recommended):
   ```
   python -m venv venv
   source venv/bin/activate      # on Windows: venv\Scripts\activate
   ```

2. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Get a free Groq API key from https://console.groq.com and set it as an
   environment variable, or put it in a `.env` file in this folder:
   ```
   GROQ_API_KEY=your_key_here
   ```

4. Run the app:
   ```
   streamlit run app.py
   ```

   The first run will download the embedding model (~90MB) and build the
   FAISS index, so it'll take a few seconds longer than later runs.

## Project structure

```
rag_chatbot/
├── data/
│   └── college_faq.csv      # the dataset
├── load_data.py              # reading + cleaning the csv
├── build_index.py            # embeddings + FAISS index + search
├── llm.py                    # Groq API call with the grounded prompt
├── app.py                    # streamlit ui
├── requirements.txt
├── test_report.md            # 10 test questions with results
└── README.md
```

## Notes / things I'd improve with more time

- Right now the dataset is a hand-made CSV of 30 FAQ entries. A bigger
  dataset would make the retrieval step more interesting.
- The chunking is one row = one chunk, which works fine for short FAQs but
  wouldn't scale to longer documents.
- Could add a feedback button so wrong/ungrounded answers get logged.
- Similarity scores are shown in the UI (sidebar toggle) but there's no
  hard cutoff threshold yet - even a bad match still gets passed to the LLM,
  the LLM is just told to refuse if it's not actually relevant.
