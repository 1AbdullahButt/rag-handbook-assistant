# 📚 Company Handbook Assistant (RAG)

**🔗 Live app:** https://rag-handbook-assistant.streamlit.app/

A Retrieval-Augmented Generation (RAG) assistant that answers questions **only from my own documents**.

**Topic:** the employee handbook of *Brightwave Technologies*, a **made-up** company (no private or real data).
**Built with:** Python, Streamlit, ChromaDB, all-MiniLM-L6-v2 embeddings, Groq LLM.

## Pipeline

```
4 file types -> Load -> Chunk + Embed -> ChromaDB -> Retrieval -> System prompt -> Banned words -> Streamlit app
```

| Step | What happens | Where in the code |
|---|---|---|
| 4 file types | PDF, Word (.docx), Text (.txt / .md) and CSV | `rag.py` `LOADERS` |
| Load | One loader per type. Each piece keeps the **file name** and a **page / row / section** | `load_pdf`, `load_docx`, `load_text`, `load_csv` |
| Chunk + Embed | Chunks of about 800 characters (max) with 100 characters of overlap. Each chunk becomes a 384-number embedding with **all-MiniLM-L6-v2** | `split_text`, `embed_texts` |
| ChromaDB | Chunks, embeddings and metadata are stored in a **persistent** collection (`chroma_db/` folder) | `ingest_file` |
| Retrieval | Top-k most similar chunks. If none is similar enough, the bot says it couldn't find the answer (the LLM is not called) | `retrieve` |
| System prompt | Answer only from the context, cite the source file, stay short, say "I don't know" if the answer is missing | `SYSTEM_PROMPT` |
| Banned words | `banned_words.txt` is checked on the question **and** on the answer. A polite refusal is shown instead | `contains_banned_word` |
| Streamlit app | File upload, Ingest button, knowledge-base table, chat box, retrieved-chunks panel | `app.py` |

## Sample documents (`sample_docs/`)

| File | Type | Content |
|---|---|---|
| `company_handbook.pdf` | PDF | Working hours, leave policy, probation, reviews |
| `hr_policies.docx` | Word | Remote work, expenses, learning budget, code of conduct |
| `it_security.md` | Markdown | Laptops, passwords, VPN, support |
| `office_faq.txt` | Text | Dress code, meeting rooms, CEO, guests |
| `benefits.csv` | CSV | Benefits table (one row per benefit) |

Good questions to try: *How many days of annual leave do I get?* · *How many leave days can I carry forward?* · *How many days can I work remotely?* · *How much is the learning budget?* · *What is the gym membership amount?*

## Design choices

- **No duplicates.** A file is identified by its name and a content hash. Uploading the same file again is skipped. Uploading a changed file with the same name replaces its old chunks.
- **Chunk size.** About 500-800 characters. Short neighbouring Word/Markdown sections are joined so chunks are not tiny. Each CSV row stays its own chunk so the row number can be cited.
- **Embeddings.** all-MiniLM-L6-v2 through ChromaDB's ONNX version. It is the same model as in sentence-transformers but needs no PyTorch, so it fits on free hosting.
- **"Similar enough" check.** ChromaDB uses cosine distance, which is turned into a similarity score. The default minimum is 0.30 and can be changed with the sidebar slider.
- **API key.** Read from Streamlit Secrets or the `GROQ_API_KEY` environment variable. It is never in the code.

## Run it on your computer (Windows PowerShell)

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GROQ_API_KEY = "paste-your-groq-key-here"
streamlit run app.py
```

(Free Groq key: https://console.groq.com . If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope Process Bypass` first.)
The first start downloads the small embedding model (about 80 MB).

## Deploy on Streamlit Community Cloud (free)

1. Push this folder to a **public GitHub repository**.
2. Go to https://share.streamlit.io and click **Create app**.
3. Pick the repository, branch `main` and main file `app.py`.
4. Open **Advanced settings**, choose Python 3.12 and paste your key in **Secrets**:
   ```toml
   GROQ_API_KEY = "paste-your-groq-key-here"
   ```
5. Click **Deploy**. Put the live link in `link.txt`.

## Limitations

- Streamlit Cloud storage is temporary, so uploaded files may disappear when the app restarts. The sample documents reload automatically when the knowledge base is empty.
- Search is by meaning only. Exact codes or IDs can be missed.
- Scanned PDFs (pictures of text) have no readable text and are not supported.
- The similarity threshold is a starting value. Tune it with your own questions.


## Screenshots

- `screenshot.png` - answer with a source citation and the retrieved chunk
- `screenshot_not_found.png` - off-topic question gets the "couldn't find it" reply
- `screenshot_banned_word.png` - banned-word question gets a polite refusal
