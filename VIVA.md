# College Viva Preparation — University Academic & Hostel Policy Advisor

1. **What is RAG (Retrieval-Augmented Generation)?**
   RAG is an AI architecture that combines information retrieval with a Large Language Model (LLM). Instead of relying only on the LLM's training data, it retrieves relevant passages from a specific knowledge base (here, the 50-page university handbook) and passes them as context to the LLM to generate a grounded answer.

2. **Why is RAG used instead of a normal LLM chatbot?**
   A normal chatbot relies on general pre-trained knowledge and can hallucinate or give outdated/wrong university policies. RAG restricts the LLM to the official PDF handbook, ensuring accurate, verifiable answers with page citations.

3. **What are embeddings?**
   Embeddings are numerical vector representations of text (e.g., a 384-dimensional list of floats) that capture semantic meaning. Similar sentences produce vectors that are close together in vector space.

4. **Which embedding model is used in this project?**
   `all-MiniLM-L6-v2` from Sentence Transformers. It is used for both document chunks during indexing and user questions during retrieval.

5. **What is ChromaDB?**
   ChromaDB is an open-source local vector database used to store document chunks, their vector embeddings, unique chunk IDs, and metadata (such as page numbers), and to perform fast similarity search.

6. **What is semantic search?**
   Semantic search finds text based on meaning rather than exact keyword matching. It converts the user's question into an embedding and finds the closest chunk embeddings in ChromaDB using cosine similarity.

7. **What is chunking?**
   Chunking is the process of splitting long documents into smaller, manageable pieces (here, 1000 characters per chunk) so they fit within embedding model limits and allow precise retrieval.

8. **Why is chunk overlap required?**
   An overlap of 200 characters ensures that sentences or policy rules split across a chunk boundary are not lost and remain intact in at least one chunk.

9. **What is vector similarity?**
   Vector similarity measures how close two embedding vectors are (using cosine distance in this project). Smaller distance means higher semantic relevance.

10. **How does the Gemini API work in this project?**
    In `rag.py`, `google-genai` sends the system instruction, the retrieved handbook chunks, and the user's question to `gemini-2.5-flash` with `temperature=0.0` to produce a deterministic, grounded answer.

11. **How are hallucinations reduced?**
    Three mechanisms: (a) `temperature=0.0`, (b) strict system instructions forbidding external knowledge or assumptions, and (c) source verification that only allows citing page numbers actually retrieved from ChromaDB.

12. **How does the project handle missing information?**
    If the retrieved context does not contain the answer, the model is instructed to return exactly `[not found]`, and `answer()` returns `{"answer": "[not found]", "sources": []}`.

13. **How does database persistence work?**
    `chromadb.PersistentClient(path="chroma_db")` saves the vector index to disk. `chroma_db/index_meta.json` stores the PDF's SHA-256 hash and chunking parameters so the app reuses the existing database on restart without re-embedding.

14. **How are source references generated?**
    Each chunk stores `page` metadata during PDF ingestion. `rag.py` labels each retrieved chunk with `[Page X]` in the prompt and extracts cited page numbers from the response, verifying them against the retrieved pages.

15. **How does the `answer(question: str) -> dict` function work?**
    It validates the input and `GEMINI_API_KEY`, queries `PolicyVectorStore` for the top 6 chunks, builds the grounded prompt, calls Gemini, and returns `{"answer": str, "sources": list[str]}`.

16. **How are operational errors separated from `[not found]`?**
    Missing API keys raise `RuntimeError`, missing PDFs raise `FileNotFoundError`, and API/network errors propagate as exceptions—never disguised as `[not found]`.

17. **What is the difference between `ingestion.py` and `chunking.py`?**
    `ingestion.py` extracts raw text page-by-page from the PDF using `pypdf`, while `chunking.py` splits each page's text into overlapping 1000-character chunks with unique IDs.

18. **Why is `all-MiniLM-L6-v2` used for both documents and queries?**
    Both must be mapped into the exact same vector space for cosine similarity search to be valid.

19. **How do you prevent duplicate chunks in ChromaDB?**
    `PolicyVectorStore` uses deterministic chunk IDs (`{source}_p{page}_c{idx}`), `collection.upsert()`, and deletes/rebuilds the collection if the PDF hash or chunking config changes.

20. **What happens if a user enters an empty question?**
    `answer()` immediately returns `{"answer": "[not found]", "sources": []}` without calling ChromaDB or Gemini.
