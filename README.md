# Bank IR Assistant

A virtual investor relations assistant for Riyad Bank that answers questions about the bank's results and strategy, with a source and page number for every claim. It runs fully on your own machine with a small open model through Ollama, so no data leaves the laptop and no API key is needed.

Ask it "What was net income in FY2025?", "How did NIM change across 2025?" or "How does management describe its digital strategy?", and it decides which kind of question it is, finds the answer, and cites the statement or report page it came from.

## How it works

```
question
   |
 Router  ->  quant | qual | mixed | unanswerable
   |
   +-- Quant agent:  ReAct loop over two tools
   |                  query_financials(metric, period)  ->  value + source page
   |                  calculate(expression)             ->  safe arithmetic (no eval)
   |
   +-- Qual agent:   retrieves passages from the annual report, statements and
   |                  earnings presentations, answers only from what it finds
   |
   +-- Synthesizer:  for mixed questions, joins the number with the explanation
   |
   +-- Refusal:      if the documents cannot answer it, says so instead of guessing
```

- **Structured data** (`data/financials.csv`): 23 metrics, including net income, NIM, ROE, cost-to-income, NPL ratio, capital ratios and EPS, for FY2022 to FY2025 and every quarter of 2024 and 2025. Every row records the PDF and page it was taken from.
- **Retrieval:** `src/ingest.py` builds a Chroma vector store with sentence-transformer embeddings and page-level metadata. The live app uses a lighter in-memory retriever over the same PDFs, so it starts quickly without downloading models.
- **Guardrails:** a similarity threshold before answering narrative questions, a fixed refusal for out-of-scope questions, and an AST-based calculator so the model never runs arbitrary code.

## The app

The Streamlit interface has three tabs:

- **Assistant:** chat with the agents, see which route was taken, the tool calls, the cited sources and a chart where the answer is a trend
- **Financial dashboard:** income, balance sheet and ratio trends across the period
- **Investor brief:** a one-page summary of the bank's latest results

## Run it

1. Install [Ollama](https://ollama.com) and pull the default model: `ollama pull qwen2.5:3b`
2. `pip install -r requirements.txt`
3. Download Riyad Bank's public FY2023 to FY2025 financial statements, 2025 annual report and 2025 quarterly earnings presentations from the bank's investor relations site into `data/pdfs/` (see [`data/pdfs/README.md`](data/pdfs/README.md)).
4. Optional: `python -m src.ingest` to build the vector store
5. `streamlit run app.py`

Settings such as the model (`IR_ASSISTANT_MODEL`) and timeouts can be changed with environment variables; see `src/llm.py`.

Built with Python, Streamlit, Ollama, ChromaDB, sentence-transformers, PyMuPDF and Altair.

*An independent project using publicly available disclosures. It is not affiliated with Riyad Bank.*
