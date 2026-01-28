## Agentic Document Understanding Platform

An end-to-end **agentic document understanding system** built with **Python**, **LangChain**, **LangGraph**, and **Hugging Face / LLM APIs**.

The platform is designed to automate:

- **Agentic multi-step workflows** using LangChain and LangGraph
- **OCR → NER → summarization → knowledge extraction** from historical documents
- **Multi-modal / LLM-based models** for zero-shot and few-shot document understanding
- **LLM-as-a-Judge evaluation pipelines** to monitor hallucination, bias, and output quality

This repository backs up the project described on the resume: *“Agentic Document Understanding Platform | Python, LLMs, LangChain, LangGraph, Hugging Face, Cloud”*.

---

### Features

- **Agentic workflow orchestration**
  - LangGraph `StateGraph` pipeline that chains:
    - OCR
    - NER (entity extraction)
    - Summarization
    - Knowledge triple extraction
    - LLM-as-a-Judge evaluation

- **OCR module**
  - `OCREngine` built on `pytesseract` and `Pillow`.
  - Easily replaceable with cloud OCR or multimodal vision models (e.g., CLIP, Florence, LLaVA).

- **LLM-based NER, summarization, and knowledge extraction**
  - LangChain `ChatPromptTemplate`-based chains for:
    - NER over noisy historical OCR text
    - Focused summarization (entities, dates, relations)
    - Subject–relation–object knowledge triple extraction

- **LLM-as-a-Judge evaluation**
  - Judge chain evaluates:
    - **hallucination_score** (0–1)
    - **bias_score** (0–1)
    - **faithfulness_score** (0–1)
    - **comments** (free-text justification)
  - Can be used as a **continuous monitoring** component when deploying to production.

- **Cloud-ready design**
  - Local-first implementation with clear modules that can be:
    - Wrapped in **FastAPI** or similar for serving.
    - Deployed to serverless / container platforms.
    - Composed into workflow orchestrators (e.g., Airflow, Prefect, Argo).

---

### Repository layout

- **`src/adu_platform/__init__.py`**
  - Exposes `build_document_understanding_graph` so the full workflow can be imported as a library.

- **`src/adu_platform/graph/workflow.py`**
  - Defines:
    - `DocumentState`: typed state containing `input_path`, `ocr_text`, `ner_spans`, `summary`, `knowledge_triples`, and `eval_scores`.
    - `NodeContext`: shared resources (OCR engine, LLM chains, judge).
    - Nodes: `ocr`, `ner`, `summarize`, `extract_knowledge`, `eval_judge`.
    - `build_document_understanding_graph(ctx)`: compiles a LangGraph `StateGraph` for the full pipeline.

- **`src/adu_platform/models/ocr.py`**
  - `OCREngine`: simple OCR wrapper using `pytesseract` + `Pillow`.
  - Input can be a file path (and can be extended to handle in-memory bytes).

- **`src/adu_platform/models/text_models.py`**
  - Builder functions for LangChain chains over a `BaseChatModel`:
    - `build_ner_chain(llm)`
    - `build_summarization_chain(llm)`
    - `build_knowledge_extraction_chain(llm)`
    - `build_judge_chain(llm)`

- **`src/adu_platform/eval/judge.py`**
  - `LLMJudge`: wrapper around the judge chain with a simple `.evaluate(...)` API.

- **`examples/run_end_to_end.py`**
  - Typer CLI to run the full pipeline:
    - Instantiate `ChatOpenAI` (or any `BaseChatModel`).
    - Wire up OCR, NER, summarization, extraction, and judge.
    - Run LangGraph and print the final `DocumentState` as JSON.

---

### Requirements

- **Python**: 3.10+
- See `requirements.txt` for the complete list, including:
  - `langchain`, `langgraph`, `langchain-openai`, `langchain-community`
  - `torch`, `transformers` (for future multimodal / HF extensions)
  - `pytesseract`, `Pillow`, `opencv-python`
  - `fastapi`, `uvicorn` (for serving, if you choose to add an API)
  - `typer`, `rich`, `python-dotenv`

You also need credentials for your chosen LLM provider (e.g., `OPENAI_API_KEY` for OpenAI models).

---

### Setup

1. **Clone the repository** (once pushed to GitHub):

   ```bash
   git clone https://github.com/<your-username>/agentic-document-understanding-platform.git
   cd agentic-document-understanding-platform
   ```

2. **Create and activate a virtual environment** (recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables** (e.g., OpenAI):

   ```bash
   export OPENAI_API_KEY="sk-..."  # or use a .env file with python-dotenv
   ```

---

### Running the end-to-end workflow

Use the Typer CLI example to run the pipeline on a document image (e.g., a scanned historical record).

```bash
python examples/run_end_to_end.py run --input-path path/to/document_or_image.png
```

What happens:

- **OCR**: `OCREngine` converts the image into raw text.
- **NER**: LLM-based chain extracts entities as JSON spans.
- **Summarization**: LLM generates a concise, information-dense summary.
- **Knowledge extraction**: LLM outputs subject–relation–object triples.
- **LLM-as-a-Judge**: another LLM evaluates hallucination, bias, and faithfulness of the outputs.
- The final `DocumentState` (including `eval_scores`) is printed as formatted JSON.

---

### Extending the platform

- **Swap OCR**:
  - Replace `OCREngine` with a cloud OCR API or a multimodal transformer (Hugging Face vision-language model).

- **Use Hugging Face models directly**:
  - Integrate HF pipelines or `transformers` models for NER and summarization to build hybrid (non-LLM or mixed) workflows.

- **Production API**:
  - Wrap `build_document_understanding_graph` inside a FastAPI app and expose a `/analyze` endpoint that accepts files and returns the `DocumentState`.

- **Evaluation & monitoring**:
  - Log `eval_scores` to your observability stack for continuous monitoring of hallucination and bias across different document types.


