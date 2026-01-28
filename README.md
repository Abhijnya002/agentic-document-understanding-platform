## Agentic Document Understanding Platform

This project implements the system described in your resume:

- **Agentic multi-step workflows** using LangChain and LangGraph
- **OCR, NER, summarization, and knowledge extraction** for document understanding
- **Multimodal transformer models** for zero-shot and few-shot evaluation across document types
- **LLM-as-a-Judge evaluation pipelines** to monitor hallucination, bias, and output quality

### High-level architecture

- **`src/adu_platform/graph/`**: LangGraph workflows that orchestrate OCR → NER → summarization → knowledge extraction.
- **`src/adu_platform/models/`**: Model wrappers for multimodal and text models (Hugging Face, LLM APIs).
- **`src/adu_platform/eval/`**: LLM-as-a-judge evaluation pipelines.
- **`src/adu_platform/config/`**: Configuration and environment management.
- **`examples/`**: Example scripts for running end-to-end pipelines.

This repository is designed as a **local-first reference implementation** that can later be deployed to cloud environments (e.g., serverless, containerized APIs, or workflows in orchestration platforms).

### Quick start

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run an example workflow (once implemented):

```bash
python examples/run_end_to_end.py --input-path path/to/document_or_image
```

### Status

This is an initial implementation scaffold. Core workflows, models, and evaluation pipelines will be fleshed out in subsequent commits to fully match the resume description.

