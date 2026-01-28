from __future__ import annotations

import json
from pathlib import Path

import typer
from rich import print
from langchain_openai import ChatOpenAI

from adu_platform.graph.workflow import DocumentState, NodeContext, build_document_understanding_graph
from adu_platform.models.ocr import OCREngine
from adu_platform.models.text_models import (
    build_ner_chain,
    build_summarization_chain,
    build_knowledge_extraction_chain,
    build_judge_chain,
)


app = typer.Typer(help="Run the agentic document understanding workflow end-to-end.")


@app.command()
def run(input_path: str):
    """Run OCR -> NER -> summarization -> knowledge extraction -> LLM-as-a-judge."""
    path = Path(input_path)
    if not path.exists():
        raise typer.BadParameter(f"Input path does not exist: {input_path}")

    # Instantiate base LLM (can be swapped for other providers or HF models)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)

    ctx = NodeContext(
        ocr_engine=OCREngine(),
        ner_chain=build_ner_chain(llm),
        summary_chain=build_summarization_chain(llm),
        extraction_chain=build_knowledge_extraction_chain(llm),
        judge_chain=build_judge_chain(llm),
    )

    graph = build_document_understanding_graph(ctx)

    initial_state = DocumentState(input_path=str(path))

    final_state = graph.invoke(initial_state)

    print("[bold green]Final state:[/bold green]")
    print(json.dumps(final_state.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()

