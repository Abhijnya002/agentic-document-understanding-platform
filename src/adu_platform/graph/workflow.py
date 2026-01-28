from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field


class DocumentState(BaseModel):
    """State object that flows through the LangGraph workflow."""

    # raw input
    input_path: str
    input_bytes: Optional[bytes] = None

    # intermediate artifacts
    ocr_text: Optional[str] = None
    ner_spans: Optional[List[Dict[str, Any]]] = None
    summary: Optional[str] = None
    knowledge_triples: Optional[List[Dict[str, str]]] = None

    # evaluation
    eval_scores: Optional[Dict[str, Any]] = None


@dataclass
class NodeContext:
    """Lightweight container for shared resources (models, configs, clients)."""

    ocr_engine: Any
    ner_chain: Any
    summary_chain: Any
    extraction_chain: Any
    judge_chain: Any


def _node_ocr(state: DocumentState, ctx: NodeContext) -> DocumentState:
    text = ctx.ocr_engine.run_ocr(state.input_path, state.input_bytes)
    state.ocr_text = text
    return state


def _node_ner(state: DocumentState, ctx: NodeContext) -> DocumentState:
    if not state.ocr_text:
        return state
    state.ner_spans = ctx.ner_chain.invoke({"text": state.ocr_text})
    return state


def _node_summarize(state: DocumentState, ctx: NodeContext) -> DocumentState:
    if not state.ocr_text:
        return state
    state.summary = ctx.summary_chain.invoke({"text": state.ocr_text})
    return state


def _node_extract_knowledge(state: DocumentState, ctx: NodeContext) -> DocumentState:
    if not state.ocr_text:
        return state
    state.knowledge_triples = ctx.extraction_chain.invoke({"text": state.ocr_text})
    return state


def _node_eval_llm_judge(state: DocumentState, ctx: NodeContext) -> DocumentState:
    payload = {
        "ocr_text": state.ocr_text,
        "summary": state.summary,
        "knowledge_triples": state.knowledge_triples,
    }
    state.eval_scores = ctx.judge_chain.invoke(payload)
    return state


def build_document_understanding_graph(ctx: NodeContext):
    """
    Build a LangGraph workflow for:
    OCR -> NER -> summarization -> knowledge extraction -> LLM-as-a-judge evaluation.
    """

    def wrap(func):
        # LangGraph nodes take a single state argument; we close over ctx.
        def _wrapped(state: DocumentState) -> DocumentState:
            return func(state, ctx)

        return _wrapped

    graph = StateGraph(DocumentState)

    graph.add_node("ocr", wrap(_node_ocr))
    graph.add_node("ner", wrap(_node_ner))
    graph.add_node("summarize", wrap(_node_summarize))
    graph.add_node("extract_knowledge", wrap(_node_extract_knowledge))
    graph.add_node("eval_judge", wrap(_node_eval_llm_judge))

    graph.set_entry_point("ocr")
    graph.add_edge("ocr", "ner")
    graph.add_edge("ner", "summarize")
    graph.add_edge("summarize", "extract_knowledge")
    graph.add_edge("extract_knowledge", "eval_judge")
    graph.add_edge("eval_judge", END)

    return graph.compile()

