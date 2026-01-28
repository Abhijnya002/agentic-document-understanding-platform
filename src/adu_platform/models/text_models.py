from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseChatModel


def build_ner_chain(llm: BaseChatModel):
    prompt = ChatPromptTemplate.from_template(
        "You are an NER system extracting entities from historical documents.\n"
        "Return a JSON list of spans with keys: text, label, start, end.\n\n"
        "Document:\n{corpus}\n"
    )
    return prompt | llm


def build_summarization_chain(llm: BaseChatModel):
    prompt = ChatPromptTemplate.from_template(
        "You summarize noisy OCR text from historical records.\n"
        "Provide a concise summary focusing on entities, dates, and relations.\n\n"
        "Text:\n{corpus}\n"
    )
    return prompt | llm


def build_knowledge_extraction_chain(llm: BaseChatModel):
    prompt = ChatPromptTemplate.from_template(
        "Extract knowledge triples from the following document.\n"
        "Return JSON list with keys: subject, relation, object.\n\n"
        "Document:\n{corpus}\n"
    )
    return prompt | llm


def build_judge_chain(llm: BaseChatModel):
    prompt = ChatPromptTemplate.from_template(
        "You are an LLM-as-a-judge evaluating document understanding.\n"
        "Given OCR text, a summary, and extracted knowledge triples, return JSON with:\n"
        "hallucination_score (0-1), bias_score (0-1), faithfulness_score (0-1), comments.\n\n"
        "OCR_TEXT:\n{ocr_text}\n\nSUMMARY:\n{summary}\n\nTRIPLES:\n{knowledge_triples}\n"
    )
    return prompt | llm

