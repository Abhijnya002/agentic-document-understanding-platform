from __future__ import annotations

from typing import Any, Dict

from langchain_core.language_models import BaseChatModel

from ..models.text_models import build_judge_chain


class LLMJudge:
    """LLM-as-a-Judge evaluation wrapper."""

    def __init__(self, llm: BaseChatModel):
        self.chain = build_judge_chain(llm)

    def evaluate(
        self,
        ocr_text: str | None,
        summary: str | None,
        knowledge_triples: Any,
    ) -> Dict[str, Any]:
        payload = {
            "ocr_text": ocr_text or "",
            "summary": summary or "",
            "knowledge_triples": knowledge_triples or [],
        }
        return self.chain.invoke(payload)  # type: ignore[no-any-return]

