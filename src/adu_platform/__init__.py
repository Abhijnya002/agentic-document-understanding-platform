"""
Agentic Document Understanding Platform

Core package exposing the main workflow builders and utilities.
"""

from .graph.workflow import build_document_understanding_graph

__all__ = ["build_document_understanding_graph"]

