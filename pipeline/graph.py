"""
LangGraph StateGraph wiring — connects all 5 agent nodes.
"""
from __future__ import annotations

from langgraph.graph import StateGraph, END

from agents.state import AgentState
from agents.collector import collect_agent
from agents.normalizer import resolve_ids_agent, normalize_agent
from agents.scorer import score_agent
from agents.explainer import explain_agent


def build_pipeline():
    """Build and compile the LangGraph pipeline. Returns a compiled graph."""
    graph = StateGraph(AgentState)

    graph.add_node("resolve_ids", resolve_ids_agent)
    graph.add_node("collect",     collect_agent)
    graph.add_node("normalize",   normalize_agent)
    graph.add_node("score",       score_agent)
    graph.add_node("explain",     explain_agent)

    graph.set_entry_point("resolve_ids")
    graph.add_edge("resolve_ids", "collect")
    graph.add_edge("collect",     "normalize")
    graph.add_edge("normalize",   "score")
    graph.add_edge("score",       "explain")
    graph.add_edge("explain",     END)

    return graph.compile()
