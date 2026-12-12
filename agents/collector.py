"""
Node 1 — Collector Agent
Pulls subgraph from Neo4j (fast path) or falls back to live API calls.
"""
from __future__ import annotations

import concurrent.futures
from typing import Any

from .state import AgentState
from sources import OpenTargetsCollector, StringDBCollector, DGIdbCollector, PharosCollector, DepMapCollector, HarmonizomeCollector

# Module-level singleton collectors (reuse HTTP sessions)
_ot = OpenTargetsCollector()
_str = StringDBCollector()
_dgi = DGIdbCollector()
_pharos = PharosCollector()
_depmap = DepMapCollector()
_harmonizome = HarmonizomeCollector()

COLLECTORS = {
    "open_targets": _ot,
    "string_db": _str,
    "dgidb": _dgi,
    "pharos": _pharos,
    "depmap": _depmap,
    "harmonizome": _harmonizome,
}


def _kg_fast_path(gene_ids: dict, driver) -> dict[str, Any] | None:
    """Try to load evidence directly from Neo4j if gene is already indexed."""
    if driver is None:
        return None
    ensembl_id = gene_ids.get("ensembl_id", "")
    if not ensembl_id:
        return None

    query = """
    MATCH (g:Gene {ensembl_id: $eid})
    OPTIONAL MATCH (g)-[ppi:INTERACTS_WITH]-(neighbor:Gene)
    OPTIONAL MATCH (dis:Disease)-[da:ASSOCIATED_WITH]->(g)
    OPTIONAL MATCH (d:Drug)-[dt:TARGETS]->(g)
    RETURN g, collect(DISTINCT {neighbor: neighbor, ppi: ppi}) AS ppis,
           collect(DISTINCT {disease: dis, assoc: da}) AS diseases,
           collect(DISTINCT {drug: d, target: dt}) AS drugs
    LIMIT 1
    """
    try:
        with driver.session() as session:
            record = session.run(query, eid=ensembl_id).single()
        if not record or not record["g"]:
            return None
        return {"kg_record": record, "source": "neo4j_cache"}
    except Exception:
        return None


def collect_agent(state: AgentState, config: dict | None = None) -> AgentState:
    """LangGraph node function: populates state['evidence_raw']."""
    gene_ids = state.get("gene_ids") or {}
    ensembl_id = gene_ids.get("ensembl_id", "")
    gene_symbol = gene_ids.get("symbol") or state.get("gene_input", "")
    errors = list(state.get("errors", []))

    # Try KG fast path first
    driver = (config or {}).get("configurable", {}).get("neo4j_driver")
    kg_data = _kg_fast_path(gene_ids, driver)

    evidence_raw: dict[str, Any] = {}
    if kg_data:
        evidence_raw["neo4j_cache"] = kg_data
    else:
        # Live API calls — run in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(COLLECTORS)) as pool:
            futures = {
                name: pool.submit(collector.collect, ensembl_id, gene_symbol)
                for name, collector in COLLECTORS.items()
            }
            for name, future in futures.items():
                try:
                    evidence_raw[name] = future.result(timeout=60)
                except Exception as exc:
                    errors.append(f"collector:{name}: {exc}")
                    evidence_raw[name] = {"error": str(exc)}

    return {**state, "evidence_raw": evidence_raw, "errors": errors}
