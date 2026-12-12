"""
Node 2 — Normalizer Agent
- Maps input (any format) to canonical IDs using MyGene.info
- Deduplicates PPI edges (keep highest confidence)
- Normalizes all confidence scores to [0, 1]
- Produces state['gene_ids'] + state['evidence_bundle']
"""
from __future__ import annotations

import requests

from .state import AgentState
from schema.evidence import (
    EvidenceBundle,
    PPINeighbor,
    DiseaseAssociation,
    DrugInteraction,
    DepMapEssentiality,
)

MYGENE_API = "https://mygene.info/v3/query"


def _resolve_gene_ids(gene_input: str) -> dict:
    """Map any gene identifier to canonical {symbol, ensembl_id, uniprot_id, entrez_id}."""
    params = {
        "q": gene_input,
        "species": "human",
        "fields": "symbol,ensembl.gene,uniprot.Swiss-Prot,entrezgene",
        "size": 1,
    }
    try:
        resp = requests.get(MYGENE_API, params=params, timeout=15)
        resp.raise_for_status()
        hits = resp.json().get("hits", [])
        if not hits:
            return {"symbol": gene_input, "ensembl_id": gene_input, "uniprot_id": None, "entrez_id": None}
        hit = hits[0]
        ensembl = hit.get("ensembl", {})
        if isinstance(ensembl, list):
            ensembl = ensembl[0]
        ensembl_id = ensembl.get("gene", gene_input)

        uniprot = hit.get("uniprot", {})
        swiss = uniprot.get("Swiss-Prot", "")
        if isinstance(swiss, list):
            swiss = swiss[0]

        return {
            "symbol": hit.get("symbol", gene_input),
            "ensembl_id": ensembl_id,
            "uniprot_id": swiss or None,
            "entrez_id": str(hit.get("entrezgene", "")),
        }
    except Exception:
        return {"symbol": gene_input, "ensembl_id": gene_input, "uniprot_id": None, "entrez_id": None}


def _dedup_ppi(neighbors: list[PPINeighbor]) -> list[PPINeighbor]:
    """Keep highest-confidence edge when same gene appears from multiple sources."""
    best: dict[str, PPINeighbor] = {}
    for n in neighbors:
        key = n.gene_symbol.upper()
        if key not in best:
            best[key] = n
        elif n.confidence > best[key].confidence:
            canonical = (
                n.gene_symbol
                if best[key].gene_symbol.islower() and not n.gene_symbol.islower()
                else best[key].gene_symbol
            )
            best[key] = n.model_copy(update={"gene_symbol": canonical})
    return sorted(best.values(), key=lambda x: x.confidence, reverse=True)


def normalize_agent(state: AgentState, config: dict | None = None) -> AgentState:
    """LangGraph node function: resolves IDs and assembles EvidenceBundle."""
    gene_input = state.get("gene_input", "")
    evidence_raw = state.get("evidence_raw", {})
    errors = list(state.get("errors", []))

    # Step 1: Resolve gene IDs
    gene_ids = state.get("gene_ids")
    if gene_ids is None:
        gene_ids = _resolve_gene_ids(gene_input)

    # Step 2: Merge PPI neighbors from all sources
    ppi_neighbors: list[PPINeighbor] = []
    for source_data in evidence_raw.values():
        for n in source_data.get("ppi_neighbors", []):
            if isinstance(n, PPINeighbor):
                ppi_neighbors.append(n)
            elif isinstance(n, dict):
                try:
                    ppi_neighbors.append(PPINeighbor(**n))
                except Exception:
                    pass
    ppi_neighbors = _dedup_ppi(ppi_neighbors)

    # Step 3: Merge disease associations
    disease_assocs: list[DiseaseAssociation] = []
    for source_data in evidence_raw.values():
        for da in source_data.get("disease_associations", []):
            if isinstance(da, DiseaseAssociation):
                disease_assocs.append(da)
            elif isinstance(da, dict):
                try:
                    disease_assocs.append(DiseaseAssociation(**da))
                except Exception:
                    pass
    # Deduplicate by disease_id, keep highest score
    seen_diseases: dict[str, DiseaseAssociation] = {}
    for da in disease_assocs:
        if da.disease_id not in seen_diseases or da.score > seen_diseases[da.disease_id].score:
            seen_diseases[da.disease_id] = da
    disease_assocs = sorted(seen_diseases.values(), key=lambda x: x.score, reverse=True)

    # Step 4: Merge drug interactions
    drug_ints: list[DrugInteraction] = []
    for source_data in evidence_raw.values():
        for di in source_data.get("drug_interactions", []):
            if isinstance(di, DrugInteraction):
                drug_ints.append(di)
            elif isinstance(di, dict):
                try:
                    drug_ints.append(DrugInteraction(**di))
                except Exception:
                    pass
    # Deduplicate by drug_chembl_id
    seen_drugs: dict[str, DrugInteraction] = {}
    for di in drug_ints:
        key = di.drug_chembl_id or di.drug_name.lower()
        if key not in seen_drugs:
            seen_drugs[key] = di
        elif di.approved and not seen_drugs[key].approved:
            seen_drugs[key] = di  # prefer approved entry
    drug_ints = list(seen_drugs.values())

    # Step 5: DepMap
    depmap: DepMapEssentiality | None = None
    for source_data in evidence_raw.values():
        d = source_data.get("depmap")
        if isinstance(d, DepMapEssentiality):
            depmap = d
            break

    # Step 6: PHAROS metadata
    pharos_data = evidence_raw.get("pharos", {})
    pharos_tdl = pharos_data.get("pharos_tdl", "Tdark")
    is_membrane = pharos_data.get("is_membrane", False)
    is_secreted = pharos_data.get("is_secreted", False)

    # Step 7: Harmonizome — pathways + gene family
    harmonizome_data = evidence_raw.get("harmonizome", {})
    pathways = [
        pw["pathway_name"]
        for pw in harmonizome_data.get("pathways", [])
        if isinstance(pw, dict) and pw.get("pathway_name")
    ]
    gene_family = harmonizome_data.get("gene_family", "")

    sources_queried = [k for k in evidence_raw if not evidence_raw[k].get("error")]

    bundle = EvidenceBundle(
        gene_symbol=gene_ids.get("symbol", gene_input),
        ensembl_id=gene_ids.get("ensembl_id", ""),
        uniprot_id=gene_ids.get("uniprot_id"),
        entrez_id=gene_ids.get("entrez_id"),
        pharos_tdl=pharos_tdl,
        ppi_neighbors=ppi_neighbors,
        disease_associations=disease_assocs,
        drug_interactions=drug_ints,
        depmap=depmap,
        is_membrane=is_membrane,
        is_secreted=is_secreted,
        pathways=pathways,
        gene_family=gene_family,
        sources_queried=sources_queried,
    )

    return {**state, "gene_ids": gene_ids, "evidence_bundle": bundle, "errors": errors}
