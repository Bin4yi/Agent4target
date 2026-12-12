"""
Node 2 — Normalizer Agent
- Maps input (any format) to canonical IDs using MyGene.info
- Deduplicates PPI edges (keep highest confidence)
- Normalizes all confidence scores to [0, 1]
- Produces state['gene_ids'] + state['evidence_bundle']
"""
from __future__ import annotations

from typing import Any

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


def _fallback_gene_ids(gene_input: str) -> dict:
    """Return minimal gene_ids dict when MyGene lookup fails or returns no hits."""
    is_ensembl = gene_input.upper().startswith("ENSG")
    return {
        "symbol": gene_input,
        "ensembl_id": gene_input if is_ensembl else "",
        "uniprot_id": None,
        "entrez_id": None,
    }


def _resolve_gene_ids(gene_input: str) -> dict:
    """Map any gene identifier to canonical {symbol, ensembl_id, uniprot_id, entrez_id}."""
    if not gene_input or not gene_input.strip():
        return {"symbol": "", "ensembl_id": "", "uniprot_id": None, "entrez_id": None}

    params = {
        "q": gene_input,
        "species": "human",
        "fields": "symbol,ensembl.gene,uniprot.Swiss-Prot,entrezgene",
        "size": 1,
    }
    try:
        resp = requests.get(MYGENE_API, params=params, timeout=15)
        resp.raise_for_status()
        hits = resp.json().get("hits") or []
        if not hits:
            return _fallback_gene_ids(gene_input)
        hit = hits[0]

        ensembl = hit.get("ensembl")
        if isinstance(ensembl, list):
            ensembl = ensembl[0] if ensembl else {}
        if not isinstance(ensembl, dict):
            ensembl = {}
        fallback_eid = gene_input if gene_input.upper().startswith("ENSG") else ""
        ensembl_id = ensembl.get("gene") or fallback_eid

        uniprot = hit.get("uniprot")
        if not isinstance(uniprot, dict):
            uniprot = {}
        swiss = uniprot.get("Swiss-Prot")
        if isinstance(swiss, list):
            swiss = swiss[0] if swiss else None

        raw_entrez = hit.get("entrezgene")
        entrez_id = (
            str(raw_entrez)
            if raw_entrez is not None and str(raw_entrez) != ""
            else None
        )

        return {
            "symbol": hit.get("symbol") or gene_input,
            "ensembl_id": ensembl_id,
            "uniprot_id": swiss or None,
            "entrez_id": entrez_id,
        }
    except Exception:
        return _fallback_gene_ids(gene_input)


def resolve_ids_agent(state: AgentState, config: dict | None = None) -> AgentState:
    """LangGraph node function: resolves gene_input into canonical state['gene_ids'] before collection."""
    gene_input = state.get("gene_input", "")
    gene_ids = state.get("gene_ids")
    errors = list(state.get("errors", []))

    if not gene_ids or not gene_ids.get("ensembl_id") or not gene_ids.get("symbol"):
        gene_ids = _resolve_gene_ids(gene_input)
        if not gene_ids.get("ensembl_id"):
            errors.append(f"resolve_ids: could not resolve Ensembl ID for '{gene_input}'")

    return {**state, "gene_ids": gene_ids, "errors": errors}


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


def _extract_kg_record(record: Any) -> dict:
    """Convert a Neo4j _kg_fast_path record into the standard collector dict shape."""
    gene_node = record.get("g") or {}
    ppi_neighbors: list[PPINeighbor] = []
    for item in record.get("ppis") or []:
        neighbor = (item or {}).get("neighbor")
        ppi = (item or {}).get("ppi")
        if not neighbor or not ppi:
            continue
        symbol = neighbor.get("symbol") or ""
        if not symbol:
            continue
        tdl = neighbor.get("pharos_tdl") or "Tdark"
        ppi_neighbors.append(
            PPINeighbor(
                gene_symbol=symbol,
                ensembl_id=neighbor.get("ensembl_id") or "",
                confidence=float(ppi.get("confidence") or 0.0),
                is_known_drug_target=tdl in {"Tclin", "Tchem"},
            )
        )

    disease_assocs: list[DiseaseAssociation] = []
    for item in record.get("diseases") or []:
        disease = (item or {}).get("disease")
        assoc = (item or {}).get("assoc")
        if not disease or not assoc:
            continue
        disease_assocs.append(
            DiseaseAssociation(
                disease_id=disease.get("efo_id") or "",
                disease_name=disease.get("name") or "",
                score=float(assoc.get("score") or 0.0),
                evidence_types=list(assoc.get("evidence_types") or []),
            )
        )

    drug_ints: list[DrugInteraction] = []
    for item in record.get("drugs") or []:
        drug = (item or {}).get("drug")
        rel = (item or {}).get("target")
        if not drug or not rel:
            continue
        drug_ints.append(
            DrugInteraction(
                drug_name=drug.get("name") or "",
                drug_chembl_id=drug.get("chembl_id") or "",
                interaction_type=rel.get("interaction_type") or "unknown",
                approved=bool(rel.get("approved") or drug.get("approved")),
                source="neo4j_cache",
            )
        )

    return {
        "ppi_neighbors": ppi_neighbors,
        "disease_associations": disease_assocs,
        "drug_interactions": drug_ints,
        "pharos_tdl": gene_node.get("pharos_tdl") or "Tdark",
        "is_membrane": bool(gene_node.get("is_membrane")),
        "is_secreted": bool(gene_node.get("is_secreted")),
        "gene_family": gene_node.get("gene_family") or "",
    }


def normalize_agent(state: AgentState, config: dict | None = None) -> AgentState:
    """LangGraph node function: resolves IDs and assembles EvidenceBundle."""
    gene_input = state.get("gene_input", "")
    evidence_raw = state.get("evidence_raw", {})
    errors = list(state.get("errors", []))

    # Step 1: Resolve gene IDs (fallback if normalize_agent is invoked standalone)
    gene_ids = state.get("gene_ids")
    if gene_ids is None:
        gene_ids = _resolve_gene_ids(gene_input)

    # Expand Neo4j fast-path record if present
    normalized_raw = dict(evidence_raw)
    if "neo4j_cache" in normalized_raw and isinstance(normalized_raw["neo4j_cache"], dict):
        kg_rec = normalized_raw["neo4j_cache"].get("kg_record")
        if kg_rec:
            normalized_raw["neo4j_cache"] = _extract_kg_record(kg_rec)

    # Step 2: Merge PPI neighbors from all sources
    ppi_neighbors: list[PPINeighbor] = []
    for source_data in normalized_raw.values():
        if not isinstance(source_data, dict):
            continue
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
    for source_data in normalized_raw.values():
        if not isinstance(source_data, dict):
            continue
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
    for source_data in normalized_raw.values():
        if not isinstance(source_data, dict):
            continue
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
    for source_data in normalized_raw.values():
        if not isinstance(source_data, dict):
            continue
        d = source_data.get("depmap")
        if isinstance(d, DepMapEssentiality):
            depmap = d
            break
        elif isinstance(d, dict):
            try:
                depmap = DepMapEssentiality(**d)
                break
            except Exception:
                pass

    # Step 6: PHAROS metadata (with Neo4j cache fallback)
    pharos_data = normalized_raw.get("pharos") or normalized_raw.get("neo4j_cache") or {}
    pharos_tdl = pharos_data.get("pharos_tdl", "Tdark")
    is_membrane = pharos_data.get("is_membrane", False)
    is_secreted = pharos_data.get("is_secreted", False)

    # Step 7: Harmonizome — pathways + gene family
    harmonizome_data = normalized_raw.get("harmonizome") or {}
    pathways = [
        pw["pathway_name"]
        for pw in harmonizome_data.get("pathways", [])
        if isinstance(pw, dict) and pw.get("pathway_name")
    ]
    gene_family = harmonizome_data.get("gene_family", "")

    sources_queried = [
        k for k, v in evidence_raw.items()
        if isinstance(v, dict) and not v.get("error")
    ]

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
