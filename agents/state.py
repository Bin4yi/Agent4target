"""LangGraph AgentState definition."""
from __future__ import annotations

from typing import TypedDict, Optional

from schema.evidence import EvidenceBundle
from schema.report import TargetReport


class AgentState(TypedDict, total=False):
    # Input
    gene_input: str                     # Raw user input: symbol or Ensembl ID

    # After resolve_ids
    gene_ids: dict                      # {symbol, ensembl_id, uniprot_id, entrez_id}

    # After collector
    evidence_raw: dict                  # Raw API responses keyed by source name

    # After normalizer (full pass)
    evidence_bundle: Optional[EvidenceBundle]

    # Scorer outputs
    scores: Optional[dict]              # {overall, small_molecule, antibody, protac, pagerank}
    is_in_ubiquitin_pathway: bool

    # Final report
    report: Optional[TargetReport]

    # Error accumulation
    errors: list[str]
