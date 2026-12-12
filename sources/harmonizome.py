"""
Harmonizome REST collector.

Fetches three things per gene:
  1. Pathway memberships (KEGG + BioCarta) → Neo4j MEMBER_OF edges
  2. DrugBank drug-target interactions → supplement DGIdb / OpenTargets
  3. Gene family (HGNC root family) → Gene node property

API: https://maayanlab.cloud/Harmonizome/api/1.0
"""
from __future__ import annotations

from typing import Any

from .base import BaseCollector
from schema.evidence import DrugInteraction

API_BASE = "https://maayanlab.cloud/Harmonizome/api/1.0"

# Only datasets confirmed to return 200 for human genes
PATHWAY_DATASETS = ["KEGG Pathways", "BioCarta Pathways"]
DRUG_DATASET = "DrugBank Drug Targets"


class HarmonizomeCollector(BaseCollector):
    SOURCE_NAME = "harmonizome"

    def collect(self, ensembl_id: str, gene_symbol: str) -> dict[str, Any]:
        pathways: list[dict] = []
        drug_interactions: list[DrugInteraction] = []
        gene_family = ""
        fetch_errors: list[str] = []

        # --- Gene family ---
        try:
            gene_data = self._get(f"{API_BASE}/gene/{gene_symbol}").json() or {}
            families = gene_data.get("hgncRootFamilies") or []
            if families and isinstance(families[0], dict):
                gene_family = families[0].get("name") or ""
        except Exception as exc:
            fetch_errors.append(f"gene_family: {exc}")

        # --- Pathways (KEGG + BioCarta) ---
        for dataset in PATHWAY_DATASETS:
            try:
                url = f"{API_BASE}/association"
                params = {"gene": gene_symbol, "dataset": dataset, "cursor": 0}
                data = self._get(url, params=params).json() or {}
                source_tag = "kegg" if "KEGG" in dataset else "biocarta"
                for item in (data.get("up") or {}).get("list") or []:
                    raw_name = ((item or {}).get("geneSet") or {}).get("name") or ""
                    # Format: "pathway name/Dataset Name"
                    pathway_name = raw_name.split("/")[0].strip().title()
                    if pathway_name:
                        pathway_id = f"{source_tag}:{pathway_name.lower().replace(' ', '_')}"
                        pathways.append({
                            "pathway_id": pathway_id,
                            "pathway_name": pathway_name,
                            "source": source_tag,
                        })
            except Exception as exc:
                fetch_errors.append(f"pathways({dataset}): {exc}")

        # --- DrugBank drug interactions ---
        try:
            url = f"{API_BASE}/association"
            params = {"gene": gene_symbol, "dataset": DRUG_DATASET, "cursor": 0}
            data = self._get(url, params=params).json() or {}
            seen: set[str] = set()
            for item in (data.get("up") or {}).get("list") or []:
                raw_name = ((item or {}).get("geneSet") or {}).get("name") or ""
                drug_name = raw_name.split("/")[0].strip()
                if drug_name and drug_name.lower() not in seen:
                    seen.add(drug_name.lower())
                    drug_interactions.append(DrugInteraction(
                        drug_name=drug_name,
                        drug_chembl_id="",        # Harmonizome has no ChEMBL IDs
                        interaction_type="target",
                        approved=False,            # Cannot determine from Harmonizome
                        source="harmonizome_drugbank",
                    ))
        except Exception as exc:
            fetch_errors.append(f"drugbank: {exc}")

        result: dict[str, Any] = {
            "pathways": pathways,
            "drug_interactions": drug_interactions,
            "gene_family": gene_family,
            "source": self.SOURCE_NAME,
        }
        if fetch_errors:
            result["error"] = "; ".join(fetch_errors)
        return result
