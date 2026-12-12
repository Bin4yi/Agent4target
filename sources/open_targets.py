"""Open Targets Platform GraphQL collector."""
from __future__ import annotations

from typing import Any

from .base import BaseCollector
from schema.evidence import DiseaseAssociation, DrugInteraction

ENDPOINT = "https://api.platform.opentargets.org/api/v4/graphql"

QUERY = """
query TargetInfo($ensemblId: String!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    tractability {
      label
      modality
      value
    }
    knownDrugs {
      rows {
        drug {
          id
          name
        }
        phase
        mechanismOfAction
        drugType
      }
    }
    associatedDiseases(page: { index: 0, size: 20 }) {
      rows {
        disease {
          id
          name
        }
        score
        datatypeScores {
          id
          score
        }
      }
    }
  }
}
"""


class OpenTargetsCollector(BaseCollector):
    SOURCE_NAME = "open_targets"

    def collect(self, ensembl_id: str, gene_symbol: str) -> dict[str, Any]:
        try:
            data = self._graphql(ENDPOINT, QUERY, {"ensemblId": ensembl_id})
        except Exception as exc:
            return {"error": str(exc), "source": self.SOURCE_NAME}

        target = data.get("target")
        if not target:
            print(f"[open_targets] WARNING: no target found for ensemblId={ensembl_id} ({gene_symbol})")
            return {
                "disease_associations": [],
                "drug_interactions": [],
                "tractability": [],
                "source": self.SOURCE_NAME,
            }

        disease_assocs = self._parse_diseases((target.get("associatedDiseases") or {}).get("rows") or [])
        drug_ints = self._parse_drugs((target.get("knownDrugs") or {}).get("rows") or [])
        tractability = target.get("tractability") or []

        return {
            "disease_associations": disease_assocs,
            "drug_interactions": drug_ints,
            "tractability": tractability,
            "source": self.SOURCE_NAME,
        }

    def _parse_diseases(self, rows: list[dict]) -> list[DiseaseAssociation]:
        results = []
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            disease = row.get("disease") or {}
            evidence_types = [
                d["id"]
                for d in (row.get("datatypeScores") or [])
                if isinstance(d, dict) and d.get("id") and (d.get("score") or 0) > 0
            ]
            results.append(
                DiseaseAssociation(
                    disease_id=disease.get("id") or "",
                    disease_name=disease.get("name") or "",
                    score=float(row.get("score") or 0.0),
                    evidence_types=evidence_types,
                )
            )
        return results

    def _parse_drugs(self, rows: list[dict]) -> list[DrugInteraction]:
        results = []
        seen = set()
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            drug = row.get("drug") or {}
            chembl_id = drug.get("id") or ""
            drug_name = drug.get("name") or ""
            dedup_key = chembl_id or drug_name.lower()
            if not dedup_key or dedup_key in seen:
                continue
            seen.add(dedup_key)

            raw_phase = row.get("phase")
            try:
                phase = int(raw_phase) if raw_phase is not None else 0
            except (TypeError, ValueError):
                phase = 0
            approved = phase >= 4

            interaction_type = row.get("mechanismOfAction") or "unknown"
            results.append(
                DrugInteraction(
                    drug_name=drug_name,
                    drug_chembl_id=chembl_id,
                    interaction_type=interaction_type,
                    approved=approved,
                    source=self.SOURCE_NAME,
                )
            )
        return results
