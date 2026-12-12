"""PHAROS GraphQL collector for TDL classification."""
from __future__ import annotations

from typing import Any

from .base import BaseCollector

PHAROS_ENDPOINT = "https://pharos-api.ncats.io/graphql"

QUERY = """
query TargetDetails($sym: String!) {
  target(q: {sym: $sym}) {
    name
    sym
    tdl
    fam
    novelty
    ligands(isdrug: true) {
      ligid
      name
      isdrug
      activities(all: false) {
        type
        value
      }
    }
    properties {
      type
      value
    }
  }
}
"""


class PharosCollector(BaseCollector):
    SOURCE_NAME = "pharos"

    def collect(self, ensembl_id: str, gene_symbol: str) -> dict[str, Any]:
        try:
            data = self._graphql(PHAROS_ENDPOINT, QUERY, {"sym": gene_symbol})
        except Exception as exc:
            return {
                "error": str(exc),
                "pharos_tdl": "Tdark",
                "is_tclin": False,
                "source": self.SOURCE_NAME,
            }

        target = data.get("target")
        if not target:
            return {"pharos_tdl": "Tdark", "is_tclin": False, "source": self.SOURCE_NAME}

        tdl = target.get("tdl") or "Tdark"
        properties = target.get("properties") or []
        ligands = target.get("ligands") or []
        is_secreted, is_membrane = self._parse_location(properties)
        approved_ligands = [
            lig["name"]
            for lig in ligands
            if isinstance(lig, dict) and lig.get("isdrug") and lig.get("name")
        ]

        return {
            "pharos_tdl": tdl,
            "pharos_family": target.get("fam") or "",
            "is_tclin": tdl == "Tclin",
            "is_membrane": is_membrane,
            "is_secreted": is_secreted,
            "approved_ligands": approved_ligands,
            "source": self.SOURCE_NAME,
        }

    def _parse_location(self, properties: list[dict]) -> tuple[bool, bool]:
        is_secreted = False
        is_membrane = False
        for prop in properties or []:
            if not isinstance(prop, dict):
                continue
            ptype = (prop.get("type") or "").lower()
            pvalue = (prop.get("value") or "").lower()
            if "secreted" in ptype or "secreted" in pvalue:
                is_secreted = True
            if "membrane" in ptype or "membrane" in pvalue:
                is_membrane = True
        return is_secreted, is_membrane
