"""Tests for the normalizer agent — ID mapping and deduplication."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from schema.evidence import PPINeighbor, DiseaseAssociation, DrugInteraction, EvidenceBundle


MOCK_MYGENE_RESPONSE = {
    "hits": [
        {
            "symbol": "EGFR",
            "ensembl": {"gene": "ENSG00000146648"},
            "uniprot": {"Swiss-Prot": "P00533"},
            "entrezgene": 1956,
        }
    ]
}


def _mock_mygene_get(*args, **kwargs):
    from unittest.mock import MagicMock
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = MOCK_MYGENE_RESPONSE
    return resp


class TestNormalizer:
    def test_resolves_symbol_to_ensembl(self):
        from agents.normalizer import _resolve_gene_ids

        with patch("requests.get", side_effect=_mock_mygene_get):
            ids = _resolve_gene_ids("EGFR")

        assert ids["symbol"] == "EGFR"
        assert ids["ensembl_id"] == "ENSG00000146648"
        assert ids["uniprot_id"] == "P00533"

    def test_resolves_handles_empty_lists_and_none_entrez(self):
        from unittest.mock import MagicMock
        from agents.normalizer import _resolve_gene_ids

        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = {
            "hits": [
                {
                    "symbol": "TEST1",
                    "ensembl": [],
                    "uniprot": {"Swiss-Prot": []},
                    "entrezgene": None,
                }
            ]
        }

        with patch("requests.get", return_value=resp):
            ids = _resolve_gene_ids("TEST1")

        assert ids["symbol"] == "TEST1"
        assert ids["ensembl_id"] == ""
        assert ids["uniprot_id"] is None
        assert ids["entrez_id"] is None

    def test_resolve_ids_agent_populates_state(self):
        from agents.normalizer import resolve_ids_agent

        with patch("requests.get", side_effect=_mock_mygene_get):
            result = resolve_ids_agent({"gene_input": "EGFR", "errors": []})

        assert result["gene_ids"]["ensembl_id"] == "ENSG00000146648"
        assert result["gene_ids"]["symbol"] == "EGFR"
        assert result["errors"] == []

    def test_deduplicates_ppi_neighbors(self):
        from agents.normalizer import _dedup_ppi

        neighbors = [
            PPINeighbor(gene_symbol="ERBB2", ensembl_id="X", confidence=0.7, is_known_drug_target=True),
            PPINeighbor(gene_symbol="erbb2", ensembl_id="X", confidence=0.9, is_known_drug_target=True),  # duplicate, higher conf
            PPINeighbor(gene_symbol="SRC",   ensembl_id="Y", confidence=0.8, is_known_drug_target=False),
        ]
        deduped = _dedup_ppi(neighbors)
        assert len(deduped) == 2
        # Should keep the higher confidence ERBB2
        erbb2 = next(n for n in deduped if n.gene_symbol == "ERBB2")
        assert erbb2.confidence == pytest.approx(0.9)

    def test_normalizer_agent_assembles_bundle(self):
        from agents.normalizer import normalize_agent

        state = {
            "gene_input": "EGFR",
            "gene_ids": {
                "symbol": "EGFR",
                "ensembl_id": "ENSG00000146648",
                "uniprot_id": "P00533",
                "entrez_id": "1956",
            },
            "evidence_raw": {
                "pharos": {
                    "pharos_tdl": "Tclin",
                    "is_membrane": True,
                    "is_secreted": False,
                },
                "string_db": {
                    "ppi_neighbors": [
                        PPINeighbor(gene_symbol="ERBB2", ensembl_id="X", confidence=0.99, is_known_drug_target=True)
                    ]
                },
                "open_targets": {
                    "disease_associations": [
                        DiseaseAssociation(disease_id="EFO_0001071", disease_name="lung adenocarcinoma", score=0.95)
                    ],
                    "drug_interactions": [
                        DrugInteraction(drug_name="erlotinib", drug_chembl_id="CHEMBL553", interaction_type="inhibitor", approved=True)
                    ],
                },
            },
            "errors": [],
        }

        result = normalize_agent(state)
        bundle = result["evidence_bundle"]

        assert isinstance(bundle, EvidenceBundle)
        assert bundle.gene_symbol == "EGFR"
        assert bundle.pharos_tdl == "Tclin"
        assert bundle.is_membrane is True
        assert len(bundle.ppi_neighbors) == 1
        assert len(bundle.disease_associations) == 1
        assert len(bundle.drug_interactions) == 1
        assert bundle.has_approved_drug is True
