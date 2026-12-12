"""Tests for evidence collectors using mocked HTTP responses."""
from __future__ import annotations

import json
from unittest.mock import patch, MagicMock

import pytest

from schema.evidence import PPINeighbor, DiseaseAssociation, DrugInteraction


class TestOpenTargetsCollector:
    def test_collect_returns_correct_schema(self):
        from sources.open_targets import OpenTargetsCollector

        mock_response = {
            "data": {
                "target": {
                    "id": "ENSG00000146648",
                    "approvedSymbol": "EGFR",
                    "tractability": [],
                    "knownDrugs": {
                        "rows": [
                            {
                                "drug": {"id": "CHEMBL553", "name": "erlotinib"},
                                "phase": 4,
                                "mechanismOfAction": "inhibitor",
                                "drugType": "small molecule",
                            }
                        ]
                    },
                    "associatedDiseases": {
                        "rows": [
                            {
                                "disease": {"id": "EFO_0001071", "name": "lung adenocarcinoma"},
                                "score": 0.95,
                                "datatypeScores": [{"id": "genetic_association", "score": 0.8}],
                            }
                        ]
                    },
                }
            }
        }

        collector = OpenTargetsCollector()
        with patch.object(collector, "_graphql", return_value=mock_response["data"]):
            result = collector.collect("ENSG00000146648", "EGFR")

        assert "disease_associations" in result
        assert len(result["disease_associations"]) == 1
        assert isinstance(result["disease_associations"][0], DiseaseAssociation)
        assert result["disease_associations"][0].score == 0.95

        assert "drug_interactions" in result
        assert len(result["drug_interactions"]) == 1
        assert isinstance(result["drug_interactions"][0], DrugInteraction)
        assert result["drug_interactions"][0].approved is True

    def test_collect_handles_missing_target(self):
        from sources.open_targets import OpenTargetsCollector

        collector = OpenTargetsCollector()
        with patch.object(collector, "_graphql", return_value={"target": None}):
            result = collector.collect("ENSG00000FAKE", "FAKE")

        assert result["disease_associations"] == []
        assert result["drug_interactions"] == []


class TestStringDBCollector:
    def test_collect_returns_ppi_neighbors(self):
        from sources.string_db import StringDBCollector

        mock_json = [
            {
                "preferredName_B": "ERBB2",
                "stringId_B": "9606.ENSP00000269571",
                "score": 999,
            },
            {
                "preferredName_B": "SRC",
                "stringId_B": "9606.ENSP00000362521",
                "score": 750,
            },
        ]

        mock_response = MagicMock()
        mock_response.json.return_value = mock_json

        collector = StringDBCollector()
        StringDBCollector.TCLIN_SYMBOLS = {"ERBB2"}

        with patch.object(collector, "_get", return_value=mock_response):
            result = collector.collect("ENSG00000146648", "EGFR")

        neighbors = result["ppi_neighbors"]
        assert len(neighbors) == 2
        assert isinstance(neighbors[0], PPINeighbor)
        assert neighbors[0].gene_symbol == "ERBB2"
        assert neighbors[0].confidence == pytest.approx(0.999)
        assert neighbors[0].is_known_drug_target is True
        assert neighbors[1].is_known_drug_target is False

    def test_collect_handles_api_error(self):
        from sources.string_db import StringDBCollector

        collector = StringDBCollector()
        with patch.object(collector, "_get", side_effect=Exception("timeout")):
            result = collector.collect("ENSG00000146648", "EGFR")

        assert "error" in result
        assert result["ppi_neighbors"] == []


class TestPharosCollector:
    def test_collect_returns_tdl(self):
        from sources.pharos import PharosCollector

        mock_data = {
            "target": {
                "name": "Epidermal growth factor receptor",
                "sym": "EGFR",
                "tdl": "Tclin",
                "fam": "Kinase",
                "ligands": [{"ligid": "CHEMBL553", "name": "erlotinib", "isdrug": True, "activities": []}],
                "properties": [{"type": "Subcellular location", "value": "Cell membrane"}],
            }
        }

        collector = PharosCollector()
        with patch.object(collector, "_graphql", return_value=mock_data):
            result = collector.collect("ENSG00000146648", "EGFR")

        assert result["pharos_tdl"] == "Tclin"
        assert result["is_tclin"] is True
        assert result["is_membrane"] is True

    def test_collect_returns_tdark_when_not_found(self):
        from sources.pharos import PharosCollector

        collector = PharosCollector()
        with patch.object(collector, "_graphql", return_value={"target": None}):
            result = collector.collect("ENSG00000FAKE", "FAKE")

        assert result["pharos_tdl"] == "Tdark"
