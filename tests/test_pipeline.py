"""End-to-end pipeline test: EGFR → TargetReport."""
from __future__ import annotations

from unittest.mock import patch, MagicMock

import pytest

from schema.report import TargetReport
from schema.evidence import EvidenceBundle


def _make_mock_pipeline_state(egfr_bundle: EvidenceBundle) -> dict:
    """Build a complete pipeline state as if the pipeline ran successfully."""
    from schema.report import StructuredExplanation

    scores = {
        "overall": 0.82,
        "small_molecule": 0.85,
        "antibody": 0.80,
        "protac": 0.78,
        "pagerank": 0.90,
    }

    explanation = StructuredExplanation(
        summary="EGFR is a high-confidence drug target (Tclin) supported by multiple lines of evidence.",
        top_evidence=[
            "EGFR has 5 PPI neighbors including 3 known drug targets (ERBB2, ERBB3, SRC) [STRING].",
            "Strongly associated with lung adenocarcinoma (score=0.95) [Open Targets].",
            "Approved inhibitors include erlotinib, gefitinib, osimertinib [DGIdb/Open Targets].",
        ],
        warnings=[],
    )

    from schema.report import GraphPath, TargetReport
    report = TargetReport(
        gene_symbol="EGFR",
        ensembl_id="ENSG00000146648",
        overall_score=scores["overall"],
        small_molecule_score=scores["small_molecule"],
        antibody_score=scores["antibody"],
        protac_score=scores["protac"],
        pagerank_score=scores["pagerank"],
        pharos_tdl="Tclin",
        evidence=egfr_bundle,
        explanation=explanation,
        supporting_paths=[
            GraphPath(from_gene="EGFR", to_gene="ERBB2", relationship="INTERACTS_WITH", confidence=0.999, source_db="string_db"),
        ],
    )
    return report


class TestPipelineEndToEnd:
    def test_egfr_produces_valid_target_report(self, egfr_bundle):
        """End-to-end: run all 4 agents manually and verify TargetReport is valid."""
        from agents.normalizer import normalize_agent
        from agents.scorer import score_agent
        from agents.explainer import explain_agent

        # Start with a pre-loaded state (collector output mocked)
        state = {
            "gene_input": "EGFR",
            "gene_ids": {
                "symbol": "EGFR",
                "ensembl_id": "ENSG00000146648",
                "uniprot_id": "P00533",
                "entrez_id": "1956",
            },
            "evidence_raw": {
                "pharos": {"pharos_tdl": "Tclin", "is_membrane": True, "is_secreted": False},
                "string_db": {"ppi_neighbors": egfr_bundle.ppi_neighbors},
                "open_targets": {
                    "disease_associations": egfr_bundle.disease_associations,
                    "drug_interactions": egfr_bundle.drug_interactions,
                },
                "depmap": {"depmap": egfr_bundle.depmap},
            },
            "errors": [],
        }

        # Node 2: normalize
        state = normalize_agent(state)
        assert state["evidence_bundle"] is not None

        # Node 3: score (no Neo4j driver → PPR = 0)
        state = score_agent(state, config={"configurable": {"neo4j_driver": None}})
        assert "scores" in state
        assert 0.0 <= state["scores"]["overall"] <= 1.0

        # Node 4: explain (no LLM → fallback)
        with patch("config.settings.settings.llm_api_key", ""):
            state = explain_agent(state)

        assert state["report"] is not None
        report = state["report"]
        assert isinstance(report, TargetReport)
        assert report.gene_symbol == "EGFR"
        assert report.pharos_tdl == "Tclin"
        assert report.evidence.has_approved_drug is True
        assert 0.0 <= report.overall_score <= 1.0

    def test_report_serialization(self, egfr_bundle):
        """TargetReport serializes to valid JSON."""
        import json

        report = _make_mock_pipeline_state(egfr_bundle)
        json_str = report.to_json()
        parsed = json.loads(json_str)

        assert parsed["gene_symbol"] == "EGFR"
        assert parsed["overall_score"] == pytest.approx(0.82, abs=1e-4)
        assert "evidence" in parsed
        assert "explanation" in parsed
        assert len(parsed["explanation"]["top_evidence"]) == 3

    def test_report_score_ordering(self, egfr_bundle):
        """EGFR score (Tclin, approved drugs) must exceed Tdark gene score."""
        from scoring.aggregator import compute_all_modality_scores

        egfr_scores = compute_all_modality_scores(ppr_score=0.8, bundle=egfr_bundle)

        # Build a minimal Tdark bundle
        tdark_bundle = EvidenceBundle(
            gene_symbol="FAKE",
            ensembl_id="ENSG00000FAKE",
            pharos_tdl="Tdark",
        )
        tdark_scores = compute_all_modality_scores(ppr_score=0.0, bundle=tdark_bundle)

        assert egfr_scores["overall"] > tdark_scores["overall"], (
            f"EGFR {egfr_scores['overall']:.3f} should beat Tdark {tdark_scores['overall']:.3f}"
        )

    def test_resolve_ids_runs_before_collect_in_graph(self, egfr_bundle):
        """Compiled LangGraph pipeline must resolve ensembl_id before collect_agent calls OpenTargetsCollector."""
        from pipeline.graph import build_pipeline
        import agents.collector as collector_mod

        mygene_resp = MagicMock()
        mygene_resp.raise_for_status = MagicMock()
        mygene_resp.json.return_value = {
            "hits": [
                {
                    "symbol": "EGFR",
                    "ensembl": {"gene": "ENSG00000146648"},
                    "uniprot": {"Swiss-Prot": "P00533"},
                    "entrezgene": 1956,
                }
            ]
        }

        seen_ot_args: list[tuple[str, str]] = []

        def fake_ot_collect(ensembl_id: str, gene_symbol: str):
            seen_ot_args.append((ensembl_id, gene_symbol))
            return {
                "disease_associations": egfr_bundle.disease_associations,
                "drug_interactions": egfr_bundle.drug_interactions,
                "source": "open_targets",
            }

        fake_collectors = {
            "open_targets": MagicMock(collect=fake_ot_collect),
            "string_db": MagicMock(collect=lambda eid, sym: {"ppi_neighbors": egfr_bundle.ppi_neighbors, "source": "string_db"}),
            "dgidb": MagicMock(collect=lambda eid, sym: {"drug_interactions": [], "source": "dgidb"}),
            "pharos": MagicMock(collect=lambda eid, sym: {"pharos_tdl": "Tclin", "is_membrane": True, "is_secreted": False, "source": "pharos"}),
            "depmap": MagicMock(collect=lambda eid, sym: {"depmap": egfr_bundle.depmap, "source": "depmap"}),
            "harmonizome": MagicMock(collect=lambda eid, sym: {"pathways": [], "drug_interactions": [], "gene_family": "Receptor kinases", "source": "harmonizome"}),
        }

        pipeline = build_pipeline()
        with (
            patch("requests.get", return_value=mygene_resp),
            patch.object(collector_mod, "COLLECTORS", fake_collectors),
            patch("config.settings.settings.llm_api_key", ""),
        ):
            final_state = pipeline.invoke(
                {"gene_input": "EGFR", "errors": []},
                config={"configurable": {"neo4j_driver": None}},
            )

        assert seen_ot_args == [("ENSG00000146648", "EGFR")]
        assert final_state["report"] is not None
        assert final_state["report"].ensembl_id == "ENSG00000146648"
        assert final_state["report"].gene_symbol == "EGFR"
