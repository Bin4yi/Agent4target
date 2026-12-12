"""
Single-gene and batch orchestrator.
Wires together the LangGraph pipeline with Neo4j driver and Redis cache.
"""
from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Any

from config.settings import settings
from schema.report import TargetReport
from scoring.pagerank import get_tclin_seed_nodes
from .cache import RedisCache
from .graph import build_pipeline
from .health import check_all


class Orchestrator:
    def __init__(self):
        check_all(raise_on_failure=True)
        from neo4j import GraphDatabase
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
        self.cache = RedisCache()
        self.pipeline = build_pipeline()
        self._seed_node_ids: list[int] | None = None

    @property
    def seed_node_ids(self) -> list[int]:
        if self._seed_node_ids is None:
            try:
                self._seed_node_ids = get_tclin_seed_nodes(self.driver)
            except Exception:
                self._seed_node_ids = []
        return self._seed_node_ids

    def _config(self) -> dict:
        return {
            "configurable": {
                "neo4j_driver": self.driver,
                "seed_node_ids": self.seed_node_ids,
            }
        }

    def run(self, gene_input: str) -> TargetReport:
        """Score a single gene. Returns TargetReport."""
        initial_state = {
            "gene_input": gene_input,
            "errors": [],
        }
        final_state = self.pipeline.invoke(initial_state, config=self._config())
        report = final_state.get("report")
        if report is None:
            raise RuntimeError(
                f"Pipeline failed for '{gene_input}'. Errors: {final_state.get('errors', [])}"
            )
        return report

    def run_batch(
        self,
        gene_list: list[str],
        output_path: Path | None = None,
        max_workers: int = 4,
    ) -> list[TargetReport]:
        """
        Score a list of genes in parallel.
        Optionally writes results to a JSON file.
        """
        reports = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self.run, gene): gene for gene in gene_list}
            for future in concurrent.futures.as_completed(futures):
                gene = futures[future]
                try:
                    report = future.result()
                    reports.append(report)
                    print(f"[orchestrator] {gene}: overall={report.overall_score:.3f}")
                except Exception as exc:
                    print(f"[orchestrator] ERROR {gene}: {exc}")

        # Sort by overall score descending
        reports.sort(key=lambda r: r.overall_score, reverse=True)

        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            data = [r.model_dump(mode="json") for r in reports]
            output_path.write_text(json.dumps(data, indent=2))
            print(f"[orchestrator] Wrote {len(reports)} reports → {output_path}")

        return reports

    def close(self):
        self.driver.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
