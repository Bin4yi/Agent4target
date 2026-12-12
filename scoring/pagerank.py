"""
Personalized PageRank via Neo4j GDS.

Seeds on known Tclin drug targets (PHAROS) to propagate druggability signal
across the entire PPI network — mathematically equivalent to what DrugnomeAI's
ML model learned, but computed directly on the graph with full interpretability.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from config.settings import settings

if TYPE_CHECKING:
    from neo4j import Driver


GDS_GRAPH_NAME = "ppi-graph"


def get_tclin_seed_nodes(driver: Driver, database: str = "neo4j") -> list[int]:
    """Return list of internal Neo4j node IDs for all Tclin genes."""
    tdl = settings.pagerank_seed_tdl
    query = "MATCH (g:Gene {pharos_tdl: $tdl}) RETURN id(g) AS nid"
    with driver.session(database=database) as session:
        result = session.run(query, tdl=tdl)
        return [int(record["nid"]) for record in result]


def _project_graph(driver: Driver, database: str = "neo4j") -> None:
    """Project the PPI subgraph into GDS memory. Idempotent."""
    check_query = "CALL gds.graph.exists($name) YIELD exists RETURN exists"
    with driver.session(database=database) as session:
        record = session.run(check_query, name=GDS_GRAPH_NAME).single()
        if record and record["exists"]:
            return

    project_query = """
    CALL gds.graph.project(
        $name,
        'Gene',
        {
            INTERACTS_WITH: {
                orientation: 'UNDIRECTED',
                properties: ['confidence']
            }
        }
    )
    YIELD graphName, nodeCount, relationshipCount
    RETURN graphName, nodeCount, relationshipCount
    """
    with driver.session(database=database) as session:
        result = session.run(project_query, name=GDS_GRAPH_NAME).single()
        if result:
            print(
                f"[pagerank] Projected '{GDS_GRAPH_NAME}': "
                f"{result['nodeCount']} nodes, {result['relationshipCount']} edges"
            )


def drop_graph_projection(driver: Driver, database: str = "neo4j") -> None:
    """Drop the in-memory GDS projection (call after scoring to free memory)."""
    try:
        with driver.session(database=database) as session:
            record = session.run(
                "CALL gds.graph.exists($name) YIELD exists RETURN exists",
                name=GDS_GRAPH_NAME,
            ).single()
            if record and record["exists"]:
                session.run(
                    "CALL gds.graph.drop($name) YIELD graphName RETURN graphName",
                    name=GDS_GRAPH_NAME,
                ).consume()
    except Exception as exc:
        print(f"[pagerank] Warning: could not drop GDS projection: {exc}")


def run_ppr(
    ensembl_id: str,
    driver: Driver,
    seed_node_ids: list[int] | None = None,
    database: str = "neo4j",
) -> float:
    """
    Run Personalized PageRank seeded on Tclin targets.

    Returns normalized PPR score (0-1) for the given gene.
    Higher score = more connected to known drug targets in PPI space.
    """
    _project_graph(driver, database)

    if seed_node_ids is None:
        seed_node_ids = get_tclin_seed_nodes(driver, database)

    if not seed_node_ids:
        return 0.0

    # Get the internal node ID for the target gene
    with driver.session(database=database) as session:
        record = session.run(
            "MATCH (g:Gene {ensembl_id: $eid}) RETURN id(g) AS nid",
            eid=ensembl_id,
        ).single()

    if not record:
        return 0.0

    target_node_id = record["nid"]

    ppr_query = """
    CALL gds.pageRank.stream($graph, {
        maxIterations: $iterations,
        dampingFactor: $alpha,
        sourceNodes: $seeds,
        relationshipWeightProperty: 'confidence'
    })
    YIELD nodeId, score
    WHERE nodeId = $target
    RETURN score
    """

    with driver.session(database=database) as session:
        result = session.run(
            ppr_query,
            graph=GDS_GRAPH_NAME,
            iterations=settings.pagerank_iterations,
            alpha=settings.pagerank_alpha,
            seeds=seed_node_ids,
            target=target_node_id,
        ).single()

    if not result:
        return 0.0

    raw_score = float(result["score"])

    # Normalize using the max score across the full graph so the scale is consistent.
    # We run a lightweight top-1 query instead of the hardcoded 0.1 hack.
    max_score = _get_max_ppr_score(driver, seed_node_ids, database)
    if max_score <= 0:
        return 0.0
    return round(min(raw_score / max_score, 1.0), 6)


def _get_max_ppr_score(
    driver: Driver,
    seed_node_ids: list[int],
    database: str = "neo4j",
) -> float:
    """Return the maximum PPR score in the whole graph (used for normalization)."""
    query = """
    CALL gds.pageRank.stream($graph, {
        maxIterations: $iterations,
        dampingFactor: $alpha,
        sourceNodes: $seeds,
        relationshipWeightProperty: 'confidence'
    })
    YIELD score
    RETURN max(score) AS max_score
    """
    try:
        with driver.session(database=database) as session:
            rec = session.run(
                query,
                graph=GDS_GRAPH_NAME,
                iterations=settings.pagerank_iterations,
                alpha=settings.pagerank_alpha,
                seeds=seed_node_ids,
            ).single()
        return float(rec["max_score"]) if rec and rec["max_score"] else 1.0
    except Exception:
        return 1.0


def run_ppr_batch(
    ensembl_ids: list[str],
    driver: Driver,
    seed_node_ids: list[int] | None = None,
    database: str = "neo4j",
) -> dict[str, float]:
    """
    Compute PPR for a batch of genes in one GDS call.
    Returns dict of ensembl_id → normalized score.
    """
    _project_graph(driver, database)

    if seed_node_ids is None:
        seed_node_ids = get_tclin_seed_nodes(driver, database)

    if not seed_node_ids:
        return {eid: 0.0 for eid in ensembl_ids}

    # Fetch all PPR scores
    ppr_query = """
    CALL gds.pageRank.stream($graph, {
        maxIterations: $iterations,
        dampingFactor: $alpha,
        sourceNodes: $seeds,
        relationshipWeightProperty: 'confidence'
    })
    YIELD nodeId, score
    WITH gds.util.asNode(nodeId) AS gene, score
    WHERE gene.ensembl_id IS NOT NULL
    RETURN gene.ensembl_id AS ensembl_id, score
    ORDER BY score DESC
    """

    with driver.session(database=database) as session:
        records = list(session.run(
            ppr_query,
            graph=GDS_GRAPH_NAME,
            iterations=settings.pagerank_iterations,
            alpha=settings.pagerank_alpha,
            seeds=seed_node_ids,
        ))

    if not records:
        return {eid: 0.0 for eid in ensembl_ids}

    # Normalize: divide by max score in the entire graph
    all_scores = {r["ensembl_id"]: float(r["score"]) for r in records}
    max_score = max(all_scores.values()) if all_scores else 1.0
    if max_score == 0:
        max_score = 1.0

    normalized = {eid: all_scores.get(eid, 0.0) / max_score for eid in ensembl_ids}
    return normalized
