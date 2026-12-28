"""Minimal frozen Cell Ontology DAG interface used by scRIVE."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterable, Mapping


def normalize_cl_id(value: str) -> str:
    text = str(value)
    if text.startswith("http://purl.obolibrary.org/obo/CL_"):
        return "CL:" + text.rsplit("CL_", 1)[1]
    if text.startswith("CL_"):
        return "CL:" + text[3:]
    return text


class CellOntology:
    """An is-a DAG with deterministic ancestor and anchor operations."""

    def __init__(
        self,
        *,
        parents: Mapping[str, Iterable[str]],
        labels: Mapping[str, str] | None = None,
        root: str = "CL:0000000",
    ) -> None:
        nodes = {normalize_cl_id(root)}
        normalized_parents: dict[str, frozenset[str]] = {}
        for child, raw_parents in parents.items():
            child_id = normalize_cl_id(child)
            parent_ids = frozenset(normalize_cl_id(parent) for parent in raw_parents)
            normalized_parents[child_id] = parent_ids
            nodes.add(child_id)
            nodes.update(parent_ids)
        self.root = normalize_cl_id(root)
        self.nodes = frozenset(nodes)
        self.parents = {
            node: normalized_parents.get(node, frozenset()) for node in self.nodes
        }
        children: dict[str, set[str]] = defaultdict(set)
        for child, parent_ids in self.parents.items():
            for parent in parent_ids:
                children[parent].add(child)
        self.children = {
            node: frozenset(children.get(node, set())) for node in self.nodes
        }
        self.labels = {
            normalize_cl_id(node): str(label) for node, label in (labels or {}).items()
        }
        self._validate_dag()
        self.depth = self._maximum_depths()

    @classmethod
    def from_obographs_json(cls, path: Path | str) -> "CellOntology":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        graph = payload["graphs"][0]
        labels = {
            normalize_cl_id(node["id"]): node.get("lbl", normalize_cl_id(node["id"]))
            for node in graph.get("nodes", [])
            if "id" in node
        }
        parents: dict[str, set[str]] = defaultdict(set)
        for edge in graph.get("edges", []):
            if edge.get("pred") == "is_a":
                parents[normalize_cl_id(edge["sub"])].add(normalize_cl_id(edge["obj"]))
        return cls(parents=parents, labels=labels)

    def _validate_dag(self) -> None:
        indegree = {node: len(self.parents[node]) for node in self.nodes}
        queue = deque(sorted(node for node, degree in indegree.items() if degree == 0))
        visited = 0
        while queue:
            parent = queue.popleft()
            visited += 1
            for child in sorted(self.children[parent]):
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        if visited != len(self.nodes):
            raise ValueError("Ontology is not a directed acyclic graph.")

    def _maximum_depths(self) -> dict[str, int]:
        depths = {node: -1 for node in self.nodes}
        depths[self.root] = 0
        unresolved = set(self.nodes)
        for _ in range(len(self.nodes) + 1):
            changed = False
            for node in tuple(unresolved):
                if node == self.root:
                    unresolved.discard(node)
                    continue
                parent_depths = [depths[parent] for parent in self.parents[node] if depths[parent] >= 0]
                if parent_depths:
                    depths[node] = max(parent_depths) + 1
                    unresolved.discard(node)
                    changed = True
            if not changed:
                break
        return depths

    def require_node(self, node: str) -> str:
        node_id = normalize_cl_id(node)
        if node_id not in self.nodes:
            raise KeyError(f"Ontology node not found: {node_id}")
        return node_id

    def ancestors(self, node: str, *, include_self: bool = True) -> frozenset[str]:
        node_id = self.require_node(node)
        seen = {node_id} if include_self else set()
        queue = deque(self.parents[node_id])
        while queue:
            parent = queue.popleft()
            if parent in seen:
                continue
            seen.add(parent)
            queue.extend(self.parents[parent])
        return frozenset(seen)

    def descendants(self, node: str, *, include_self: bool = True) -> frozenset[str]:
        node_id = self.require_node(node)
        seen = {node_id} if include_self else set()
        queue = deque(self.children[node_id])
        while queue:
            child = queue.popleft()
            if child in seen:
                continue
            seen.add(child)
            queue.extend(self.children[child])
        return frozenset(seen)

    def is_descendant(self, child: str, ancestor: str, *, allow_equal: bool = True) -> bool:
        child_id = self.require_node(child)
        ancestor_id = self.require_node(ancestor)
        if allow_equal and child_id == ancestor_id:
            return True
        return ancestor_id in self.ancestors(child_id, include_self=False)

    def deepest_common_ancestor(self, nodes: Iterable[str]) -> str:
        node_ids = [self.require_node(node) for node in nodes]
        if not node_ids:
            raise ValueError("At least one ontology node is required.")
        common = set(self.ancestors(node_ids[0]))
        for node in node_ids[1:]:
            common.intersection_update(self.ancestors(node))
        if not common:
            raise ValueError("Nodes have no common ancestor in the frozen graph.")
        return min(common, key=lambda node: (-self.depth.get(node, -1), node))

    def credible_anchor(
        self,
        leaf_probabilities: Mapping[str, float],
        *,
        credible_mass: float,
    ) -> str:
        if not 0 < credible_mass <= 1:
            raise ValueError("credible_mass must be in (0, 1].")
        masses = defaultdict(float)
        total = 0.0
        for node, probability in leaf_probabilities.items():
            value = float(probability)
            if value < 0:
                raise ValueError("Probabilities must be non-negative.")
            node_id = self.require_node(node)
            total += value
            for ancestor in self.ancestors(node_id):
                masses[ancestor] += value
        if total <= 0:
            raise ValueError("At least one positive probability is required.")
        threshold = credible_mass * total
        eligible = [node for node, mass in masses.items() if mass + 1e-12 >= threshold]
        return min(eligible, key=lambda node: (-self.depth.get(node, -1), node))

