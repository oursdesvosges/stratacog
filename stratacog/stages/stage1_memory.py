"""Stage 1: Dual P-Graph Associative Memory (inspired by Paul Jorion's ANELLA / P-graph, 1989), Hebbian Assemblies, and 3-Part Pushdown Store."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import hashlib
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple
import numpy as np


class DualTopologyConstraintError(ValueError):
    """Raised when a cell body attempts to carry more than one distinct lexical signifier."""


class LexicalType(str, Enum):
    CONTENT = "content"
    SYNCATEGOREM = "syncategorem"


DEFAULT_SYNCATEGOREMS = frozenset(
    {
        "est", "sont", "un", "une", "des", "le", "la", "les", "de", "du",
        "a", "au", "aux", "et", "ou", "si", "donc", "car", "mais", "comme",
        "avec", "sans", "ne", "pas", "par", "pour", "tous", "toutes", "chaque",
        "is", "are", "an", "the", "of", "and", "or", "if", "then", "with", "via",
    }
)


def classify_lexical_token(token: str) -> LexicalType:
    norm = token.strip().lower()
    if norm in DEFAULT_SYNCATEGOREMS:
        return LexicalType.SYNCATEGOREM
    return LexicalType.CONTENT


@dataclass
class SignifierEdge:
    """Outgoing axonal branch carrying the cell body's single signifier to a target node."""

    source_node_id: int
    target_node_id: int
    signifier: str
    semantic_relation: str
    syncategorem: str
    base_tension: float
    compatibility_weight: float = 1.0
    discharge_penalty: float = 0.0
    utility_score: float = 1.0
    usage_count: int = 0
    is_functional: bool = True


@dataclass
class RelationNode:
    """
    Neuronal cell body representing a relation hub.
    Strict invariant: a cell body never carries more than one distinct lexical signifier
    on its outgoing axonal branches.
    """

    node_id: int
    relation_label: str
    carried_signifier: Optional[str] = None
    outgoing: List[SignifierEdge] = field(default_factory=list)

    def add_outgoing_edge(self, edge: SignifierEdge, max_out_degree: int) -> Optional[SignifierEdge]:
        if not edge.signifier or not edge.signifier.strip():
            raise ValueError("Signifier on outgoing edge must be non-empty.")
        if classify_lexical_token(edge.signifier) == LexicalType.SYNCATEGOREM:
            raise ValueError(f"Syncategorem '{edge.signifier}' cannot be a primary carried signifier.")

        if self.carried_signifier is None:
            self.carried_signifier = edge.signifier
        elif self.carried_signifier != edge.signifier:
            raise DualTopologyConstraintError(
                f"Cell body {self.node_id} already carries signifier '{self.carried_signifier}'; "
                f"cannot attach distinct signifier '{edge.signifier}'."
            )

        for existing in self.outgoing:
            if (
                existing.target_node_id == edge.target_node_id
                and existing.semantic_relation == edge.semantic_relation
                and existing.syncategorem == edge.syncategorem
            ):
                existing.base_tension = min(existing.base_tension, edge.base_tension)
                existing.utility_score = max(existing.utility_score, edge.utility_score)
                existing.is_functional = existing.is_functional or edge.is_functional
                return None

        evicted: Optional[SignifierEdge] = None
        if len(self.outgoing) >= max_out_degree:
            worst_idx = max(
                range(len(self.outgoing)),
                key=lambda i: (
                    1 if not self.outgoing[i].is_functional else 0,
                    -self.outgoing[i].utility_score,
                    self.outgoing[i].base_tension,
                ),
            )
            evicted = self.outgoing.pop(worst_idx)

        self.outgoing.append(edge)
        return evicted


@dataclass(frozen=True)
class GrowthSnapshot:
    step: int
    event: str
    num_nodes: int
    num_edges: int
    theoretical_unpruned_edges: int
    max_observed_out_degree: int
    avg_out_degree: float
    pruned_total: int


class DualGrowthMonitor:
    """Tracks dual-edge growth on every insertion and pruning cycle with bounded history."""

    def __init__(self, max_history: int = 512) -> None:
        self.history: Deque[GrowthSnapshot] = deque(maxlen=max(16, int(max_history)))
        self._step = 0

    def record(
        self,
        event: str,
        nodes: Sequence[RelationNode],
        theoretical_unpruned_edges: int,
        pruned_total: int,
    ) -> GrowthSnapshot:
        num_nodes = len(nodes)
        out_degrees = [len(n.outgoing) for n in nodes]
        num_edges = sum(out_degrees)
        max_deg = max(out_degrees) if out_degrees else 0
        return self.record_counts(
            event=event,
            num_nodes=num_nodes,
            num_edges=num_edges,
            max_deg=max_deg,
            theoretical_unpruned_edges=theoretical_unpruned_edges,
            pruned_total=pruned_total,
        )

    def record_counts(
        self,
        event: str,
        num_nodes: int,
        num_edges: int,
        max_deg: int,
        theoretical_unpruned_edges: int,
        pruned_total: int,
    ) -> GrowthSnapshot:
        self._step += 1
        avg_deg = num_edges / max(1, num_nodes)
        snap = GrowthSnapshot(
            step=self._step,
            event=event,
            num_nodes=num_nodes,
            num_edges=num_edges,
            theoretical_unpruned_edges=theoretical_unpruned_edges,
            max_observed_out_degree=max_deg,
            avg_out_degree=avg_deg,
            pruned_total=pruned_total,
        )
        self.history.append(snap)
        return snap


@dataclass(frozen=True)
class SyllogisticInference:
    premise_a: str
    middle_term: str
    conclusion_b: str
    relation_chain: Tuple[str, str]


@dataclass(frozen=True)
class PropagationTrace:
    stimulus: str
    path_signifiers: Tuple[str, ...]
    node_ids: Tuple[int, ...]
    relations_used: Tuple[str, ...]
    syncategorems_used: Tuple[str, ...]
    tensions: Tuple[float, ...]
    discharged_words: Tuple[str, ...]
    syllogistic_inferences: Tuple[SyllogisticInference, ...]


class DualPGraphANELLA:
    """
    Pure dual P-Graph associative engine:
    - Nodes = relation cell bodies, outgoing edges = signifiers (max 1 distinct signifier/cell body)
    - Winner-take-all argmin(V_affect) propagation + post-utterance affect devaluation
    - Selective pruning + outgoing degree ceiling
    """

    def __init__(
        self,
        max_out_degree: int = 8,
        discharge_rate: float = 0.45,
        edge_discharge_step: float = 0.55,
        initial_content_affect: float = 0.85,
    ) -> None:
        if max_out_degree < 2:
            raise ValueError("max_out_degree must be >= 2.")
        self.max_out_degree = int(max_out_degree)
        self.discharge_rate = float(discharge_rate)
        self.edge_discharge_step = float(edge_discharge_step)
        self.initial_content_affect = float(initial_content_affect)

        self.nodes: Dict[int, RelationNode] = {}
        self.signifier_to_node: Dict[str, int] = {}
        self.lexical_registry: Dict[str, LexicalType] = {}
        self.word_affect_charge: Dict[str, float] = {}
        self.syncategorem_compatibility: Dict[str, float] = {
            "est": 0.95,
            "is": 0.95,
            "a": 0.95,
            "un": 0.92,
            "une": 0.92,
            "le": 0.90,
            "la": 0.90,
            "the": 0.90,
            "donc": 1.00,
            "then": 1.00,
            "implique": 1.00,
            "et": 0.95,
            "and": 0.95,
            "ou": 0.90,
            "or": 0.90,
            "si": 0.92,
            "if": 0.92,
            "via": 0.90,
            "avec": 0.85,
            "with": 0.85,
            "sans": 0.70,
        }

        self._next_node_id = 1
        self._edge_count = 0
        self._max_out_degree_seen = 0
        self._theoretical_unpruned_edges = 0
        self._pruned_total = 0
        self._pruned_edges_log: List[Tuple[str, str, str]] = []
        self.growth_monitor = DualGrowthMonitor()

    def register_word(self, word: str, initial_affect: Optional[float] = None) -> LexicalType:
        norm = word.strip().lower()
        if not norm:
            raise ValueError("Word cannot be empty.")
        ltype = classify_lexical_token(norm)
        self.lexical_registry[norm] = ltype
        if ltype == LexicalType.CONTENT:
            if norm not in self.word_affect_charge:
                val = self.initial_content_affect if initial_affect is None else float(initial_affect)
                self.word_affect_charge[norm] = max(0.0, min(1.0, val))
        else:
            self.word_affect_charge[norm] = 0.0
        return ltype

    def _get_or_create_signifier_node(self, signifier: str, relation_label: str = "rel") -> RelationNode:
        norm = signifier.strip().lower()
        ltype = self.register_word(norm)
        if ltype != LexicalType.CONTENT:
            raise ValueError(f"Expected content word as node signifier, got syncategorem '{norm}'.")
        if norm in self.signifier_to_node:
            return self.nodes[self.signifier_to_node[norm]]
        nid = self._next_node_id
        self._next_node_id += 1
        node = RelationNode(node_id=nid, relation_label=relation_label, carried_signifier=norm)
        self.nodes[nid] = node
        self.signifier_to_node[norm] = nid
        return node

    def add_proposition(
        self,
        subject: str,
        relation: str,
        obj: str,
        syncategorem: str = "est",
        base_tension: float = 0.25,
        utility_score: float = 1.0,
        is_functional: bool = True,
    ) -> SignifierEdge:
        subj = subject.strip().lower()
        target = obj.strip().lower()
        rel = relation.strip().lower()
        sync = syncategorem.strip().lower()
        if not subj or not target or not rel or not sync:
            raise ValueError("subject, relation, obj, and syncategorem must be non-empty.")
        if subj == target:
            raise ValueError("Self-loop proposition is prohibited.")

        self.register_word(sync)
        src_node = self._get_or_create_signifier_node(subj, relation_label=rel)
        dst_node = self._get_or_create_signifier_node(target, relation_label="term")

        compat = self.syncategorem_compatibility.get(sync, 0.85)
        edge = SignifierEdge(
            source_node_id=src_node.node_id,
            target_node_id=dst_node.node_id,
            signifier=subj,
            semantic_relation=rel,
            syncategorem=sync,
            base_tension=max(0.01, float(base_tension)),
            compatibility_weight=compat,
            utility_score=max(0.0, float(utility_score)),
            is_functional=bool(is_functional),
        )

        self._theoretical_unpruned_edges += 1 + min(len(self.nodes), len(src_node.outgoing) + len(dst_node.outgoing))
        evicted = src_node.add_outgoing_edge(edge, max_out_degree=self.max_out_degree)
        if evicted is not None:
            self._pruned_total += 1
        else:
            self._edge_count += 1
        if len(src_node.outgoing) > self._max_out_degree_seen:
            self._max_out_degree_seen = len(src_node.outgoing)

        self.growth_monitor.record_counts(
            event=f"insert:{subj}->{target}",
            num_nodes=len(self.nodes),
            num_edges=self._edge_count,
            max_deg=self._max_out_degree_seen,
            theoretical_unpruned_edges=self._theoretical_unpruned_edges,
            pruned_total=self._pruned_total,
        )
        return edge

    def compute_edge_tension(self, edge: SignifierEdge) -> float:
        dst_node = self.nodes[edge.target_node_id]
        dst_word = dst_node.carried_signifier or ""
        dst_charge = self.word_affect_charge.get(dst_word, 0.0)
        sync_mod = 1.0 / max(0.2, edge.compatibility_weight)
        functional_penalty = 0.0 if edge.is_functional else 1.5
        return (
            edge.base_tension * sync_mod
            + (1.0 - dst_charge)
            + edge.discharge_penalty
            + functional_penalty
        )

    def _discharge_content_word(self, word: str, edge: Optional[SignifierEdge]) -> None:
        if self.lexical_registry.get(word) == LexicalType.CONTENT:
            cur = self.word_affect_charge.get(word, 0.0)
            self.word_affect_charge[word] = max(0.0, cur - self.discharge_rate)
        if edge is not None:
            edge.discharge_penalty += self.edge_discharge_step
            edge.usage_count += 1

    def recharge_affect(self, factor: float = 0.5) -> None:
        f = max(0.0, min(1.0, float(factor)))
        for w, ltype in self.lexical_registry.items():
            if ltype == LexicalType.CONTENT:
                cur = self.word_affect_charge.get(w, 0.0)
                self.word_affect_charge[w] = cur + f * (self.initial_content_affect - cur)
        for node in self.nodes.values():
            for edge in node.outgoing:
                edge.discharge_penalty *= (1.0 - f)

    def propagate(self, stimulus_word: str, max_steps: int = 5) -> PropagationTrace:
        start = stimulus_word.strip().lower()
        if start not in self.signifier_to_node:
            raise KeyError(f"Unknown concept '{stimulus_word}'.")

        curr_node = self.nodes[self.signifier_to_node[start]]
        path_words: List[str] = [curr_node.carried_signifier or start]
        node_ids: List[int] = [curr_node.node_id]
        relations: List[str] = []
        syncs: List[str] = []
        tensions: List[float] = []
        discharged: List[str] = []
        visited_nodes = {curr_node.node_id}

        self._discharge_content_word(path_words[0], None)
        discharged.append(path_words[0])

        for _ in range(max_steps):
            candidates = [
                e for e in curr_node.outgoing if e.target_node_id not in visited_nodes
            ]
            if not candidates:
                break

            scored = [(self.compute_edge_tension(e), idx, e) for idx, e in enumerate(candidates)]
            scored.sort(key=lambda item: (item[0], item[1]))
            best_tension, _, best_edge = scored[0]

            next_node = self.nodes[best_edge.target_node_id]
            next_word = next_node.carried_signifier or ""
            path_words.append(next_word)
            node_ids.append(next_node.node_id)
            relations.append(best_edge.semantic_relation)
            syncs.append(best_edge.syncategorem)
            tensions.append(float(best_tension))

            self._discharge_content_word(next_word, best_edge)
            discharged.append(next_word)

            visited_nodes.add(next_node.node_id)
            curr_node = next_node

        inferences: List[SyllogisticInference] = []
        for idx in range(len(path_words) - 2):
            inferences.append(
                SyllogisticInference(
                    premise_a=path_words[idx],
                    middle_term=path_words[idx + 1],
                    conclusion_b=path_words[idx + 2],
                    relation_chain=(relations[idx], relations[idx + 1]),
                )
            )

        return PropagationTrace(
            stimulus=start,
            path_signifiers=tuple(path_words),
            node_ids=tuple(node_ids),
            relations_used=tuple(relations),
            syncategorems_used=tuple(syncs),
            tensions=tuple(tensions),
            discharged_words=tuple(discharged),
            syllogistic_inferences=tuple(inferences),
        )

    def prune(self, min_utility: float = 0.30, max_base_tension: float = 0.85) -> int:
        removed = 0
        for node in self.nodes.values():
            kept: List[SignifierEdge] = []
            for edge in node.outgoing:
                if (not edge.is_functional) or (edge.utility_score < min_utility) or (edge.base_tension > max_base_tension):
                    removed += 1
                    dst_word = self.nodes[edge.target_node_id].carried_signifier or ""
                    self._pruned_edges_log.append((node.carried_signifier or "", edge.semantic_relation, dst_word))
                else:
                    kept.append(edge)
            node.outgoing = kept
        self._edge_count = max(0, self._edge_count - removed)
        self._max_out_degree_seen = max((len(n.outgoing) for n in self.nodes.values()), default=0)
        self._pruned_total += removed
        self.growth_monitor.record_counts(
            event=f"prune:{removed}",
            num_nodes=len(self.nodes),
            num_edges=self._edge_count,
            max_deg=self._max_out_degree_seen,
            theoretical_unpruned_edges=self._theoretical_unpruned_edges,
            pruned_total=self._pruned_total,
        )
        return removed

    def total_edges(self) -> int:
        return sum(len(n.outgoing) for n in self.nodes.values())

    def get_activation_vector(self, dim: int = 64) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float64)
        for word, charge in self.word_affect_charge.items():
            if self.lexical_registry.get(word) != LexicalType.CONTENT:
                continue
            digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[slot] += sign * (0.2 + charge)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def export_graph_state(self) -> Dict[str, Any]:
        """Export graph nodes, active edges, pruned edges, and affect charges for plotting/reports."""
        nodes_out = [
            {
                "node_id": nid,
                "signifier": node.carried_signifier,
                "affect_charge": round(self.word_affect_charge.get(node.carried_signifier or "", 0.0), 4),
                "out_degree": len(node.outgoing),
            }
            for nid, node in sorted(self.nodes.items())
        ]
        edges_out = []
        for node in self.nodes.values():
            for e in node.outgoing:
                edges_out.append(
                    {
                        "source": node.carried_signifier,
                        "target": self.nodes[e.target_node_id].carried_signifier,
                        "relation": e.semantic_relation,
                        "syncategorem": e.syncategorem,
                        "base_tension": e.base_tension,
                        "effective_tension": round(self.compute_edge_tension(e), 4),
                        "usage_count": e.usage_count,
                    }
                )
        return {
            "nodes": nodes_out,
            "edges": edges_out,
            "pruned_edges": list(self._pruned_edges_log),
            "content_affect_charges": {
                w: round(v, 4)
                for w, v in sorted(self.word_affect_charge.items())
                if self.lexical_registry.get(w) == LexicalType.CONTENT
            },
        }


def verify_single_signifier_invariant(pgraph: DualPGraphANELLA, anchor_word: Optional[str] = None) -> bool:
    """Verify the Dual P-Graph strict 1-signifier-per-cell-body invariant across nodes and edges."""
    if not pgraph.signifier_to_node and not pgraph.nodes:
        return True

    for nid, node in pgraph.nodes.items():
        sig = node.carried_signifier
        if not sig or pgraph.signifier_to_node.get(sig) != nid:
            return False
        if len(node.outgoing) > pgraph.max_out_degree:
            return False
        for edge in node.outgoing:
            if edge.signifier != sig:
                return False

    if anchor_word is not None:
        key = anchor_word.strip().lower()
        if key not in pgraph.signifier_to_node:
            return False
        probe_nodes = [pgraph.nodes[pgraph.signifier_to_node[key]]]
    else:
        probe_nodes = list(pgraph.nodes.values())

    for node in probe_nodes:
        intruder = f"__intruder_{node.node_id}__"
        try:
            node.add_outgoing_edge(
                SignifierEdge(node.node_id, node.node_id, intruder, "probe", "est", 0.5),
                max_out_degree=pgraph.max_out_degree,
            )
            return False
        except DualTopologyConstraintError:
            continue
    return True


class GlobalThresholdRegulator:
    """Global inhibitory threshold regulator preventing runaway assembly fusion."""

    def __init__(
        self,
        target_active: int,
        max_active: int,
        base_threshold: float = 2.0,
        gain: float = 0.65,
        relative_floor: float = 0.40,
    ) -> None:
        if target_active < 1 or max_active < target_active:
            raise ValueError("Require 1 <= target_active <= max_active.")
        if base_threshold < 0.0 or gain < 0.0:
            raise ValueError("base_threshold and gain must be >= 0.")
        self.target_active = int(target_active)
        self.max_active = int(max_active)
        self.base_threshold = float(base_threshold)
        self.gain = float(gain)
        self.relative_floor = float(relative_floor)

    def apply(
        self,
        potentials: np.ndarray,
        alive_mask: np.ndarray,
        prev_active_count: int = 0,
    ) -> Tuple[np.ndarray, float]:
        eff = np.where(alive_mask, potentials, -np.inf)
        max_pot = float(np.max(eff))
        if not np.isfinite(max_pot) or max_pot <= self.base_threshold:
            return np.zeros(potentials.shape, dtype=np.float64), self.base_threshold

        overload = max(0, int(prev_active_count) - self.target_active)
        theta = max(
            self.base_threshold + self.gain * overload,
            self.relative_floor * max_pot,
        )

        active_idx = np.flatnonzero(eff >= theta)
        if active_idx.size > self.max_active:
            top_k = np.argsort(eff[active_idx])[-self.max_active :]
            chosen = active_idx[top_k]
            theta = float(np.min(eff[chosen]))
            out = np.zeros(potentials.shape, dtype=np.float64)
            out[chosen] = 1.0
            return out, theta

        out = np.zeros(potentials.shape, dtype=np.float64)
        out[active_idx] = 1.0
        return out, theta


@dataclass(frozen=True)
class IgnitionMetrics:
    label: str
    intact_recall: float
    precision: float
    jaccard: float
    active_count: int
    intact_target_count: int
    converged: bool
    steps: int


class HebbianAssemblyNetwork:
    """Hebbian-associative network with 3-term rule (+w1, -w2, -w3) and threshold regulation."""

    def __init__(
        self,
        n_neurons: int = 300,
        assembly_size: int = 30,
        w1: float = 1.0,
        w2: float = 0.22,
        w3: float = 0.22,
        seed: int = 7,
    ) -> None:
        if n_neurons < 20 or assembly_size < 4 or assembly_size >= n_neurons // 2:
            raise ValueError("Invalid network or assembly dimensions.")
        if not (w1 > w2 > 0.0 and w1 > w3 > 0.0):
            raise ValueError("3-term rule requires w1 > w2 > 0 and w1 > w3 > 0.")

        self.n_neurons = int(n_neurons)
        self.assembly_size = int(assembly_size)
        self.w1 = float(w1)
        self.w2 = float(w2)
        self.w3 = float(w3)
        self.rng = np.random.default_rng(seed)

        self.W = np.zeros((self.n_neurons, self.n_neurons), dtype=np.float64)
        self.alive_mask = np.ones(self.n_neurons, dtype=bool)
        self.assemblies: Dict[str, np.ndarray] = {}
        self.regulator = GlobalThresholdRegulator(
            target_active=self.assembly_size,
            max_active=self.assembly_size,
            base_threshold=2.0,
            gain=0.75,
            relative_floor=0.42,
        )

    def _apply_three_term_rule(self, pattern: np.ndarray) -> None:
        x = pattern.astype(np.float64)
        inactive = 1.0 - x
        dw = (
            self.w1 * np.outer(x, x)
            - self.w2 * np.outer(x, inactive)
            - self.w3 * np.outer(inactive, x)
        )
        np.fill_diagonal(dw, 0.0)
        self.W += dw

    def store_assembly(self, label: str, pattern: Optional[Sequence[float] | np.ndarray] = None) -> np.ndarray:
        if not label or not label.strip():
            raise ValueError("Assembly label must be non-empty.")
        if pattern is None:
            idx = self.rng.choice(self.n_neurons, size=self.assembly_size, replace=False)
            vec = np.zeros(self.n_neurons, dtype=np.float64)
            vec[idx] = 1.0
        else:
            vec = np.asarray(pattern, dtype=np.float64)
            if vec.shape != (self.n_neurons,):
                raise ValueError(f"pattern must have shape ({self.n_neurons},).")
            vec = (vec > 0.5).astype(np.float64)
            if int(np.sum(vec)) == 0:
                raise ValueError("pattern must contain at least one active neuron.")

        self.assemblies[label] = vec.copy()
        self._apply_three_term_rule(vec)
        return vec.copy()

    def lesion_neurons(self, fraction: float, seed: Optional[int] = None) -> int:
        if not (0.0 <= fraction < 1.0):
            raise ValueError("Lesion fraction must be in [0.0, 1.0).")
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        target_dead = int(round(fraction * self.n_neurons))
        currently_dead = int(np.sum(~self.alive_mask))
        to_kill = max(0, target_dead - currently_dead)
        alive_idx = np.flatnonzero(self.alive_mask)
        if to_kill > 0 and alive_idx.size > 0:
            chosen = rng.choice(alive_idx, size=min(to_kill, alive_idx.size), replace=False)
            self.alive_mask[chosen] = False
        return int(np.sum(~self.alive_mask))

    def stimulate_and_converge(
        self,
        cue: np.ndarray,
        max_steps: int = 12,
        threshold_shift: float = 0.0,
    ) -> Tuple[np.ndarray, bool, int]:
        state = (np.asarray(cue, dtype=np.float64) > 0.5).astype(np.float64)
        state *= self.alive_mask.astype(np.float64)
        prev_active = int(np.sum(state))

        old_base = self.regulator.base_threshold
        self.regulator.base_threshold = max(0.0, old_base + threshold_shift)
        try:
            for step in range(1, max_steps + 1):
                potentials = self.W @ state
                next_state, _ = self.regulator.apply(potentials, self.alive_mask, prev_active)
                prev_active = int(np.sum(next_state))
                if np.array_equal(next_state, state):
                    return next_state, True, step
                state = next_state
            return state, False, max_steps
        finally:
            self.regulator.base_threshold = old_base

    def evaluate_partial_ignition(
        self,
        label: str,
        cue_fraction: float = 0.70,
        seed: Optional[int] = None,
    ) -> IgnitionMetrics:
        if label not in self.assemblies:
            raise KeyError(f"Unknown assembly '{label}'.")
        if not (0.0 < cue_fraction <= 1.0):
            raise ValueError("cue_fraction must be in (0, 1].")

        rng = np.random.default_rng(seed) if seed is not None else self.rng
        target = self.assemblies[label]
        intact_target = target * self.alive_mask.astype(np.float64)
        intact_idx = np.flatnonzero(intact_target > 0.5)
        if intact_idx.size == 0:
            return IgnitionMetrics(label, 0.0, 0.0, 0.0, 0, 0, True, 0)

        cue_k = max(1, int(round(cue_fraction * intact_idx.size)))
        chosen = rng.choice(intact_idx, size=cue_k, replace=False)
        cue = np.zeros(self.n_neurons, dtype=np.float64)
        cue[chosen] = 1.0

        settled, converged, steps = self.stimulate_and_converge(cue)
        tp = float(np.sum((settled > 0.5) & (intact_target > 0.5)))
        active_cnt = int(np.sum(settled > 0.5))
        intact_cnt = int(intact_idx.size)
        union_cnt = float(np.sum((settled > 0.5) | (intact_target > 0.5)))

        recall = tp / max(1.0, float(intact_cnt))
        precision = tp / max(1.0, float(active_cnt))
        jaccard = tp / max(1.0, union_cnt)
        return IgnitionMetrics(
            label=label,
            intact_recall=recall,
            precision=precision,
            jaccard=jaccard,
            active_count=active_cnt,
            intact_target_count=intact_cnt,
            converged=converged,
            steps=steps,
        )


@dataclass(frozen=True)
class PopResult:
    symbol: str
    confidence: float
    recovered_r_prev: np.ndarray
    settled_state: np.ndarray
    iterations: int


class PushdownAttractorStore:
    """
    Three-part attractor pushdown store (Left | Center | Right).
    Each token occurrence is memorized as a triplet (r_{k-1}, X, r_k) in a
    3-term Hebbian correlation matrix with no Python symbol stack list.
    """

    def __init__(
        self,
        zone_size: int = 240,
        zone_active: int = 32,
        w1: float = 1.0,
        w2: float = 0.24,
        w3: float = 0.24,
        seed: int = 19,
    ) -> None:
        if zone_size < 40 or zone_active < 6 or zone_active >= zone_size // 2:
            raise ValueError("Invalid zone dimensions.")
        if not (w1 > w2 > 0.0 and w1 > w3 > 0.0):
            raise ValueError("3-term rule requires w1 > w2 > 0 and w1 > w3 > 0.")

        self.zone_size = int(zone_size)
        self.zone_active = int(zone_active)
        self.total_neurons = 3 * self.zone_size
        self.w1 = float(w1)
        p_zone = float(self.zone_active) / float(self.zone_size)
        cov_cap = 0.90 * (p_zone / max(1e-6, 1.0 - p_zone)) * self.w1
        self.w2 = min(float(w2), cov_cap)
        self.w3 = min(float(w3), cov_cap)
        self.rng = np.random.default_rng(seed)

        self.L = slice(0, self.zone_size)
        self.C = slice(self.zone_size, 2 * self.zone_size)
        self.R = slice(2 * self.zone_size, 3 * self.zone_size)

        self.W = np.zeros((self.total_neurons, self.total_neurons), dtype=np.float64)
        self.alive_mask = np.ones(self.total_neurons, dtype=bool)

        self.zone_regulator = GlobalThresholdRegulator(
            target_active=self.zone_active,
            max_active=self.zone_active,
            base_threshold=1.5,
            gain=0.75,
            relative_floor=0.45,
        )

        self.symbol_codes: Dict[str, np.ndarray] = {}
        self._max_issued_tags = max(128, 2 * self.zone_size)
        self._issued_tags: Deque[np.ndarray] = deque(maxlen=self._max_issued_tags)
        self._issued_tags_mat: Optional[np.ndarray] = None

        self.r_bottom = self._generate_sparse_tag(max_overlap=0)
        self.current_top_r = self.r_bottom.copy()

    def _register_issued_tag(self, vec: np.ndarray) -> None:
        cp = vec.copy()
        self._issued_tags.append(cp)
        if self._issued_tags_mat is None:
            self._issued_tags_mat = cp[None, :]
        elif self._issued_tags_mat.shape[0] >= self._max_issued_tags:
            self._issued_tags_mat = np.vstack((self._issued_tags_mat[1:], cp[None, :]))
        else:
            self._issued_tags_mat = np.vstack((self._issued_tags_mat, cp[None, :]))

    def _generate_sparse_tag(self, max_overlap: int = 6) -> np.ndarray:
        best_vec: Optional[np.ndarray] = None
        best_max_ov = self.zone_active + 1
        for _ in range(60):
            idx = self.rng.choice(self.zone_size, size=self.zone_active, replace=False)
            vec = np.zeros(self.zone_size, dtype=np.float64)
            vec[idx] = 1.0
            if self._issued_tags_mat is None:
                self._register_issued_tag(vec)
                return vec
            ov = int(np.max(self._issued_tags_mat @ vec))
            if ov <= max_overlap:
                self._register_issued_tag(vec)
                return vec
            if ov < best_max_ov:
                best_max_ov = ov
                best_vec = vec
        assert best_vec is not None
        self._register_issued_tag(best_vec)
        return best_vec

    def _get_or_create_symbol_code(self, symbol: str) -> np.ndarray:
        if not symbol or not isinstance(symbol, str):
            raise ValueError("symbol must be a non-empty string.")
        if symbol not in self.symbol_codes:
            self.symbol_codes[symbol] = self._generate_sparse_tag(max_overlap=6)
        return self.symbol_codes[symbol]

    def _memorize_triplet(self, r_prev: np.ndarray, code_x: np.ndarray, r_curr: np.ndarray) -> None:
        triplet = np.concatenate([r_prev, code_x, r_curr])
        inactive = 1.0 - triplet
        dw = (
            self.w1 * np.outer(triplet, triplet)
            - self.w2 * np.outer(triplet, inactive)
            - self.w3 * np.outer(inactive, triplet)
        )
        np.fill_diagonal(dw, 0.0)
        self.W += dw

    def push(self, symbol: str) -> np.ndarray:
        code_x = self._get_or_create_symbol_code(symbol)
        r_k = self._generate_sparse_tag(max_overlap=6)
        self._memorize_triplet(self.current_top_r, code_x, r_k)
        self.current_top_r = r_k
        return r_k.copy()

    def _intact_overlap(self, vec_a: np.ndarray, vec_b: np.ndarray, zone_slice: slice) -> float:
        alive_zone = self.alive_mask[zone_slice].astype(np.float64)
        denom = float(np.sum(vec_b * alive_zone))
        if denom <= 0.0:
            return 0.0
        return float(np.sum(vec_a * vec_b * alive_zone)) / denom

    def is_empty(self) -> bool:
        return self._intact_overlap(self.current_top_r, self.r_bottom, self.R) >= 0.36

    def lesion_neurons(self, fraction: float, seed: Optional[int] = None) -> int:
        if not (0.0 <= fraction < 1.0):
            raise ValueError("Lesion fraction must be in [0.0, 1.0).")
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        target_dead = int(round(fraction * self.total_neurons))
        currently_dead = int(np.sum(~self.alive_mask))
        to_kill = max(0, target_dead - currently_dead)
        alive_idx = np.flatnonzero(self.alive_mask)
        if to_kill > 0 and alive_idx.size > 0:
            chosen = rng.choice(alive_idx, size=min(to_kill, alive_idx.size), replace=False)
            self.alive_mask[chosen] = False
        return int(np.sum(~self.alive_mask))

    def pop(self, max_iters: int = 6) -> PopResult:
        if self.is_empty():
            raise IndexError("Cannot pop from empty PushdownAttractorStore.")
        if not self.symbol_codes:
            raise IndexError("No symbols memorized in PushdownAttractorStore.")

        state = np.zeros(self.total_neurons, dtype=np.float64)
        r_cue = (self.current_top_r > 0.5).astype(np.float64) * self.alive_mask[self.R].astype(np.float64)
        state[self.R] = r_cue

        iters = 0
        for it in range(1, max_iters + 1):
            iters = it
            pot_l = (
                self.W[self.L, self.R] @ state[self.R]
                + 0.30 * (self.W[self.L, self.L] @ state[self.L])
                + 0.10 * (self.W[self.L, self.C] @ state[self.C])
            )
            pot_c = (
                self.W[self.C, self.R] @ state[self.R]
                + 0.30 * (self.W[self.C, self.C] @ state[self.C])
                + 0.30 * (self.W[self.C, self.L] @ state[self.L])
            )
            next_l, _ = self.zone_regulator.apply(pot_l, self.alive_mask[self.L])
            next_c, _ = self.zone_regulator.apply(pot_c, self.alive_mask[self.C])
            next_state = np.zeros(self.total_neurons, dtype=np.float64)
            next_state[self.L] = next_l
            next_state[self.C] = next_c
            next_state[self.R] = r_cue
            if np.array_equal(next_state, state):
                break
            state = next_state

        recovered_c = state[self.C]
        best_sym = ""
        best_score = -1.0
        for sym, code in self.symbol_codes.items():
            score = self._intact_overlap(recovered_c, code, self.C)
            if score > best_score:
                best_score = score
                best_sym = sym

        recovered_l = state[self.L].copy()
        self.current_top_r = recovered_l
        return PopResult(
            symbol=best_sym,
            confidence=best_score,
            recovered_r_prev=recovered_l,
            settled_state=state,
            iterations=iters,
        )

    def push_sequence(self, seq: Sequence[str]) -> None:
        for sym in seq:
            self.push(sym)

    def pop_all(self, max_items: int = 64) -> List[str]:
        out: List[str] = []
        for _ in range(max_items):
            if self.is_empty():
                break
            out.append(self.pop().symbol)
        return out
