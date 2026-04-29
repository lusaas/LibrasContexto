from __future__ import annotations

import math
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable

from sklearn.exceptions import ConvergenceWarning
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from salembohm.data.schema import SampleRecord


TOKEN_PATTERN = re.compile(r"[A-Za-zÄÖÜäöüß]+")
GERMAN_STOPWORDS = {
    "aber",
    "als",
    "am",
    "an",
    "auch",
    "auf",
    "aus",
    "bei",
    "bis",
    "dann",
    "das",
    "dass",
    "dem",
    "den",
    "der",
    "des",
    "die",
    "doch",
    "dort",
    "durch",
    "ein",
    "eine",
    "einem",
    "einen",
    "einer",
    "er",
    "es",
    "fuer",
    "für",
    "hier",
    "ihr",
    "im",
    "in",
    "ins",
    "ist",
    "mal",
    "man",
    "mit",
    "nach",
    "noch",
    "nun",
    "nur",
    "oder",
    "schon",
    "sie",
    "sind",
    "so",
    "ueber",
    "über",
    "um",
    "und",
    "unter",
    "uns",
    "vom",
    "von",
    "vor",
    "war",
    "werden",
    "wie",
    "wird",
    "wir",
    "zu",
    "zum",
    "zur",
}


@dataclass(slots=True)
class GlossSenseCandidate:
    gloss: str
    accepted: bool
    reason: str
    num_samples: int
    silhouette: float | None = None
    vector_dim: int = 0
    cluster_sizes: dict[str, int] = field(default_factory=dict)
    split_cluster_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    top_terms: dict[str, list[str]] = field(default_factory=dict)
    example_translations: dict[str, list[str]] = field(default_factory=dict)
    sample_to_sense: dict[str, str] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "gloss": self.gloss,
            "accepted": self.accepted,
            "reason": self.reason,
            "num_samples": self.num_samples,
            "silhouette": self.silhouette,
            "vector_dim": self.vector_dim,
            "cluster_sizes": self.cluster_sizes,
            "split_cluster_counts": self.split_cluster_counts,
            "top_terms": self.top_terms,
            "example_translations": self.example_translations,
        }


def induce_binary_contextual_senses(
    records: Iterable[SampleRecord],
    *,
    include_glosses: set[str] | None = None,
    exclude_glosses: set[str] | None = None,
    min_occurrences: int = 80,
    min_cluster_size: int = 20,
    min_train_count: int = 8,
    min_val_count: int = 2,
    min_test_count: int = 2,
    silhouette_threshold: float = 0.04,
    gloss_window: int = 2,
    max_features: int = 6000,
    seed: int = 13,
    max_glosses: int | None = None,
) -> list[GlossSenseCandidate]:
    grouped: dict[str, list[SampleRecord]] = defaultdict(list)
    allow = include_glosses or None
    deny = exclude_glosses or set()
    for record in records:
        if allow is not None and record.target_gloss not in allow:
            continue
        if record.target_gloss in deny:
            continue
        grouped[record.target_gloss].append(record)

    candidates: list[GlossSenseCandidate] = []
    for gloss, gloss_records in sorted(grouped.items()):
        candidates.append(
            _induce_single_gloss(
                gloss,
                gloss_records,
                min_occurrences=min_occurrences,
                min_cluster_size=min_cluster_size,
                min_train_count=min_train_count,
                min_val_count=min_val_count,
                min_test_count=min_test_count,
                silhouette_threshold=silhouette_threshold,
                gloss_window=gloss_window,
                max_features=max_features,
                seed=seed,
            )
        )

    accepted = [candidate for candidate in candidates if candidate.accepted]
    accepted.sort(
        key=lambda candidate: (
            candidate.silhouette if candidate.silhouette is not None else float("-inf"),
            math.log1p(candidate.num_samples),
            candidate.gloss,
        ),
        reverse=True,
    )
    if max_glosses is not None:
        keep = {candidate.gloss for candidate in accepted[:max_glosses]}
        filtered: list[GlossSenseCandidate] = []
        for candidate in candidates:
            if candidate.accepted and candidate.gloss not in keep:
                filtered.append(
                    GlossSenseCandidate(
                        gloss=candidate.gloss,
                        accepted=False,
                        reason="pruned_by_max_glosses",
                        num_samples=candidate.num_samples,
                        silhouette=candidate.silhouette,
                        vector_dim=candidate.vector_dim,
                        cluster_sizes=candidate.cluster_sizes,
                        split_cluster_counts=candidate.split_cluster_counts,
                        top_terms=candidate.top_terms,
                        example_translations=candidate.example_translations,
                    )
                )
            else:
                filtered.append(candidate)
        candidates = filtered
    return sorted(candidates, key=lambda candidate: candidate.gloss)


def apply_induced_senses(
    records: Iterable[SampleRecord],
    candidates: Iterable[GlossSenseCandidate],
) -> tuple[list[SampleRecord], dict[str, str]]:
    accepted = [candidate for candidate in candidates if candidate.accepted]
    sample_to_sense: dict[str, str] = {}
    candidate_by_gloss = {candidate.gloss: candidate for candidate in accepted}
    for candidate in accepted:
        sample_to_sense.update(candidate.sample_to_sense)

    derived: list[SampleRecord] = []
    for record in records:
        if record.sample_id not in sample_to_sense:
            continue
        candidate = candidate_by_gloss[record.target_gloss]
        sense_label = sample_to_sense[record.sample_id]
        payload = record.to_dict()
        metadata = dict(payload.get("metadata", {}))
        metadata["sense_source"] = "phoenix_context_induction"
        metadata["sense_cluster_terms"] = candidate.top_terms.get(sense_label, [])
        metadata["sense_cluster_silhouette"] = candidate.silhouette
        payload["sense_label"] = sense_label
        payload["metadata"] = metadata
        derived.append(SampleRecord(**payload))
    return derived, sample_to_sense


def _induce_single_gloss(
    gloss: str,
    records: list[SampleRecord],
    *,
    min_occurrences: int,
    min_cluster_size: int,
    min_train_count: int,
    min_val_count: int,
    min_test_count: int,
    silhouette_threshold: float,
    gloss_window: int,
    max_features: int,
    seed: int,
) -> GlossSenseCandidate:
    if len(records) < min_occurrences:
        return GlossSenseCandidate(
            gloss=gloss,
            accepted=False,
            reason="insufficient_occurrences",
            num_samples=len(records),
        )

    documents = [_build_context_document(record, gloss_window=gloss_window) for record in records]
    try:
        vectorizer = TfidfVectorizer(
            min_df=2,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=max_features,
        )
        matrix = vectorizer.fit_transform(documents)
    except ValueError:
        return GlossSenseCandidate(
            gloss=gloss,
            accepted=False,
            reason="empty_vocabulary",
            num_samples=len(records),
        )

    if matrix.shape[1] < 8:
        return GlossSenseCandidate(
            gloss=gloss,
            accepted=False,
            reason="insufficient_context_features",
            num_samples=len(records),
            vector_dim=matrix.shape[1],
        )

    clustering = KMeans(n_clusters=2, random_state=seed, n_init=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        labels = clustering.fit_predict(matrix)
    cluster_counts = Counter(int(label) for label in labels)
    if len(cluster_counts) < 2:
        return GlossSenseCandidate(
            gloss=gloss,
            accepted=False,
            reason="single_context_cluster",
            num_samples=len(records),
            vector_dim=matrix.shape[1],
        )
    if min(cluster_counts.values()) < min_cluster_size:
        return GlossSenseCandidate(
            gloss=gloss,
            accepted=False,
            reason="cluster_too_small",
            num_samples=len(records),
            vector_dim=matrix.shape[1],
            cluster_sizes={f"{gloss}__sense_{label}": count for label, count in sorted(cluster_counts.items())},
        )

    try:
        silhouette = float(silhouette_score(matrix, labels, metric="cosine"))
    except ValueError:
        silhouette = None
    if silhouette is None or silhouette < silhouette_threshold:
        return GlossSenseCandidate(
            gloss=gloss,
            accepted=False,
            reason="low_cluster_separation",
            num_samples=len(records),
            silhouette=silhouette,
            vector_dim=matrix.shape[1],
        )

    feature_names = vectorizer.get_feature_names_out()
    raw_terms = {label: _top_terms(clustering.cluster_centers_[label], feature_names) for label in (0, 1)}
    labels, ordered_terms = _stabilize_labels(labels, raw_terms)
    split_counts = _split_cluster_counts(records, labels)
    if not _has_min_split_coverage(split_counts, "train", min_train_count):
        return GlossSenseCandidate(
            gloss=gloss,
            accepted=False,
            reason="insufficient_train_coverage",
            num_samples=len(records),
            silhouette=silhouette,
            vector_dim=matrix.shape[1],
            split_cluster_counts=split_counts,
        )
    if not _has_min_split_coverage(split_counts, "val", min_val_count):
        return GlossSenseCandidate(
            gloss=gloss,
            accepted=False,
            reason="insufficient_val_coverage",
            num_samples=len(records),
            silhouette=silhouette,
            vector_dim=matrix.shape[1],
            split_cluster_counts=split_counts,
        )
    if not _has_min_split_coverage(split_counts, "test", min_test_count):
        return GlossSenseCandidate(
            gloss=gloss,
            accepted=False,
            reason="insufficient_test_coverage",
            num_samples=len(records),
            silhouette=silhouette,
            vector_dim=matrix.shape[1],
            split_cluster_counts=split_counts,
        )

    ordered_examples = _sample_translations_by_cluster(records, labels)
    sense_names = {0: f"{gloss}__sense_a", 1: f"{gloss}__sense_b"}
    sample_to_sense = {record.sample_id: sense_names[int(label)] for record, label in zip(records, labels, strict=True)}
    cluster_sizes = {sense_names[label]: int(sum(labels == label)) for label in (0, 1)}
    split_cluster_counts_named = {
        split: {sense_names[label]: count for label, count in sorted(counts.items())}
        for split, counts in split_counts.items()
    }
    top_terms_named = {sense_names[label]: ordered_terms[label] for label in (0, 1)}
    examples_named = {sense_names[label]: ordered_examples[label] for label in (0, 1)}
    return GlossSenseCandidate(
        gloss=gloss,
        accepted=True,
        reason="accepted",
        num_samples=len(records),
        silhouette=silhouette,
        vector_dim=matrix.shape[1],
        cluster_sizes=cluster_sizes,
        split_cluster_counts=split_cluster_counts_named,
        top_terms=top_terms_named,
        example_translations=examples_named,
        sample_to_sense=sample_to_sense,
    )


def _build_context_document(record: SampleRecord, *, gloss_window: int) -> str:
    metadata = record.metadata or {}
    translation_tokens = _normalize_translation(metadata.get("translation", ""))
    orth_tokens = str(metadata.get("orth", "")).split()
    token_index = int(metadata.get("token_index", 0))
    left_gloss = orth_tokens[max(0, token_index - gloss_window) : token_index]
    right_gloss = orth_tokens[token_index + 1 : token_index + 1 + gloss_window]
    features = [*(f"tr_{token}" for token in translation_tokens)]
    features.extend(f"lg_{token.lower()}" for token in left_gloss)
    features.extend(f"rg_{token.lower()}" for token in right_gloss)
    if not features:
        features.append(f"gloss_{record.target_gloss.lower()}")
    return " ".join(features)


def _normalize_translation(text: str) -> list[str]:
    tokens: list[str] = []
    for token in TOKEN_PATTERN.findall(text.lower()):
        if len(token) < 3 or token in GERMAN_STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def _top_terms(centroid, feature_names, *, top_k: int = 8) -> list[str]:
    indices = centroid.argsort()[-top_k:][::-1]
    return [_clean_vector_term(feature_names[index]) for index in indices]


def _clean_vector_term(term: str) -> str:
    cleaned_parts: list[str] = []
    for part in term.split():
        if "_" in part:
            _, suffix = part.split("_", maxsplit=1)
            cleaned_parts.append(suffix)
        else:
            cleaned_parts.append(part)
    return " ".join(cleaned_parts)


def _stabilize_labels(labels, top_terms: dict[int, list[str]]):
    signature_zero = "|".join(top_terms[0][:4])
    signature_one = "|".join(top_terms[1][:4])
    if signature_zero <= signature_one:
        return labels, top_terms
    return 1 - labels, {0: top_terms[1], 1: top_terms[0]}


def _split_cluster_counts(records: list[SampleRecord], labels) -> dict[str, dict[int, int]]:
    split_counts: dict[str, Counter[int]] = defaultdict(Counter)
    for record, label in zip(records, labels, strict=True):
        split_counts[record.split][int(label)] += 1
    return {split: dict(counts) for split, counts in split_counts.items()}


def _has_min_split_coverage(split_counts: dict[str, dict[int, int]], split: str, min_count: int) -> bool:
    counts = split_counts.get(split, {})
    if len(counts) < 2:
        return False
    return min(counts.values()) >= min_count


def _sample_translations_by_cluster(records: list[SampleRecord], labels) -> dict[int, list[str]]:
    grouped: dict[int, list[str]] = defaultdict(list)
    seen: dict[int, set[str]] = defaultdict(set)
    for record, label in zip(records, labels, strict=True):
        translation = str(record.metadata.get("translation", "")).strip()
        if not translation or translation in seen[int(label)]:
            continue
        grouped[int(label)].append(translation)
        seen[int(label)].add(translation)
        if len(grouped[int(label)]) >= 3:
            continue
    return dict(grouped)
