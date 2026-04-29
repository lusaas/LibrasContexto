from __future__ import annotations

from salembohm.data.schema import SampleRecord
from salembohm.data.sense_induction import apply_induced_senses, induce_binary_contextual_senses


def _record(
    sample_id: str,
    split: str,
    gloss: str,
    translation: str,
    orth: str,
    token_index: int,
) -> SampleRecord:
    return SampleRecord(
        sample_id=sample_id,
        split=split,
        sentence_id=f"sentence-{sample_id}",
        target_gloss=gloss,
        sense_label=gloss,
        start_frame=2,
        end_frame=5,
        num_frames=12,
        fps=25.0,
        metadata={
            "translation": translation,
            "orth": orth,
            "token_index": token_index,
        },
    )


def test_induce_binary_contextual_senses_selects_ambiguous_gloss() -> None:
    records: list[SampleRecord] = []
    split_plan = [("train", 4), ("val", 2), ("test", 2)]
    sample_idx = 0

    for split, count in split_plan:
        for _ in range(count):
            records.append(
                _record(
                    sample_id=f"morgen-a-{sample_idx}",
                    split=split,
                    gloss="MORGEN",
                    translation="morgen wird es sonnig und warm",
                    orth="JETZT WETTER MORGEN SONNE WARM",
                    token_index=2,
                )
            )
            sample_idx += 1
        for _ in range(count):
            records.append(
                _record(
                    sample_id=f"morgen-b-{sample_idx}",
                    split=split,
                    gloss="MORGEN",
                    translation="jetzt die wettervorhersage für morgen",
                    orth="JETZT WIE-AUSSEHEN WETTER MORGEN",
                    token_index=3,
                )
            )
            sample_idx += 1

    for split, count in split_plan:
        for offset in range(count * 2):
            records.append(
                _record(
                    sample_id=f"regen-{split}-{offset}",
                    split=split,
                    gloss="REGEN",
                    translation="heute regnet es im norden",
                    orth="HEUTE REGEN NORD",
                    token_index=1,
                )
            )

    candidates = induce_binary_contextual_senses(
        records,
        min_occurrences=8,
        min_cluster_size=3,
        min_train_count=2,
        min_val_count=1,
        min_test_count=1,
        silhouette_threshold=0.02,
        seed=7,
    )
    accepted = {candidate.gloss: candidate for candidate in candidates if candidate.accepted}

    assert "MORGEN" in accepted
    assert "REGEN" not in accepted
    assert accepted["MORGEN"].silhouette is not None
    assert len(accepted["MORGEN"].cluster_sizes) == 2

    derived, sense_map = apply_induced_senses(records, candidates)
    morgen_rows = [record for record in derived if record.target_gloss == "MORGEN"]

    assert len(morgen_rows) == 16
    assert len(set(sense_map.values())) == 2
    assert {record.metadata["sense_source"] for record in morgen_rows} == {"phoenix_context_induction"}
