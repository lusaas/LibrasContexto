from __future__ import annotations

from torch.utils.data import DataLoader

from salembohm.data.dataset import SequenceCollator, build_dataset_bundle
from salembohm.models.contextual import ContextualDisambiguationModel


def test_model_forward_variants(synthetic_experiment) -> None:
    bundle = build_dataset_bundle(synthetic_experiment.data)
    loader = DataLoader(bundle.train, batch_size=4, shuffle=False, collate_fn=SequenceCollator())
    batch = next(iter(loader))

    architecture_variants = (
        ("legacy", "bilstm"),
        ("multistream_target_attention", "transformer"),
    )
    for attention_architecture, context_encoder in architecture_variants:
        synthetic_experiment.model.attention_architecture = attention_architecture
        synthetic_experiment.model.context_encoder = context_encoder
        for sense_mode in ("global", "per_gloss_binary"):
            synthetic_experiment.model.sense_head_mode = sense_mode
            for mode in ("target_context", "local_only", "context_only", "left_context_only", "right_context_only"):
                synthetic_experiment.model.baseline_mode = mode
                model = ContextualDisambiguationModel(
                    model_config=synthetic_experiment.model,
                    data_config=synthetic_experiment.data,
                    input_dims=bundle.input_dims,
                    num_glosses=len(bundle.gloss_to_id),
                    num_senses=len(bundle.sense_to_id),
                    sense_ids_by_gloss=bundle.sense_ids_by_gloss,
                )
                outputs = model(batch)
                assert outputs["gloss_logits"].shape == (4, len(bundle.gloss_to_id))
                assert outputs["sense_logits"].shape == (4, len(bundle.sense_to_id))
                assert outputs["embedding"].shape[0] == 4
                assert outputs["attention_weights"].shape == (4, batch["rgb"].shape[1])
                assert set(outputs["stream_attention_weights"]) == {"rgb", "face", "hands", "pose"}
