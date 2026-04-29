from __future__ import annotations

from copy import deepcopy

from salembohm.training import fit


def test_contextual_training_outperforms_local(synthetic_experiment) -> None:
    contextual = deepcopy(synthetic_experiment)
    contextual.data.use_rgb = False
    contextual.train.epochs = 20
    contextual.train.early_stopping_patience = 6
    contextual.train.learning_rate = 0.003
    contextual.train.lambda_triplet = 0.0
    contextual_artifacts = fit(contextual)

    local = deepcopy(synthetic_experiment)
    local.data.use_rgb = False
    local.model.baseline_mode = "local_only"
    local.data.output_dir = local.data.output_dir.replace("contextual", "local")
    local.train.epochs = 20
    local.train.early_stopping_patience = 6
    local.train.learning_rate = 0.003
    local.train.lambda_triplet = 0.0
    local_artifacts = fit(local)

    contextual_f1 = contextual_artifacts.best_metrics["test"]["sense_macro_f1"]
    local_f1 = local_artifacts.best_metrics["test"]["sense_macro_f1"]
    assert contextual_f1 > 0.85
    assert contextual_f1 > local_f1 + 0.20
