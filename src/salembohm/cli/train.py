from __future__ import annotations

import argparse

from salembohm.config import ExperimentConfig
from salembohm.training import fit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the contextual sign sense disambiguation model.")
    parser.add_argument("--config", required=True, help="YAML experiment config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig.from_yaml(args.config)
    artifacts = fit(config)
    print(f"Checkpoint: {artifacts.checkpoint_path}")
    print(f"Output dir: {artifacts.output_dir}")
    print(f"Best val sense_macro_f1: {artifacts.best_metrics['val']['sense_macro_f1']:.4f}")
    print(f"Test sense_macro_f1: {artifacts.best_metrics['test']['sense_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
