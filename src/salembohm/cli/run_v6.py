"""V6: Contextual + Multi-Stream experiment.

Combines the contextual approach from V5 with the multi-stream approach from ticket2.
Tests both Face CNN and Face MLP encoders.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from salembohm.config import ExperimentConfig
from salembohm.training import fit
from salembohm.utils.io import write_json
from salembohm.utils.seed import seed_everything


def run_seed_sweep(
    config_path: str,
    output_root: str,
    seeds: list[int],
) -> dict:
    """Run training with multiple seeds."""
    from salembohm.utils.io import ensure_dir
    output_root = ensure_dir(output_root)
    rows = []

    for idx, seed in enumerate(seeds, 1):
        print(f"\n{'='*60}")
        print(f"[V6] Seed sweep {idx}/{len(seeds)}: seed={seed}")
        print(f"{'='*60}\n")

        config = ExperimentConfig.from_yaml(config_path)
        config.train.seed = seed
        output_dir = Path(output_root) / f"seed_{seed}"
        config.data.output_dir = str(output_dir)

        seed_everything(seed)

        print(f"[V6] Output: {output_dir}")
        print(f"[V6] Config: use_face_cnn_encoder={config.model.use_face_cnn_encoder}")
        print(f"[V6] Config: use_kinematics={config.data.use_kinematics}")

        artifacts = fit(config)

        best_metrics = artifacts.best_metrics
        test_metrics = best_metrics.get("test", {})

        row = {
            "seed": seed,
            "checkpoint_path": artifacts.checkpoint_path,
            "best_metrics": best_metrics,
            "test": test_metrics,
        }

        write_json({
            "best_val": best_metrics.get("val", {}),
            "test": test_metrics,
            "history": artifacts.history,
        }, output_dir / "metrics.json")

        gold_test = test_metrics.get("gold_test", test_metrics)
        predicted_test = test_metrics.get("predicted_test", test_metrics)

        write_json({
            "name": f"seed_{seed}",
            "seed": seed,
            "checkpoint_path": artifacts.checkpoint_path,
            "metrics_path": str(output_dir / "metrics.json"),
            "gold_test": gold_test,
            "predicted_test": predicted_test,
        }, output_dir / "v4_run_summary.json")

        rows.append(row)

        print(f"[V6] Seed {seed} complete!")
        print(f"  gloss_accuracy: {gold_test.get('gloss_accuracy', 0):.4f}")
        print(f"  sense_macro_f1: {gold_test.get('sense_macro_f1', 0):.4f}")

    summary = {
        "config_path": config_path,
        "seeds": seeds,
        "runs": rows,
    }

    gold_f1s = [r["test"].get("gold_test", {}).get("sense_macro_f1", 0) if isinstance(r["test"], dict) else 0 for r in rows]
    gold_accs = [r["test"].get("gold_test", {}).get("gloss_accuracy", 0) if isinstance(r["test"], dict) else 0 for r in rows]
    pred_f1s = [r["test"].get("predicted_test", {}).get("sense_macro_f1", 0) if isinstance(r["test"], dict) else 0 for r in rows]

    summary["aggregate"] = {
        "gold_test.sense_macro_f1.mean": sum(gold_f1s) / len(gold_f1s) if gold_f1s else 0,
        "gold_test.gloss_accuracy.mean": sum(gold_accs) / len(gold_accs) if gold_accs else 0,
        "predicted_test.sense_macro_f1.mean": sum(pred_f1s) / len(pred_f1s) if pred_f1s else 0,
    }

    write_json(summary, output_root / "summary.json")

    return summary


def main():
    parser = argparse.ArgumentParser(description="V6: Contextual + Multi-Stream Experiment")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--seeds", nargs="+", type=int, default=[13], help="Seeds to run")
    args = parser.parse_args()

    summary = run_seed_sweep(
        args.config,
        args.output_dir,
        seeds=args.seeds,
    )

    print("\n" + "="*60)
    print("V6 RESULTS SUMMARY")
    print("="*60)
    print(f"\nConfig: {summary['config_path']}")
    print(f"Seeds: {summary['seeds']}")

    print("\nPer-run results (Gold):")
    print(f"{'Seed':>8s}  {'gloss_acc':>10s}  {'sense_f1':>10s}")
    print("-" * 40)
    for row in summary["runs"]:
        test = row["test"]
        if isinstance(test, dict):
            gold = test.get("gold_test", test)
            gloss_acc = gold.get("gloss_accuracy", 0)
            sense_f1 = gold.get("sense_macro_f1", 0)
        else:
            gloss_acc = sense_f1 = test
        print(f"{row['seed']:>8d}  {gloss_acc:>10.4f}  {sense_f1:>10.4f}")

    agg = summary["aggregate"]
    print("-" * 40)
    print(f"Gold F1 mean: {agg['gold_test.sense_macro_f1.mean']:.4f}")
    print(f"Gloss Acc mean: {agg['gold_test.gloss_accuracy.mean']:.4f}")
    print(f"Predicted F1 mean: {agg['predicted_test.sense_macro_f1.mean']:.4f}")


if __name__ == "__main__":
    main()
