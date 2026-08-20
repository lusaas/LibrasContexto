from __future__ import annotations

import argparse
from pathlib import Path

import torch

from salembohm.segmentation_training import find_sign_boundaries, move_batch_to_device, segment_pose
from salembohm.sign_segmentation_model import SignSegmentationModel
from salembohm.utils.io import ensure_dir


def load_pose(pose_path: str) -> tuple[torch.Tensor, dict]:
    import pickle
    with open(pose_path, "rb") as f:
        pose_data = pickle.load(f)
    pose_tensor = torch.tensor(pose_data["data"], dtype=torch.float32)
    return pose_tensor, pose_data.get("fps", 25.0)


def create_elan_eaf(
    sign_segments: list[dict[str, int]],
    sentence_segments: list[dict[str, int]],
    video_path: str | None = None,
    output_path: str | None = None,
) -> str:
    eaf_content = """<?xml version="1.0" encoding="UTF-8"?>
<ANNOTATION_DOCUMENT AUTHOR="" DATE="2026-05-19T00:00:00+00:00" VERSION="3.0" xmlns="http://www.mlad.de/elan">
  <HEADER MEDIA_FILE="" TIME_UNITS="frames">
    <MEDIA_DESCRIPTOR MEDIA_URL="{}" MIME_TYPE="video/mp4" RELATIVE_MEDIA_URL="{}"/>
    <PROPERTY NAME="framesPerSecond">25</PROPERTY>
  </HEADER>
  <TIME_ORDER>
""".format(video_path or "", video_path or "video.mp4")

    max_frame = 0
    for seg in sign_segments + sentence_segments:
        max_frame = max(max_frame, seg["end"])

    for i in range(max_frame + 1):
        eaf_content += '    <TIME_SLOT TIME_SLOT_ID="ts{}" TIME_VALUE="{}"/>\n'.format(i + 1, i)

    eaf_content += """  </TIME_ORDER>
  <TIER TIER_ID="SIGN" LINGUISTIC_TYPE_REF="default_lt" TIME_ALIGNABLE="true">
"""

    for idx, seg in enumerate(sign_segments):
        start_ts = seg["start"] + 1
        end_ts = seg["end"] + 1
        eaf_content += '    <ANNOTATION>\n'
        eaf_content += '      <ALIGNABLE_ANNOTATION ANNOTATION_ID="sign_{}" TIME_SLOT_REF1="ts{}" TIME_SLOT_REF2="ts{}">\n'.format(
            idx + 1, start_ts, end_ts
        )
        eaf_content += '        <VALUE>SIGN{}</VALUE>\n'.format(idx + 1)
        eaf_content += '      </ALIGNABLE_ANNOTATION>\n'
        eaf_content += '    </ANNOTATION>\n'

    eaf_content += """  </TIER>
  <TIER TIER_ID="SENTENCE" LINGUISTIC_TYPE_REF="default_lt" TIME_ALIGNABLE="true">
"""

    for idx, seg in enumerate(sentence_segments):
        start_ts = seg["start"] + 1
        end_ts = seg["end"] + 1
        eaf_content += '    <ANNOTATION>\n'
        eaf_content += '      <ALIGNABLE_ANNOTATION ANNOTATION_ID="sent_{}" TIME_SLOT_REF1="ts{}" TIME_SLOT_REF2="ts{}">\n'.format(
            idx + 1, start_ts, end_ts
        )
        eaf_content += '        <VALUE>SENTENCE{}</VALUE>\n'.format(idx + 1)
        eaf_content += '      </ALIGNABLE_ANNOTATION>\n'
        eaf_content += '    </ANNOTATION>\n'

    eaf_content += """  </TIER>
  <LINGUISTIC_TYPE GRAPHIC_REFERENCES="false" LINGUISTIC_TYPE_ID="default_lt" TIME_ALIGNABLE="true"/>
</ANNOTATION_DOCUMENT>
"""
    return eaf_content


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sign language segmentation inference")
    parser.add_argument("--pose", type=str, required=True, help="Path to pose file (.pose)")
    parser.add_argument("--elan", type=str, required=True, help="Output ELAN file path (.eaf)")
    parser.add_argument("--video", type=str, help="Path to video file (optional)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda or cpu)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Detection threshold")

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]

    model = SignSegmentationModel(
        input_dim=config["input_dim"],
        cnn_hidden_dim=128,
        d_model=config["d_model"],
        encoder_depth=config["encoder_depth"],
        num_heads=config["num_heads"],
        num_classes=3,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    pose_tensor, fps = load_pose(args.pose)
    pose_tensor = pose_tensor.unsqueeze(0).to(device)
    padding_mask = torch.zeros(1, pose_tensor.shape[1], dtype=torch.bool, device=device)

    outputs = model(pose_tensor, padding_mask)

    valid_mask = torch.ones_like(outputs["sign_logits"][0, :, 0], dtype=torch.bool)
    sign_segments = find_sign_boundaries(outputs["sign_logits"][0], valid_mask, args.threshold)
    sentence_segments = find_sign_boundaries(outputs["sentence_logits"][0], valid_mask, args.threshold)

    eaf_content = create_elan_eaf(sign_segments, sentence_segments, args.video)

    ensure_dir(Path(args.elan).parent)
    with open(args.elan, "w", encoding="utf-8") as f:
        f.write(eaf_content)

    print(f"Segmentation saved to {args.elan}")
    print(f"Found {len(sign_segments)} signs and {len(sentence_segments)} sentences")


if __name__ == "__main__":
    main()