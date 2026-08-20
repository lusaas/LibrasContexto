from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class SampleRecord:
    sample_id: str
    split: str
    sentence_id: str
    target_gloss: str
    sense_label: str
    start_frame: int
    end_frame: int
    num_frames: int
    fps: float
    signer_id: str | None = None
    context_template: str | None = None
    video_path: str | None = None
    frame_dir_path: str | None = None
    rgb_path: str | None = None
    landmarks_path: str | None = None
    source_dataset: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    sign_starts: list[int] | None = None
    sign_ends: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def target_length(self) -> int:
        return max(1, self.end_frame - self.start_frame + 1)
