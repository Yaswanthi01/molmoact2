#!/usr/bin/env python3
"""Launch train_lerobot.py with OmegaConf-compatible tuple annotations."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path
from typing import Optional, Tuple, Union


EXPERIMENTS_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_ROOT))


def _patch_dataclass_field_type(cls: type, field_name: str, new_type: object) -> None:
    """Update a dataclass field's annotation and Field.type across subclasses."""
    for base in cls.__mro__:
        raw_annotations = getattr(base, "__annotations__", None)
        if isinstance(raw_annotations, dict) and field_name in raw_annotations:
            updated = dict(raw_annotations)
            updated[field_name] = new_type
            base.__annotations__ = updated

    pending = [cls]
    seen: set[type] = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        fields_map = getattr(current, "__dataclass_fields__", None)
        if isinstance(fields_map, dict) and field_name in fields_map:
            fields_map[field_name].type = new_type
        pending.extend(current.__subclasses__())


def _apply_omegaconf_tuple_type_fixes() -> None:
    """Fix upstream Tuple[T] annotations that OmegaConf treats as length-1 tuples."""
    from olmo.data.video_loader import FrameSampler, TimeSampler, VideoLoaderConfig
    from olmo.models.molmo2.molmo2_preprocessor import Molmo2PreprocessorConfig, VideoPreprocessor
    from olmo.nn.llm import LlmConfig

    _patch_dataclass_field_type(TimeSampler, "candidate_sampling_fps", Tuple[float, ...])
    _patch_dataclass_field_type(
        TimeSampler,
        "max_fps",
        Union[float, None, Tuple[Optional[float], ...]],
    )
    _patch_dataclass_field_type(FrameSampler, "candidate_sampling_fps", Tuple[float, ...])
    _patch_dataclass_field_type(VideoLoaderConfig, "candidate_sampling_fps", Tuple[float, ...])
    _patch_dataclass_field_type(VideoLoaderConfig, "max_fps", Optional[Tuple[float, ...]])
    _patch_dataclass_field_type(
        Molmo2PreprocessorConfig,
        "high_res_frame_sample_options",
        Optional[Tuple[int, ...]],
    )
    _patch_dataclass_field_type(
        VideoPreprocessor,
        "high_res_frame_sample_options",
        Optional[Tuple[int, ...]],
    )
    _patch_dataclass_field_type(LlmConfig, "full_attention_layers", Optional[Tuple[int, ...]])


def _install_preempt_file_hook() -> None:
    """Trigger Trainer's clean checkpoint-and-exit path when MOLMO_PREEMPT_FILE appears."""
    preempt_file = os.environ.get("MOLMO_PREEMPT_FILE", "").strip()
    if not preempt_file:
        return

    from olmo.torch_util import get_global_rank
    from olmo.train.trainer import Trainer

    orig_check_if_cancelled = Trainer.check_if_cancelled

    def _check_if_cancelled_with_preempt(self):
        if get_global_rank() == 0 and not self._cancelled and Path(preempt_file).exists():
            self._cancelled = True
            self._cancel_reason = f"preempted via {preempt_file}"
        return orig_check_if_cancelled(self)

    Trainer.check_if_cancelled = _check_if_cancelled_with_preempt


def main() -> None:
    _apply_omegaconf_tuple_type_fixes()
    _install_preempt_file_hook()
    train_script = EXPERIMENTS_ROOT / "launch_scripts" / "train_lerobot.py"
    sys.argv = [str(train_script), *sys.argv[1:]]
    runpy.run_path(str(train_script), run_name="__main__")


if __name__ == "__main__":
    main()
