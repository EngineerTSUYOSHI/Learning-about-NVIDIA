"""双腕 SO-ARM101 テレオペ＆デモ収集モジュール。

Mac ローカル（torch / isaaclab 未導入環境）でも ``protocol`` を単独インポートできるよう、
``bimanual_ik`` および ``recorder`` は遅延インポートとする。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .protocol import DualSenseState, TeleopStateReceiver, apply_deadzone

if TYPE_CHECKING:
    from .bimanual_ik import ArmTargetState, BimanualTeleopController, TeleopConfig
    from .camera_preview import LiveCameraPreviewWindow
    from .recorder import BimanualDemoRecorder

__all__ = [
    "ArmTargetState",
    "BimanualDemoRecorder",
    "BimanualTeleopController",
    "DualSenseState",
    "LiveCameraPreviewWindow",
    "TeleopConfig",
    "TeleopStateReceiver",
    "apply_deadzone",
]


def __getattr__(name: str):
    if name in ("ArmTargetState", "BimanualTeleopController", "TeleopConfig"):
        from . import bimanual_ik

        return getattr(bimanual_ik, name)
    if name == "LiveCameraPreviewWindow":
        from . import camera_preview

        return getattr(camera_preview, name)
    if name == "BimanualDemoRecorder":
        from . import recorder

        return getattr(recorder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
