"""知覚ドメイン（カメラ幾何・VLMクライアント）。"""

from .camera_geometry import crop_and_annotate_box_image, get_overhead_camera_params
from .vlm_client import (
    BOX_COLOR_LABELS_JA,
    SLOT_OFFSETS,
    SLOT_OFFSETS_BY_SHAPE,
    TARGET_BOX_ALIASES,
    ask_local_vlm_ball_position,
    ask_local_vlm_empty_slot,
    ask_local_vlm_plan_step,
    ask_local_vlm_target_box,
    parse_empty_slot_response,
    parse_plan_step_response,
    post_vlm_chat,
    post_vlm_messages,
    post_vlm_tool_turn,
    resolve_target_box_color,
    resolve_vlm_provider,
)

__all__ = [
    "BOX_COLOR_LABELS_JA",
    "SLOT_OFFSETS",
    "SLOT_OFFSETS_BY_SHAPE",
    "TARGET_BOX_ALIASES",
    "ask_local_vlm_ball_position",
    "ask_local_vlm_empty_slot",
    "ask_local_vlm_plan_step",
    "ask_local_vlm_target_box",
    "crop_and_annotate_box_image",
    "get_overhead_camera_params",
    "parse_empty_slot_response",
    "parse_plan_step_response",
    "post_vlm_chat",
    "post_vlm_messages",
    "post_vlm_tool_turn",
    "resolve_target_box_color",
    "resolve_vlm_provider",
]
