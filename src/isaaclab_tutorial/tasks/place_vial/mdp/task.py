"""観察・報酬・終了判定で共有するボール・箱・グリッパーの物理量・判定ヘルパー。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# 箱（カゴ）の幾何学定数 [m]（既定: 正方形 外寸 12cm x 12cm x 高さ5cm）
BOX_SIZE = 0.12
"""基準の箱の外寸（正方形の幅・奥行） [m]"""
BOX_HEIGHT = 0.05
"""箱の高さ [m]"""
BOX_WALL_THICKNESS = 0.006
"""箱の壁・底板の厚み [m]"""

# 箱形状ごとの標準寸法と 5cm ボール 4 個用スロットオフセット [m]
# - square:    正方形 12cm x 12cm x 高さ5cm（2x2 配置）
# - rectangle: 長方形 前後(X)24cm x 左右(Y)7cm x 高さ5cm（1x4 一列配置）
# - circle:    丸型   外径15cm x 高さ5cm（2x2 配置）
BOX_SHAPES: dict[str, dict[str, object]] = {
    "square": {
        "shape": "square",
        "size_x": 0.12,
        "size_y": 0.12,
        "height": 0.05,
        "wall_thickness": 0.006,
        "slots": ((-0.027, -0.027), (0.027, -0.027), (-0.027, 0.027), (0.027, 0.027)),
    },
    "rectangle": {
        "shape": "rectangle",
        "size_x": 0.24,
        "size_y": 0.07,
        "height": 0.05,
        "wall_thickness": 0.006,
        "slots": ((-0.084, 0.0), (-0.028, 0.0), (0.028, 0.0), (0.084, 0.0)),
    },
    "circle": {
        "shape": "circle",
        "size_x": 0.15,
        "size_y": 0.15,
        "height": 0.05,
        "wall_thickness": 0.006,
        "slots": ((-0.029, -0.029), (0.029, -0.029), (-0.029, 0.029), (0.029, 0.029)),
    },
}


def box_geometry_params(env: ManagerBasedRLEnv) -> tuple[str, float, float, float, float]:
    """シーン上の箱の ``(shape, size_x, size_y, height, wall_thickness)`` を返す。"""
    if "box" not in env.scene.keys():  # noqa: SIM118
        return "square", BOX_SIZE, BOX_SIZE, BOX_HEIGHT, BOX_WALL_THICKNESS
    spawn = env.scene["box"].cfg.spawn
    shape = str(getattr(spawn, "shape", "square"))
    base_size = float(getattr(spawn, "size", BOX_SIZE))
    size_x = float(getattr(spawn, "size_x", None) or base_size)
    size_y = float(getattr(spawn, "size_y", None) or base_size)
    height = float(getattr(spawn, "height", BOX_HEIGHT))
    wall_t = float(getattr(spawn, "wall_thickness", BOX_WALL_THICKNESS))
    return shape, size_x, size_y, height, wall_t


def box_slot_offsets(env: ManagerBasedRLEnv) -> tuple[tuple[float, float], ...]:
    """シーン上の箱形状に応じた 4 スロットのローカル XY オフセット [m] を返す。"""
    shape, _, _, _, _ = box_geometry_params(env)
    spec = BOX_SHAPES.get(shape, BOX_SHAPES["square"])
    return spec["slots"]  # type: ignore[return-value]

# タスクの基準幾何学定数 [m]（環境ごとの動的サイズがある場合は ball_radius(env) 等を優先する）
BALL_RADIUS = 0.025
"""基準のボール半径 [m]（直径50mm = 5cm。env._so101_ball_radius が無い場合のフォールバック値）"""
BALL_REST_HEIGHT = 0.035 + BALL_RADIUS
"""基準の静止高さ [m]（机35mm + 基準半径）"""
BALL_LIFT_TARGET_HEIGHT = 0.035 + BOX_HEIGHT + BALL_RADIUS + 0.010
"""箱の壁（BOX_HEIGHT）を余裕をもって越えられる持ち上げ目標高さ [m]（直径5cm時 0.120m）"""
BALL_PLACE_APPROACH_HEIGHT = 0.035 + BOX_HEIGHT + BALL_RADIUS + 0.005
"""箱への水平移動を開始する最低高さ [m]（ボール下端が壁上端を越える高さ、直径5cm時 0.115m）"""
BALL_LIFT_MIN_HEIGHT = BALL_REST_HEIGHT + 0.004
"""基準の浮上判定高さ [m]（静止高さ+4mm）"""
BALL_PICK_LIFT_DELTA = 0.100
"""Ver4 純粋把持（Pick）モデルにおける目標持ち上げ変位 [m]（ボール下端が机から+10cmで目標到達）"""
BALL_PICK_STABLE_STEPS = 60
"""Ver4 純粋把持（Pick）モデルにおける安定保持ステップ数（30 Hz × 2.0 秒 = 60 ステップ）"""

FIXED_FINGERTIP_OFFSET = (-0.01289, -0.00022, -0.0986)
MOVING_FINGERTIP_OFFSET = (-0.0068, -0.0766, 0.0189)


def discover_scene_boxes(env: ManagerBasedRLEnv) -> list[str]:
    """シーン内のすべての箱エンティティ名を返す（単箱 ``box``・3色マルチ箱・任意シナリオ箱すべて対応）。"""
    scene_keys = set(env.scene.keys())  # noqa: SIM118
    scenario = getattr(getattr(env, "cfg", None), "_scenario", None)
    if scenario is not None and getattr(scenario, "boxes", None):
        if len(scenario.boxes) == 1:
            return ["box"] if "box" in scene_keys else []
        return [b.id for b in scenario.boxes if b.id in scene_keys]
    if "box" in scene_keys:
        return ["box"]
    preferred = [f"box_{c}" for c in ("red", "blue", "yellow") if f"box_{c}" in scene_keys]
    others = sorted(
        k for k in scene_keys if k.startswith("box_") and "_ball_" not in k and k not in preferred
    )
    return preferred + others


def ball_radius(env: ManagerBasedRLEnv) -> torch.Tensor:
    """各環境のボール半径 [m] を返す（サイズランダム化時は環境ごとに異なる値になる）。"""
    if hasattr(env, "_so101_ball_radius"):
        return env._so101_ball_radius
    cfg_radius = getattr(getattr(env, "cfg", None), "_so101_default_object_radius", None)
    r = float(cfg_radius) if cfg_radius is not None else BALL_RADIUS
    return torch.full((env.num_envs,), r, device=env.device)


def ball_rest_height(env: ManagerBasedRLEnv) -> torch.Tensor:
    """各環境の机（またはマット）上に静止しているボール中心の高さ [m] を返す。"""
    support_height = getattr(env, "_so101_support_height", 0.0)
    return 0.035 + ball_radius(env) + support_height


def ball_lift_min_height(env: ManagerBasedRLEnv) -> torch.Tensor:
    """各環境でボールが机から確実に浮いたと判定する最小高さ [m]（静止高さ + 4mm）を返す。"""
    return ball_rest_height(env) + 0.004


def ball_pick_target_height(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Ver4 純粋把持（Pick）モデルにおける各環境の目標持ち上げ高さ [m]（静止高さ + 4cm）を返す。"""
    return ball_rest_height(env) + BALL_PICK_LIFT_DELTA


def contact_force(env: ManagerBasedRLEnv, sensor_name: str) -> torch.Tensor:
    """センサーが検知した最大の接触力 [N] を返す。"""
    sensor = env.scene.sensors[sensor_name]
    forces = sensor.data.force_matrix_w if sensor.cfg.filter_prim_paths_expr else sensor.data.net_forces_w
    return torch.linalg.vector_norm(forces.torch, dim=-1).reshape(env.num_envs, -1).amax(dim=-1)


def fixed_jaw_ball_force(env: ManagerBasedRLEnv) -> torch.Tensor:
    """固定爪（gripperリンク）が机・マット以外から受けている接触力 [N] を返す。

    ``fixed_jaw_contact`` はOV PhysXの制約でフィルタ無し（全接触の合力）のため、そのままだと机に触れただけで
    「ボールに接触」と誤判定する。``fixed_jaw_support`` が有効な場合は机・マットの力ベクトルを差し引く。
    """
    sensor = env.scene.sensors["fixed_jaw_contact"]
    if sensor.cfg.filter_prim_paths_expr:
        return contact_force(env, "fixed_jaw_contact")
    net = sensor.data.net_forces_w.torch.reshape(env.num_envs, -1, 3).sum(dim=1)
    if "fixed_jaw_support" in env.scene.sensors:
        support = env.scene.sensors["fixed_jaw_support"].data.force_matrix_w.torch
        net = net - support.reshape(env.num_envs, -1, 3).sum(dim=1)
    return torch.linalg.vector_norm(net, dim=-1)


def jaw_contacts(env: ManagerBasedRLEnv, threshold: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    """固定爪・可動爪それぞれがボールに接触しているかを返す。"""
    return fixed_jaw_ball_force(env) > threshold, contact_force(env, "moving_jaw_contact") > threshold


def gripper_openness(env: ManagerBasedRLEnv) -> torch.Tensor:
    """グリッパーの開き具合を [0, 1] に正規化して返す（0=全閉, 1=全開）。"""
    robot = env.scene["robot"]
    joint_id = robot.find_joints("gripper")[0][0]
    position = robot.data.joint_pos.torch[:, joint_id]
    lower, upper = robot.data.soft_joint_pos_limits.torch[:, joint_id].unbind(-1)
    return ((position - lower) / (upper - lower)).clamp(0.0, 1.0)


def fingertip_positions_w(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """固定爪・可動爪の先端パッド中心のワールド座標 [m] を返す。"""
    robot = env.scene["robot"]
    pads = []
    for body, offset in (("gripper", FIXED_FINGERTIP_OFFSET), ("moving_jaw_so101_v1", MOVING_FINGERTIP_OFFSET)):
        body_id = robot.find_bodies(body)[0][0]
        pos, quat = robot.data.body_pos_w.torch[:, body_id], robot.data.body_quat_w.torch[:, body_id]
        pads.append(pos + quat_apply(quat, pos.new_tensor(offset).expand_as(pos)))
    return pads[0], pads[1]


def grasp_center_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """両爪先端の中点（把持中心）のワールド座標 [m] を返す。"""
    fixed, moving = fingertip_positions_w(env)
    return 0.5 * (fixed + moving)


def active_target_object(env: ManagerBasedRLEnv):
    """現在の把持対象エンティティを返す（既定は ``"ball"``、複数オブジェクト時は ``env._so101_active_object_name`` で切替）。"""
    name = getattr(env, "_so101_active_object_name", "ball")
    return env.scene[name]


def ball_grasp_point_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """ボール（または現在の対象オブジェクト）の把持目標点（中心座標）をワールド座標系 [m] で返す。

    ``env._so101_multi_part_names`` と ``env._so101_active_part_idx`` がある場合は、
    各環境ごとに選択されたアクティブ部品の座標を GPU ベクトル化で一括取得する。
    """
    part_names = getattr(env, "_so101_multi_part_names", None)
    part_idx = getattr(env, "_so101_active_part_idx", None)
    if part_names is not None and part_idx is not None:
        stacked = torch.stack([env.scene[n].data.root_pos_w.torch for n in part_names], dim=1)
        env_arange = torch.arange(env.num_envs, device=env.device)
        return stacked[env_arange, part_idx]
    return active_target_object(env).data.root_pos_w.torch


def ball_height(env: ManagerBasedRLEnv) -> torch.Tensor:
    """環境原点に対するボール（または現在の対象オブジェクト）中心の高さ [m] を返す。"""
    return ball_grasp_point_w(env)[:, 2] - env.scene.env_origins[:, 2]


def ball_in_jaws(env: ManagerBasedRLEnv, margin: float = 0.015) -> torch.Tensor:
    """両爪の中心付近（``ボール半径 + margin`` 以内）にボールがあり、かつ両爪がボールに接触している場合に True を返す。"""
    fixed, moving = jaw_contacts(env)
    max_distance = ball_radius(env) + margin
    centered = torch.linalg.vector_norm(grasp_center_w(env) - ball_grasp_point_w(env), dim=-1) < max_distance
    return fixed & moving & centered


def ball_is_holding(env: ManagerBasedRLEnv) -> torch.Tensor:
    """両爪の中心付近でボールを挟み、かつ各環境のサイズに応じた浮上クリアランスを超えている場合に True を返す。"""
    # fixed_jaw_contact が無フィルタの場合でも机・箱接触だけで誤判定しないよう ball_in_jaws（距離条件付き）を使う
    lifted_off_desk = ball_height(env) > ball_lift_min_height(env)
    return ball_in_jaws(env) & lifted_off_desk


def ball_lift_height_progress(env: ManagerBasedRLEnv) -> torch.Tensor:
    """各環境の机上静止高さから、どれだけ上に持ち上がったか [m]（0以上）。"""
    return (ball_height(env) - ball_rest_height(env)).clamp_min(0.0)


def _ball_in_single_box(env: ManagerBasedRLEnv, box_name: str) -> torch.Tensor:
    """指定された名前の箱1つについて、ボール（または現在の対象オブジェクト）がその内側に入っているかを返す。"""
    ball_pos = ball_grasp_point_w(env)
    box_entity = env.scene[box_name]
    box_pos = box_entity.data.root_pos_w.torch
    rel = ball_pos - box_pos
    r = ball_radius(env)
    spawn = box_entity.cfg.spawn
    shape = str(getattr(spawn, "shape", "square"))
    base_size = float(getattr(spawn, "size", BOX_SIZE))
    size_x = float(getattr(spawn, "size_x", None) or base_size)
    size_y = float(getattr(spawn, "size_y", None) or base_size)
    height = float(getattr(spawn, "height", BOX_HEIGHT))
    wall_t = float(getattr(spawn, "wall_thickness", BOX_WALL_THICKNESS))
    if shape == "circle":
        inner_radius = 0.5 * min(size_x, size_y) - wall_t - 0.5 * r
        in_xy = torch.linalg.vector_norm(rel[:, :2], dim=-1) <= inner_radius
    else:
        inner_half_x = 0.5 * size_x - wall_t - 0.5 * r
        inner_half_y = 0.5 * size_y - wall_t - 0.5 * r
        in_xy = (rel[:, 0].abs() <= inner_half_x) & (rel[:, 1].abs() <= inner_half_y)
    in_z = (rel[:, 2] >= wall_t + 0.5 * r) & (rel[:, 2] <= height + r)
    return in_xy & in_z


def ball_in_box(env: ManagerBasedRLEnv) -> torch.Tensor:
    """各環境のボールサイズ・箱形状（単箱・任意マルチ箱）に応じて、ボールがいずれかの箱の内側に入っている場合に True を返す。"""
    box_names = discover_scene_boxes(env)
    if not box_names:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    result = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in box_names:
        result |= _ball_in_single_box(env, name)
    return result
