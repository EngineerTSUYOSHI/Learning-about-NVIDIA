"""計画ドメイン: 3層ハイブリッド連携（VLM認識 → Phase 0接近 → Phase 1 RL把持 → Phase 2〜6 運搬・投入）状態機械。"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import torch

from isaaclab_tutorial.control.fk_trajectory import (
    SO101_ALL_JOINTS,
    calibrate_fk_table,
    compute_pregrasp_z,
    compute_safe_lift_z,
    move_arm_approach_ball_joints,
    move_arm_drop_joints,
    move_arm_horizontal_joints,
    move_arm_vertical_joints,
)
from isaaclab_tutorial.perception.camera_geometry import get_overhead_camera_params
from isaaclab_tutorial.perception.vlm_client import (
    SLOT_OFFSETS,
    SLOT_OFFSETS_BY_SHAPE,
    ask_local_vlm_ball_position,
    ask_local_vlm_empty_slot,
    resolve_target_box_color,
)
from isaaclab_tutorial.tasks.place_vial.mdp.task import (
    BOX_HEIGHT,
    BOX_SIZE,
    active_target_object,
    ball_height,
    ball_is_holding,
    ball_lift_min_height,
    ball_radius,
    discover_scene_boxes,
    grasp_center_w,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def resolve_active_box(
    env: ManagerBasedRLEnv, origins: torch.Tensor
) -> tuple[str, str | None, torch.Tensor, tuple[str, float, float, float], list[tuple[str, float, float, float, float]]]:
    """シーンから対象箱を解決する（単箱 ``box``・3色マルチ箱・任意シナリオの複数箱に対応）。

    対象箱の指定は ``env._so101_target_box`` を優先し、未設定時のみレガシー互換で
    環境変数 ``SO101_TARGET_BOX`` を参照する。

    Returns:
        ``(box_name, color_key, box_local_pos, (shape, size_x, size_y, height), all_box_footprints)``
    """
    all_names = discover_scene_boxes(env)
    multi_names = [b for b in all_names if b != "box"]
    if multi_names:
        explicit_target = getattr(env, "_so101_target_box", None)
        if explicit_target is not None:
            raw_target = str(explicit_target).strip()
        else:
            raw_target = os.environ.get("SO101_TARGET_BOX", "").strip()

        box_name: str | None = None
        if raw_target:
            low = raw_target.lower()
            for cand in multi_names:
                if low in (cand.lower(), cand.lower().removeprefix("box_")):
                    box_name = cand
                    break
            if box_name is None:
                try:
                    resolved_color = resolve_target_box_color(raw_target)
                    cand_name = f"box_{resolved_color}"
                    if cand_name in multi_names:
                        box_name = cand_name
                except ValueError:
                    pass
        if box_name is None:
            box_name = multi_names[0]
        color_key: str | None = box_name.removeprefix("box_")
    else:
        color_key = None
        box_name = "box"

    box_entity = env.scene[box_name]
    box_local = box_entity.data.root_pos_w.torch - origins
    spawn = box_entity.cfg.spawn
    shape = str(getattr(spawn, "shape", "square"))
    base_size = float(getattr(spawn, "size", BOX_SIZE))
    size_x = float(getattr(spawn, "size_x", None) or base_size)
    size_y = float(getattr(spawn, "size_y", None) or base_size)
    height = float(getattr(spawn, "height", BOX_HEIGHT))

    footprints: list[tuple[str, float, float, float, float]] = []
    for name in all_names:
        ent = env.scene[name]
        pos = ent.data.root_pos_w.torch[0] - origins[0]
        sp = ent.cfg.spawn
        sp_shape = str(getattr(sp, "shape", "square"))
        sp_base = float(getattr(sp, "size", BOX_SIZE))
        sp_sx = float(getattr(sp, "size_x", None) or sp_base)
        sp_sy = float(getattr(sp, "size_y", None) or sp_base)
        footprints.append((sp_shape, float(pos[0]), float(pos[1]), sp_sx, sp_sy))

    return box_name, color_key, box_local, (shape, size_x, size_y, height), footprints


def ensure_vlm_state(env: ManagerBasedRLEnv) -> None:
    """環境上に3層アーキテクチャ連携（VLM + 決定論的移動メソッド）用の状態テンソルとFKテーブルを初期化する。"""
    if hasattr(env, "_so101_vlm_initialized"):
        return
    n = env.num_envs
    device = env.device
    robot = env.scene["robot"]
    arm_joint_ids, _ = robot.find_joints(list(SO101_ALL_JOINTS[:5]), preserve_order=True)
    all_joint_ids, _ = robot.find_joints(list(SO101_ALL_JOINTS), preserve_order=True)

    env._so101_vlm_initialized = True
    env._so101_vlm_arm_joint_ids = arm_joint_ids
    env._so101_vlm_all_joint_ids = all_joint_ids
    # phase: 0=APPROACH_BALL(関数), 1=RL_PICK(RL), 2=LIFT_VERTICAL, 3=MOVE_HORIZONTAL, 4=DROP_VERTICAL, 5=RELEASE, 6=RETRACT
    env._so101_vlm_phase = torch.zeros(n, dtype=torch.long, device=device)
    env._so101_vlm_phase_timer = torch.zeros(n, dtype=torch.long, device=device)
    env._so101_vlm_queried = torch.zeros(n, dtype=torch.bool, device=device)
    env._so101_vlm_ball_xy = torch.zeros((n, 2), dtype=torch.float32, device=device)
    env._so101_vlm_slot_offset = torch.zeros((n, 2), dtype=torch.float32, device=device)
    env._so101_vlm_saved_lift_xy = torch.zeros((n, 2), dtype=torch.float32, device=device)
    env._so101_vlm_saved_wrist_roll = torch.full((n,), -0.8044, dtype=torch.float32, device=device)
    env._so101_vlm_target_q = torch.zeros((n, 5), dtype=torch.float32, device=device)
    env._so101_vlm_cmd_q = torch.zeros((n, 5), dtype=torch.float32, device=device)
    env._so101_vlm_fk_table: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def update_vlm_transport_state(env: ManagerBasedRLEnv) -> None:
    """開始直後のVLM認識（箱外ボール位置＋指示箱の空きスロット）、および全フェーズ（接近→RL把持→運搬→リリース）の状態を更新する。"""
    ensure_vlm_state(env)
    origins = env.scene.env_origins
    box_name, box_color_key, box_local, (box_shape, box_size_x, box_size_y, box_height), all_box_footprints = (
        resolve_active_box(env, origins)
    )
    ball_local = active_target_object(env).data.root_pos_w.torch - origins
    external_control = bool(getattr(env, "_so101_vlm_external_control", False))

    # 0. 把持中の接触状態を乱さないよう、アームがホーム姿勢にある開始時点でFKテーブルを事前構築しておく
    if env._so101_vlm_fk_table is None:
        env._so101_vlm_fk_table = calibrate_fk_table(env)

    # 1. エピソード開始直後（外部クローズドループ制御でない場合のみ）に全体カメラでボール位置と空きスロットを記憶する
    if not external_control and (env.episode_length_buf >= 1).any() and not env._so101_vlm_queried.all():
        vlm_mode = os.environ.get("SO101_VLM_MODE", "auto").lower()
        vlm_url = os.environ.get("SO101_VLM_URL", "http://localhost:11434/api/chat")
        vlm_model = os.environ.get("SO101_VLM_MODEL", "gemma4:12b")

        default_ball_xy = ball_local[:, :2].clone()
        if hasattr(env, "_so101_multibox_empty_slots") and (
            box_name in env._so101_multibox_empty_slots
            or (box_color_key is not None and box_color_key in env._so101_multibox_empty_slots)
        ):
            slot_key = box_name if box_name in env._so101_multibox_empty_slots else box_color_key
            default_offset = env._so101_multibox_empty_slots[slot_key].clone()
        else:
            default_offset = getattr(
                env, "_so101_empty_slot_offset", torch.zeros((env.num_envs, 2), device=env.device)
            ).clone()
        env._so101_vlm_ball_xy[:] = default_ball_xy
        env._so101_vlm_slot_offset[:] = default_offset

        target_tag = f"{box_name}({box_color_key})" if box_color_key is not None else box_name
        if vlm_mode != "mock" and "overhead_camera" in env.scene.sensors:
            env.scene.sensors["overhead_camera"].update(dt=env.step_dt)
            rgb = env.scene.sensors["overhead_camera"].data.output["rgb"].torch
            cam_pos, focal_length, horizontal_aperture = get_overhead_camera_params(env)
            box_xy = (float(box_local[0, 0]), float(box_local[0, 1]))
            ball_z = float(0.035 + ball_radius(env)[0])

            # ① 箱外ボールの位置推定
            try:
                bx, by = ask_local_vlm_ball_position(
                    rgb,
                    ball_z=ball_z,
                    box_local_xy=box_xy,
                    cam_pos=cam_pos,
                    focal_length=focal_length,
                    horizontal_aperture=horizontal_aperture,
                    vlm_url=vlm_url,
                    vlm_model=vlm_model,
                    box_shape=box_shape,
                    box_size_x=box_size_x,
                    box_size_y=box_size_y,
                    exclude_boxes=all_box_footprints,
                )
                env._so101_vlm_ball_xy[:, 0] = bx
                env._so101_vlm_ball_xy[:, 1] = by
                err_cm = math.hypot(bx - float(default_ball_xy[0, 0]), by - float(default_ball_xy[0, 1])) * 100.0
                print(
                    f"[VLM判定] 箱外ボール位置: ({bx:.3f}, {by:.3f}) "
                    f"(正解: ({float(default_ball_xy[0, 0]):.3f}, {float(default_ball_xy[0, 1]):.3f}), 誤差: {err_cm:.1f}cm)"
                )
            except Exception as err:
                raise RuntimeError(
                    f"[VLM判定エラー] ボール位置推定に失敗しました（モック自動切替無効、モック実行には --mock_vlm / SO101_VLM_MODE=mock を指定）: {err}"
                ) from err

            # ② 指示箱の空きスロット判定（箱内既存ボールがある場合はVLM判定、空トレイなら中央(0,0)へ投入）
            has_initial_balls = f"{box_name}_ball_0" in env.scene.keys()  # noqa: SIM118
            if not has_initial_balls:
                env._so101_vlm_slot_offset[:] = 0.0
                print(f"[VLM判定] 対象箱={target_tag} は空トレイのため中央 (+0.000, +0.000) を投入先とします")
            else:
                try:
                    slot_key = ask_local_vlm_empty_slot(
                        rgb,
                        box_local_xy=box_xy,
                        cam_pos=cam_pos,
                        focal_length=focal_length,
                        horizontal_aperture=horizontal_aperture,
                        vlm_url=vlm_url,
                        vlm_model=vlm_model,
                        box_shape=box_shape,
                        box_size_x=box_size_x,
                        box_size_y=box_size_y,
                        box_height=box_height,
                        box_color_key=box_color_key,
                    )
                    slot_table = SLOT_OFFSETS_BY_SHAPE.get(box_shape, SLOT_OFFSETS)
                    dx, dy = slot_table[slot_key]
                    env._so101_vlm_slot_offset[:, 0] = dx
                    env._so101_vlm_slot_offset[:, 1] = dy
                    print(
                        f"[VLM判定] 対象箱={target_tag} 判定スロット({box_shape}): {slot_key} -> offset=({dx:+.3f}, {dy:+.3f}) "
                        f"(正解: ({float(default_offset[0, 0]):+.3f}, {float(default_offset[0, 1]):+.3f}))"
                    )
                except Exception as err:
                    raise RuntimeError(
                        f"[VLM判定エラー] 対象箱={target_tag} の空きスロット判定に失敗しました（モック自動切替無効）: {err}"
                    ) from err
        else:
            print(
                f"[VLM判定] 対象箱={target_tag} ボール位置・空きスロット座標を記憶(モック): "
                f"ball=({float(default_ball_xy[0, 0]):.3f}, {float(default_ball_xy[0, 1]):.3f}), "
                f"slot_offset=({float(default_offset[0, 0]):+.3f}, {float(default_offset[0, 1]):+.3f})"
            )

        env._so101_vlm_queried[:] = True

    # 2. フェーズ別シーケンス制御
    phase = env._so101_vlm_phase
    holding = ball_is_holding(env)
    pregrasp_clearance = float(getattr(env, "_so101_vlm_pregrasp_clearance", 0.045))
    pregrasp_z = compute_pregrasp_z(env, clearance=pregrasp_clearance)
    lift_z = compute_safe_lift_z(env, box_height=box_height)
    target_xy_local = box_local[:, :2] + env._so101_vlm_slot_offset
    tcp_local = grasp_center_w(env) - origins
    arm_joint_ids = env._so101_vlm_arm_joint_ids
    current_arm_q = env.scene["robot"].data.joint_pos.torch[:, arm_joint_ids]
    current_wrist_roll = current_arm_q[:, 4]

    # Phase -2: LOOK_AROUND（アームを横へ大きく避けて直下の死角を俯瞰カメラで確認する姿勢）
    in_look = phase == -2
    if in_look.any():
        look_arm_q = torch.tensor([1.15, -1.35, 1.25, 0.80, -0.8044], device=env.device).unsqueeze(0).expand_as(current_arm_q)
        env._so101_vlm_target_q = torch.where(in_look.unsqueeze(-1), look_arm_q, env._so101_vlm_target_q)
        env._so101_vlm_phase_timer = torch.where(in_look, env._so101_vlm_phase_timer + 1, env._so101_vlm_phase_timer)

    # Phase -1: GO_HOME（クローズドループの observe() 前にホーム姿勢へ退避）
    in_home = phase == -1
    if in_home.any():
        from isaaclab_tutorial.tasks.place_vial.config.so101.env_cfg import WORKSHOP_INITIAL_JOINT_POSITION

        home_arm_q = torch.tensor(WORKSHOP_INITIAL_JOINT_POSITION[:5], device=env.device).unsqueeze(0).expand_as(current_arm_q)
        env._so101_vlm_target_q = torch.where(in_home.unsqueeze(-1), home_arm_q, env._so101_vlm_target_q)
        env._so101_vlm_phase_timer = torch.where(in_home, env._so101_vlm_phase_timer + 1, env._so101_vlm_phase_timer)

    # Phase 0: 関数によるボール真上（プレグラスプ位置）への接近移動
    in_phase0 = phase == 0
    if in_phase0.any():
        queried = env._so101_vlm_queried
        q_approach = move_arm_approach_ball_joints(
            env, env._so101_vlm_ball_xy, pregrasp_z, env._so101_vlm_saved_wrist_roll
        )
        q_phase0 = torch.where(queried.unsqueeze(-1), q_approach, current_arm_q)
        env._so101_vlm_target_q = torch.where(in_phase0.unsqueeze(-1), q_phase0, env._so101_vlm_target_q)
        env._so101_vlm_phase_timer = torch.where(
            in_phase0 & queried, env._so101_vlm_phase_timer + 1, env._so101_vlm_phase_timer
        )

        xy_dist_ball = torch.linalg.vector_norm(tcp_local[:, :2] - env._so101_vlm_ball_xy, dim=-1)
        z_err_ball = (tcp_local[:, 2] - pregrasp_z).abs()
        approach_done = in_phase0 & queried & (
            ((xy_dist_ball < 0.015) & (z_err_ball < 0.025))
            | ((env._so101_vlm_phase_timer >= 90) & (xy_dist_ball < 0.045) & (z_err_ball < 0.045))
        )
        if approach_done.any():
            env._so101_vlm_phase = torch.where(approach_done, torch.tensor(1, device=env.device), env._so101_vlm_phase)
            env._so101_vlm_phase_timer = torch.where(
                approach_done, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer
            )
            phase = env._so101_vlm_phase
            print(
                f"[3層連携] ボール真上到達 (xy誤差={float(xy_dist_ball[0])*100:.1f}cm, "
                f"tcp_z={float(tcp_local[0, 2]):.3f}m) -> RL把持フェーズへ移行"
            )

    # Phase 1: RLモデルによる把持＆浮上中 -> 机から浮上＆把持確認でPhase 2（垂直上昇）へ移行
    newly_grasped = (phase == 1) & holding & (ball_height(env) >= (ball_lift_min_height(env) + 0.008))
    if newly_grasped.any():
        env._so101_vlm_saved_wrist_roll = torch.where(
            newly_grasped, current_wrist_roll, env._so101_vlm_saved_wrist_roll
        )
        env._so101_vlm_saved_lift_xy = torch.where(
            newly_grasped.unsqueeze(-1), tcp_local[:, :2], env._so101_vlm_saved_lift_xy
        )
        env._so101_vlm_cmd_q = torch.where(
            newly_grasped.unsqueeze(-1), current_arm_q, env._so101_vlm_cmd_q
        )
        env._so101_vlm_phase = torch.where(newly_grasped, torch.tensor(2, device=env.device), env._so101_vlm_phase)
        env._so101_vlm_phase_timer = torch.where(newly_grasped, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer)
        phase = env._so101_vlm_phase
        print(f"[3層連携] 把持完了を検知 -> プログラム垂直持ち上げフェーズへ移行 (lift_z={float(lift_z[0]):.3f}m)")

    # Phase 2: 垂直上昇（固定した把持XYのまま真上に lift_z まで持ち上げる）
    in_phase2 = phase == 2
    if in_phase2.any():
        q_lift = move_arm_vertical_joints(
            env, lift_z, env._so101_vlm_saved_wrist_roll, lift_xy_local=env._so101_vlm_saved_lift_xy
        )
        env._so101_vlm_target_q = torch.where(in_phase2.unsqueeze(-1), q_lift, env._so101_vlm_target_q)
        env._so101_vlm_phase_timer = torch.where(
            in_phase2, env._so101_vlm_phase_timer + 1, env._so101_vlm_phase_timer
        )
        joint_err = (q_lift - current_arm_q).abs().amax(dim=-1)
        lift_reached = in_phase2 & (
            (tcp_local[:, 2] >= (lift_z - 0.015))
            | ((joint_err < 0.035) & (tcp_local[:, 2] >= (lift_z - 0.025)))
            | ((env._so101_vlm_phase_timer >= 60) & (tcp_local[:, 2] >= (lift_z - 0.030)))
        )
        if lift_reached.any():
            env._so101_vlm_phase = torch.where(lift_reached, torch.tensor(3, device=env.device), env._so101_vlm_phase)
            env._so101_vlm_phase_timer = torch.where(lift_reached, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer)
            print(
                f"[3層連携] 垂直持ち上げ完了 (tcp_z={float(tcp_local[0, 2]):.3f}m) -> 空きスロット水平移動フェーズへ移行"
            )

    # Phase 3: 水平移動（lift_z を維持したまま空きスロット直上へ運搬）
    in_phase3 = phase == 3
    if in_phase3.any():
        q_move = move_arm_horizontal_joints(env, target_xy_local, lift_z, env._so101_vlm_saved_wrist_roll)
        env._so101_vlm_target_q = torch.where(in_phase3.unsqueeze(-1), q_move, env._so101_vlm_target_q)
        env._so101_vlm_phase_timer = torch.where(
            in_phase3, env._so101_vlm_phase_timer + 1, env._so101_vlm_phase_timer
        )
        xy_dist = torch.linalg.vector_norm(tcp_local[:, :2] - target_xy_local, dim=-1)
        ball_xy_speed = torch.linalg.vector_norm(active_target_object(env).data.root_lin_vel_w.torch[:, :2], dim=-1)
        aligned_and_calm = in_phase3 & (
            ((xy_dist < 0.015) & (ball_xy_speed < 0.06))
            | ((env._so101_vlm_phase_timer >= 90) & (xy_dist < 0.045) & (ball_xy_speed < 0.08))
        )
        if aligned_and_calm.any():
            env._so101_vlm_phase = torch.where(aligned_and_calm, torch.tensor(4, device=env.device), env._so101_vlm_phase)
            env._so101_vlm_phase_timer = torch.where(aligned_and_calm, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer)
            print(
                f"[3層連携] 空きスロット真上到達＆静止 (xy誤差={float(xy_dist[0])*100:.1f}cm) -> 垂直降下フェーズへ移行"
            )

    # Phase 4: 垂直降下（箱の縁付近 drop_z へ降ろす）
    in_phase4 = phase == 4
    if in_phase4.any():
        drop_z = box_local[:, 2] + box_height - 0.25 * ball_radius(env)
        q_drop = move_arm_drop_joints(env, target_xy_local, drop_z, env._so101_vlm_saved_wrist_roll)
        env._so101_vlm_target_q = torch.where(in_phase4.unsqueeze(-1), q_drop, env._so101_vlm_target_q)
        env._so101_vlm_phase_timer = torch.where(in_phase4, env._so101_vlm_phase_timer + 1, env._so101_vlm_phase_timer)
        z_reached = tcp_local[:, 2] <= (drop_z + 0.015)
        dropped_ready = in_phase4 & (z_reached | (env._so101_vlm_phase_timer >= 20))
        if dropped_ready.any():
            env._so101_vlm_phase = torch.where(dropped_ready, torch.tensor(5, device=env.device), env._so101_vlm_phase)
            env._so101_vlm_phase_timer = torch.where(dropped_ready, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer)
            print("[3層連携] 降下完了 -> リリースフェーズ（指を開く）へ移行")

    # Phase 5: リリース（指を開く）
    in_phase5 = phase == 5
    if in_phase5.any():
        env._so101_vlm_phase_timer = torch.where(in_phase5, env._so101_vlm_phase_timer + 1, env._so101_vlm_phase_timer)
        release_done = in_phase5 & (env._so101_vlm_phase_timer >= 10)
        if release_done.any():
            env._so101_vlm_phase = torch.where(release_done, torch.tensor(6, device=env.device), env._so101_vlm_phase)
            env._so101_vlm_phase_timer = torch.where(release_done, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer)
            print("[3層連携] リリース完了 -> 上空退避フェーズへ移行")

    # Phase 6: 退避（アームを少し上へ引き上げる）
    in_phase6 = phase == 6
    if in_phase6.any():
        q_retract = move_arm_horizontal_joints(env, target_xy_local, lift_z, env._so101_vlm_saved_wrist_roll)
        env._so101_vlm_target_q = torch.where(in_phase6.unsqueeze(-1), q_retract, env._so101_vlm_target_q)
