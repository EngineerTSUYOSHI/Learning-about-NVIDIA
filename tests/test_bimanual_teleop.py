"""双腕 SO-ARM101 テレオペモジュール（プロトコル・IK入力更新・HDF5録画）の単体テスト。"""

from __future__ import annotations

import socket
import time

import numpy as np
import pytest

from isaaclab_tutorial.teleop.bimanual_ik import BimanualTeleopController, TeleopConfig
from isaaclab_tutorial.teleop.protocol import DualSenseState, TeleopStateReceiver, apply_deadzone
from isaaclab_tutorial.teleop.recorder import BimanualDemoRecorder, load_episode


@pytest.mark.unit
def test_deadzone_and_protocol_roundtrip():
    assert apply_deadzone(0.05, deadzone=0.10) == 0.0
    assert apply_deadzone(-0.09, deadzone=0.10) == 0.0
    assert apply_deadzone(1.0, deadzone=0.10) == pytest.approx(1.0)
    assert apply_deadzone(-0.55, deadzone=0.10) == pytest.approx(-0.5)

    orig = DualSenseState(lx=0.5, ly=-0.25, rx=-0.8, ry=0.9, l2=0.7, r2=0.3, l1=True, save_btn=True, dpad_y=1)
    restored = DualSenseState.from_json_line(orig.to_json_line())
    assert restored == orig


@pytest.mark.unit
def test_tcp_receiver_and_button_edge_events():
    receiver = TeleopStateReceiver(host="127.0.0.1", port=0)
    receiver.start()
    try:
        sock = socket.create_connection(("127.0.0.1", receiver.bound_port), timeout=2.0)
        try:
            # save_btn を 2 フレーム連続で True にしてもエッジイベントは 1 回だけ発生する
            st1 = DualSenseState(lx=0.4, ly=0.6, save_btn=True)
            st2 = DualSenseState(lx=0.4, ly=0.6, save_btn=True)
            st3 = DualSenseState(lx=0.4, ly=0.6, save_btn=False, discard_btn=True)
            sock.sendall(st1.to_json_line() + st2.to_json_line() + st3.to_json_line())

            deadline = time.monotonic() + 2.0
            events: list[str] = []
            while time.monotonic() < deadline and len(events) < 2:
                events.extend(receiver.pop_events())
                time.sleep(0.02)

            assert events == ["save", "discard"]
            latest = receiver.get_state()
            assert latest.lx == pytest.approx(0.4)
            assert latest.ly == pytest.approx(0.6)
        finally:
            sock.close()
    finally:
        receiver.stop()


@pytest.mark.unit
def test_bimanual_controller_simultaneous_updates():
    cfg = TeleopConfig(xy_speed_mps=0.20, z_speed_mps=0.10, roll_speed_radps=1.0, deadzone=0.0)
    ctrl = BimanualTeleopController(cfg)
    l_init = ctrl.left.as_xyz()
    r_init = ctrl.right.as_xyz()

    # 左スティック上(+ly)・右倒し(+lx) → 左腕は +X, -Y へ移動
    # 右スティック下(-ry)・R1押下 → 右腕は -Z へ移動
    # L2=1.0 → 左グリッパ全閉, R2=0.0 → 右グリッパ全開
    st = DualSenseState(lx=1.0, ly=1.0, rx=0.0, ry=-1.0, l1=False, r1=True, l2=1.0, r2=0.0)
    ctrl.update_from_dualsense(st, dt=0.5)

    assert ctrl.left.x == pytest.approx(l_init[0] + 0.10)
    assert ctrl.left.y == pytest.approx(l_init[1] - 0.10)
    assert ctrl.left.z == pytest.approx(l_init[2])
    assert ctrl.left.gripper_rad == pytest.approx(cfg.gripper_closed_rad)

    assert ctrl.right.x == pytest.approx(r_init[0])
    assert ctrl.right.z == pytest.approx(r_init[2] - 0.05)
    assert ctrl.right.gripper_rad == pytest.approx(cfg.gripper_open_rad)

    # 一時停止中は目標値が変化しない
    ctrl.paused = True
    prev_left_x = ctrl.left.x
    ctrl.update_from_dualsense(DualSenseState(ly=1.0), dt=0.5)
    assert ctrl.left.x == pytest.approx(prev_left_x)


@pytest.mark.unit
def test_demo_recorder_hdf5_roundtrip(tmp_path):
    h5py = pytest.importorskip("h5py")
    assert h5py is not None

    out = tmp_path / "test_bimanual.hdf5"
    rec = BimanualDemoRecorder(output_path=out, control_hz=60, record_cameras=True)

    for step in range(5):
        rec.record_step(
            left_joint_pos=np.full(6, step * 0.1, dtype=np.float32),
            left_joint_vel=np.zeros(6, dtype=np.float32),
            right_joint_pos=np.full(6, -step * 0.1, dtype=np.float32),
            right_joint_vel=np.zeros(6, dtype=np.float32),
            left_ee_pos=np.array([0.2, 0.18, 0.15], dtype=np.float32),
            right_ee_pos=np.array([0.2, -0.18, 0.15], dtype=np.float32),
            box_pose=np.array([0.31, 0.0, 0.035, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            balls_pose=np.zeros((4, 7), dtype=np.float32),
            action=np.full(12, step * 0.05, dtype=np.float32),
            images={
                "overhead": np.zeros((24, 32, 3), dtype=np.uint8),
                "left_wrist": np.full((24, 32, 3), 128, dtype=np.uint8),
                "right_wrist": np.full((24, 32, 3), 255, dtype=np.uint8),
            },
        )

    demo_name = rec.save_episode(success=True)
    assert demo_name == "demo_0"
    assert rec.saved_episodes == 1
    assert rec.current_steps == 0

    loaded = load_episode(out, episode_index=0)
    assert loaded["actions"].shape == (5, 12)
    assert loaded["attrs"]["control_hz"] == 60
    assert loaded["attrs"]["success"]
    assert set(loaded["camera_names"]) == {"overhead", "left_wrist", "right_wrist"}


@pytest.mark.unit
def test_build_remote_ssh_command_cross_platform():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ps5_teleop_client.py"
    spec = importlib.util.spec_from_file_location("ps5_teleop_client_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cmd = mod.build_remote_ssh_command(
        ssh_target="ubuntu@13.197.136.98",
        port=8765,
        ssh_key="~/.ssh/isaac-sim-dev.pem",
        remote_dir="~/isaac/Learning-about-NVIDIA",
        output="demos/test_run.hdf5",
        warehouse="local/company_wh/scene.usd",
        visualizer="newton",
        no_cameras=True,
    )
    assert cmd[0] == "ssh"
    assert "-tt" in cmd
    assert "-L" in cmd and "8765:127.0.0.1:8765" in cmd
    assert "-i" in cmd
    assert cmd[-2] == "ubuntu@13.197.136.98"
    remote_cmd = cmd[-1]
    assert 'cd "$HOME"/isaac/Learning-about-NVIDIA && exec uv run python scripts/teleop_bimanual.py' in remote_cmd
    assert "export BIMANUAL_WAREHOUSE_USD=local/company_wh/scene.usd;" in remote_cmd
    assert "--output demos/test_run.hdf5" in remote_cmd
    assert "--visualizer newton" in remote_cmd
    assert "--no-cameras" in remote_cmd
    assert "presets=newton_mjwarp,newton_renderer" in remote_cmd
    assert 'export PATH="$HOME/.local/bin:$PATH"' in remote_cmd
    assert "/tmp/.X11-unix/X*" in remote_cmd


@pytest.mark.unit
def test_tcp_receiver_rejects_http_and_counts_rx():
    receiver = TeleopStateReceiver(host="127.0.0.1", port=0)
    receiver.start()
    try:
        # 不正な HTTP 接続は即切断され、後続の正規 PS5 クライアントをブロックしない
        bad = socket.create_connection(("127.0.0.1", receiver.bound_port), timeout=2.0)
        try:
            bad.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1:8765\r\n\r\n")
            time.sleep(0.1)
        finally:
            bad.close()

        good = socket.create_connection(("127.0.0.1", receiver.bound_port), timeout=2.0)
        try:
            good.sendall(DualSenseState(lx=0.5, ly=0.25).to_json_line())
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and receiver.rx_count < 1:
                time.sleep(0.02)
            assert receiver.rx_count >= 1
            assert receiver.get_state().lx == pytest.approx(0.5)
        finally:
            good.close()
    finally:
        receiver.stop()


@pytest.mark.unit
def test_export_bimanual_video_mp4(tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("imageio")
    import importlib.util
    from pathlib import Path

    h5_path = tmp_path / "mini.hdf5"
    rec = BimanualDemoRecorder(output_path=h5_path, control_hz=30, record_cameras=True)
    for step in range(4):
        rec.record_step(
            left_joint_pos=np.zeros(6, dtype=np.float32),
            left_joint_vel=np.zeros(6, dtype=np.float32),
            right_joint_pos=np.zeros(6, dtype=np.float32),
            right_joint_vel=np.zeros(6, dtype=np.float32),
            left_ee_pos=np.zeros(3, dtype=np.float32),
            right_ee_pos=np.zeros(3, dtype=np.float32),
            box_pose=np.zeros(7, dtype=np.float32),
            balls_pose=np.zeros((4, 7), dtype=np.float32),
            action=np.zeros(12, dtype=np.float32),
            images={
                "left_wrist": np.full((64, 80, 3), step * 40, dtype=np.uint8),
                "overhead": np.full((64, 80, 3), 100, dtype=np.uint8),
                "right_wrist": np.full((64, 80, 3), 200, dtype=np.uint8),
            },
        )
    rec.save_episode(success=True)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "export_bimanual_video.py"
    spec = importlib.util.spec_from_file_location("export_bimanual_video_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_mp4 = tmp_path / "mini_demo_0.mp4"
    result = mod.export_episode_to_mp4(h5_path, "demo_0", out_mp4)
    assert result == out_mp4
    assert out_mp4.exists()
    assert out_mp4.stat().st_size > 0


@pytest.mark.unit
def test_compose_preview_frame_layout():
    from isaaclab_tutorial.teleop.camera_preview import PREVIEW_HEADER_HEIGHT, compose_preview_frame

    imgs = {
        "overhead": np.full((240, 320, 3), 100, dtype=np.uint8),
        "left_wrist": np.full((240, 320, 3), 50, dtype=np.uint8),
        "right_wrist": np.full((240, 320, 3), 200, dtype=np.uint8),
    }
    frame = compose_preview_frame(imgs)
    assert frame is not None
    assert frame.shape == (240 + PREVIEW_HEADER_HEIGHT, 960, 3)
    assert frame.dtype == np.uint8
    # 左=left_wrist(50), 中央=overhead(100), 右=right_wrist(200) の順に並ぶこと
    assert int(frame[PREVIEW_HEADER_HEIGHT + 10, 10, 0]) == 50
    assert int(frame[PREVIEW_HEADER_HEIGHT + 10, 330, 0]) == 100
    assert int(frame[PREVIEW_HEADER_HEIGHT + 10, 650, 0]) == 200


@pytest.mark.unit
def test_recorder_task_prompt_and_min_steps_guard(tmp_path):
    pytest.importorskip("h5py")
    out = tmp_path / "guard.hdf5"
    rec = BimanualDemoRecorder(output_path=out, control_hz=60, record_cameras=False, default_task="Pack balls", min_steps=3)

    def _add():
        rec.record_step(
            left_joint_pos=np.zeros(6, dtype=np.float32),
            left_joint_vel=np.zeros(6, dtype=np.float32),
            right_joint_pos=np.zeros(6, dtype=np.float32),
            right_joint_vel=np.zeros(6, dtype=np.float32),
            left_ee_pos=np.zeros(3, dtype=np.float32),
            right_ee_pos=np.zeros(3, dtype=np.float32),
            box_pose=np.zeros(7, dtype=np.float32),
            balls_pose=np.zeros((4, 7), dtype=np.float32),
            action=np.zeros(12, dtype=np.float32),
        )

    _add()
    _add()
    # 2 < 3 なので誤保存ガードでスキップされる（バッファも消えない）
    assert rec.save_episode(success=True) is None
    assert rec.current_steps == 2

    _add()
    assert rec.save_episode(success=True, task="Put blue balls in box") == "demo_0"
    loaded = load_episode(out, episode_index=0)
    assert loaded["attrs"]["task"] == "Put blue balls in box"


@pytest.mark.unit
def test_convert_hdf5_to_lerobot_dataset(tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("pyarrow")
    pytest.importorskip("imageio")
    import importlib.util
    import json
    from pathlib import Path

    import pyarrow.parquet as pq

    h5_path = tmp_path / "demos.hdf5"
    rec = BimanualDemoRecorder(output_path=h5_path, control_hz=60, record_cameras=True)
    for step in range(4):
        rec.record_step(
            left_joint_pos=np.full(6, 0.1 * step, dtype=np.float32),
            left_joint_vel=np.zeros(6, dtype=np.float32),
            right_joint_pos=np.full(6, -0.1 * step, dtype=np.float32),
            right_joint_vel=np.zeros(6, dtype=np.float32),
            left_ee_pos=np.zeros(3, dtype=np.float32),
            right_ee_pos=np.zeros(3, dtype=np.float32),
            box_pose=np.zeros(7, dtype=np.float32),
            balls_pose=np.zeros((4, 7), dtype=np.float32),
            action=np.full(12, 0.05 * step, dtype=np.float32),
            images={
                "overhead": np.full((32, 48, 3), 80, dtype=np.uint8),
                "left_wrist": np.full((32, 48, 3), 120, dtype=np.uint8),
                "right_wrist": np.full((32, 48, 3), 160, dtype=np.uint8),
            },
        )
    rec.save_episode(success=True, task="Pack blue balls")

    # 1 step の極短エピソードは min_steps=3 でスキップされることも検証
    rec.record_step(
        left_joint_pos=np.zeros(6, dtype=np.float32),
        left_joint_vel=np.zeros(6, dtype=np.float32),
        right_joint_pos=np.zeros(6, dtype=np.float32),
        right_joint_vel=np.zeros(6, dtype=np.float32),
        left_ee_pos=np.zeros(3, dtype=np.float32),
        right_ee_pos=np.zeros(3, dtype=np.float32),
        box_pose=np.zeros(7, dtype=np.float32),
        balls_pose=np.zeros((4, 7), dtype=np.float32),
        action=np.zeros(12, dtype=np.float32),
        images={
            "overhead": np.zeros((32, 48, 3), dtype=np.uint8),
            "left_wrist": np.zeros((32, 48, 3), dtype=np.uint8),
            "right_wrist": np.zeros((32, 48, 3), dtype=np.uint8),
        },
    )
    rec.save_episode(success=True, task="Pack blue balls")

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "convert_hdf5_to_lerobot.py"
    spec = importlib.util.spec_from_file_location("convert_hdf5_to_lerobot_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "lerobot_ds"
    info = mod.convert_hdf5_to_lerobot([h5_path], out_dir, min_steps=3)
    assert info["codebase_version"] == "v2.1"
    assert info["total_episodes"] == 1
    assert info["total_frames"] == 4
    assert info["fps"] == 60
    assert (out_dir / "meta" / "info.json").exists()
    assert (out_dir / "meta" / "tasks.jsonl").exists()
    assert (out_dir / "meta" / "episodes.jsonl").exists()
    assert (out_dir / "meta" / "episodes_stats.jsonl").exists()

    table = pq.read_table(out_dir / "data" / "chunk-000" / "episode_000000.parquet")
    assert table.num_rows == 4
    assert "observation.state" in table.column_names
    assert "action" in table.column_names
    for cam in ("overhead", "left_wrist", "right_wrist"):
        mp4 = out_dir / "videos" / "chunk-000" / f"observation.images.{cam}" / "episode_000000.mp4"
        assert mp4.exists() and mp4.stat().st_size > 0
    tasks_lines = (out_dir / "meta" / "tasks.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(tasks_lines[0])["task"] == "Pack blue balls"


@pytest.mark.unit
def test_bimanual_act_policy_train_save_load_and_chunk_runner(tmp_path):
    import torch

    from isaaclab_tutorial.teleop.act_policy import (
        ActionChunkRunner,
        BimanualACTConfig,
        BimanualACTPolicy,
        load_act_checkpoint,
        save_act_checkpoint,
    )

    cfg = BimanualACTConfig(
        chunk_size=6,
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        latent_dim=8,
        image_size=(64, 64),
        pretrained_backbone=False,
    )
    policy = BimanualACTPolicy(cfg)
    state = torch.randn(2, 12)
    actions = torch.randn(2, 6, 12)
    images = {cam: torch.randint(0, 255, (2, 64, 64, 3), dtype=torch.uint8) for cam in cfg.camera_names}

    losses = policy.compute_loss(state, images, actions)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    ckpt_path = tmp_path / "act.pt"
    save_act_checkpoint(ckpt_path, policy, step=10)
    loaded_policy, meta = load_act_checkpoint(ckpt_path, device="cpu")
    assert meta["step"] == 10

    runner = ActionChunkRunner(loaded_policy, query_interval=3, temporal_ensemble=True)
    one_state = state[:1]
    one_imgs = {k: v[:1] for k, v in images.items()}
    for _ in range(5):
        act = runner.select_action(one_state, one_imgs)
        assert act.shape == (1, 12)
        assert torch.isfinite(act).all()


@pytest.mark.unit
def test_resolve_warehouse_settings(monkeypatch, tmp_path):
    from isaaclab_tutorial.tasks.place_vial.config.so101.bimanual_env_cfg import (
        WAREHOUSE_FORKLIFTS_USD_URL,
        WAREHOUSE_USD_URL,
        resolve_warehouse_settings,
    )

    monkeypatch.delenv("BIMANUAL_WAREHOUSE_USD", raising=False)
    monkeypatch.delenv("BIMANUAL_WAREHOUSE_POS", raising=False)
    monkeypatch.delenv("BIMANUAL_WAREHOUSE_YAW_DEG", raising=False)
    usd, pos, rot = resolve_warehouse_settings()
    assert usd == WAREHOUSE_USD_URL
    assert pos == (0.0, 0.0, -0.78)
    assert rot == pytest.approx((0.0, 0.0, 0.0, 1.0))

    monkeypatch.setenv("BIMANUAL_WAREHOUSE_USD", "none")
    usd_none, _, _ = resolve_warehouse_settings()
    assert usd_none is None

    monkeypatch.setenv("BIMANUAL_WAREHOUSE_USD", "forklifts")
    monkeypatch.setenv("BIMANUAL_WAREHOUSE_POS", "1.0, -2.5, -0.8")
    monkeypatch.setenv("BIMANUAL_WAREHOUSE_YAW_DEG", "90")
    usd_fk, pos_fk, rot_fk = resolve_warehouse_settings()
    assert usd_fk == WAREHOUSE_FORKLIFTS_USD_URL
    assert pos_fk == pytest.approx((1.0, -2.5, -0.8))
    assert rot_fk == pytest.approx((0.0, 0.0, 0.70710678, 0.70710678), abs=1e-5)

    custom_usd = tmp_path / "company_warehouse.usd"
    custom_usd.write_text("#usda 1.0\n", encoding="utf-8")
    monkeypatch.setenv("BIMANUAL_WAREHOUSE_USD", str(custom_usd))
    usd_custom, _, _ = resolve_warehouse_settings()
    assert usd_custom == str(custom_usd.resolve())


@pytest.mark.unit
def test_recorder_append_after_deleting_earlier_demo(tmp_path):
    h5py = pytest.importorskip("h5py")
    out = tmp_path / "sparse.hdf5"
    rec = BimanualDemoRecorder(output_path=out, control_hz=60, record_cameras=False, min_steps=1)

    for _ in range(2):
        rec.record_step(
            left_joint_pos=np.zeros(6, dtype=np.float32),
            left_joint_vel=np.zeros(6, dtype=np.float32),
            right_joint_pos=np.zeros(6, dtype=np.float32),
            right_joint_vel=np.zeros(6, dtype=np.float32),
            left_ee_pos=np.zeros(3, dtype=np.float32),
            right_ee_pos=np.zeros(3, dtype=np.float32),
            box_pose=np.zeros(7, dtype=np.float32),
            balls_pose=np.zeros((4, 7), dtype=np.float32),
            action=np.zeros(12, dtype=np.float32),
        )
        rec.save_episode(success=True)

    # demo_0 を削除して demo_1 のみ残した状態から追記しても demo_2 が採番されて衝突しないこと
    with h5py.File(out, "a") as h5f:
        del h5f["data"]["demo_0"]

    rec2 = BimanualDemoRecorder(output_path=out, control_hz=60, record_cameras=False, min_steps=1)
    rec2.record_step(
        left_joint_pos=np.ones(6, dtype=np.float32),
        left_joint_vel=np.zeros(6, dtype=np.float32),
        right_joint_pos=np.ones(6, dtype=np.float32),
        right_joint_vel=np.zeros(6, dtype=np.float32),
        left_ee_pos=np.zeros(3, dtype=np.float32),
        right_ee_pos=np.zeros(3, dtype=np.float32),
        box_pose=np.zeros(7, dtype=np.float32),
        balls_pose=np.zeros((4, 7), dtype=np.float32),
        action=np.ones(12, dtype=np.float32),
    )
    assert rec2.save_episode(success=True) == "demo_2"
    with h5py.File(out, "r") as h5f:
        assert sorted(h5f["data"].keys()) == ["demo_1", "demo_2"]


@pytest.mark.unit
def test_ps5_mapping_override_and_warehouse_pos_yaw(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ps5_teleop_client.py"
    spec = importlib.util.spec_from_file_location("ps5_teleop_client_map_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # windows_dinput プリセットは mac と異なるボタン・軸配置を持つこと
    win_axes, win_btns = mod.load_controller_mapping("windows_dinput")
    mac_axes, mac_btns = mod.load_controller_mapping("mac")
    assert win_axes != mac_axes
    assert win_btns != mac_btns

    # JSON マッピングファイルで任意の軸・ボタン番号を上書きできること
    cfg_file = tmp_path / "custom_map.json"
    cfg_file.write_text(json.dumps({"axes": {"ry": 4}, "buttons": {"options": 7}}), encoding="utf-8")
    ov_axes, ov_btns = mod.load_controller_mapping("windows", cfg_file)
    assert ov_axes["ry"] == 4
    assert ov_btns["options"] == 7

    cmd = mod.build_remote_ssh_command(
        ssh_target="ec2-isaac",
        warehouse="local/wh/scene.usd",
        warehouse_pos="1.0,-2.0,-0.78",
        warehouse_yaw=90.0,
    )
    remote = cmd[-1]
    assert "[ -O \"$_s\" ]" in remote
    assert "BIMANUAL_WAREHOUSE_POS=1.0,-2.0,-0.78" in remote
    assert "BIMANUAL_WAREHOUSE_YAW_DEG=90.0" in remote


@pytest.mark.unit
def test_convert_force_task_and_mixed_camera_tolerance(tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("pyarrow")
    pytest.importorskip("imageio")
    import importlib.util
    import json
    from pathlib import Path

    h5_path = tmp_path / "mixed.hdf5"
    rec_cam = BimanualDemoRecorder(output_path=h5_path, control_hz=60, record_cameras=True, min_steps=1)
    for _ in range(3):
        rec_cam.record_step(
            left_joint_pos=np.zeros(6, dtype=np.float32),
            left_joint_vel=np.zeros(6, dtype=np.float32),
            right_joint_pos=np.zeros(6, dtype=np.float32),
            right_joint_vel=np.zeros(6, dtype=np.float32),
            left_ee_pos=np.zeros(3, dtype=np.float32),
            right_ee_pos=np.zeros(3, dtype=np.float32),
            box_pose=np.zeros(7, dtype=np.float32),
            balls_pose=np.zeros((4, 7), dtype=np.float32),
            action=np.zeros(12, dtype=np.float32),
            images={
                "overhead": np.zeros((32, 48, 3), dtype=np.uint8),
                "left_wrist": np.zeros((32, 48, 3), dtype=np.uint8),
                "right_wrist": np.zeros((32, 48, 3), dtype=np.uint8),
            },
        )
    rec_cam.save_episode(success=True, task="Old prompt")

    # 同じ HDF5 にカメラ無しエピソードが混在していてもクラッシュせずスキップされること
    rec_nocam = BimanualDemoRecorder(output_path=h5_path, control_hz=60, record_cameras=False, min_steps=1)
    for _ in range(3):
        rec_nocam.record_step(
            left_joint_pos=np.zeros(6, dtype=np.float32),
            left_joint_vel=np.zeros(6, dtype=np.float32),
            right_joint_pos=np.zeros(6, dtype=np.float32),
            right_joint_vel=np.zeros(6, dtype=np.float32),
            left_ee_pos=np.zeros(3, dtype=np.float32),
            right_ee_pos=np.zeros(3, dtype=np.float32),
            box_pose=np.zeros(7, dtype=np.float32),
            balls_pose=np.zeros((4, 7), dtype=np.float32),
            action=np.zeros(12, dtype=np.float32),
        )
    rec_nocam.save_episode(success=True, task="No cam ep")

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "convert_hdf5_to_lerobot.py"
    spec = importlib.util.spec_from_file_location("convert_force_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "lerobot_forced"
    info = mod.convert_hdf5_to_lerobot([h5_path], out_dir, force_task="Forced prompt", min_steps=2)
    assert info["total_episodes"] == 1
    assert info["total_videos"] == 3
    tasks_lines = (out_dir / "meta" / "tasks.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(tasks_lines[0])["task"] == "Forced prompt"


@pytest.mark.unit
def test_act_cvae_mask_and_image_auto_resize():
    import torch

    from isaaclab_tutorial.teleop.act_policy import BimanualACTConfig, BimanualACTPolicy

    cfg = BimanualACTConfig(
        chunk_size=6,
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        latent_dim=8,
        image_size=(64, 64),
        pretrained_backbone=False,
    )
    policy = BimanualACTPolicy(cfg)
    policy.eval()
    state = torch.randn(1, 12)
    actions = torch.randn(1, 6, 12)
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    # 学習時解像度 (64,64) と異なる入力解像度 (96,128) でも自動リサイズして推論できること
    images = {cam: torch.randint(0, 255, (1, 96, 128, 3), dtype=torch.uint8) for cam in cfg.camera_names}
    losses = policy.compute_loss(state, images, actions, action_mask=mask)
    assert torch.isfinite(losses["loss"])
    assert "mu_abs" in losses
    chunk = policy.predict_chunk(state, images)
    assert chunk.shape == (1, 6, 12)


@pytest.mark.unit
def test_keyboard_12axis_jis_and_us_bindings():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ps5_teleop_client.py"
    spec = importlib.util.spec_from_file_location("ps5_teleop_client_kbd_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    resolve = mod.resolve_keyboard_joint_binding

    # 左腕 6軸: QWERTY (-1) / ASDFGH (+1)
    for idx, ch in enumerate("qwerty"):
        assert resolve(ord(ch), unicode_char=ch, layout="jis") == ("left", idx, -1)
    for idx, ch in enumerate("asdfgh"):
        assert resolve(ord(ch), unicode_char=ch, layout="jis") == ("left", idx, +1)

    # 右腕 6軸 (JIS 通常印字 UIOP@[ / JKL;:] および Shift 印字 UIOP`{ / JKL+*})
    for idx, ch in enumerate(["u", "i", "o", "p", "@", "["]):
        assert resolve(ord(ch), unicode_char=ch, layout="jis") == ("right", idx, -1)
    for idx, ch in enumerate(["U", "I", "O", "P", "`", "{"]):
        assert resolve(ord(ch.lower()), unicode_char=ch, layout="jis") == ("right", idx, -1)

    for idx, ch in enumerate(["j", "k", "l", ";", ":", "]"]):
        assert resolve(ord(ch), unicode_char=ch, layout="jis") == ("right", idx, +1)
    for idx, ch in enumerate(["J", "K", "L", "+", "*", "}"]):
        assert resolve(ord(ch.lower()), unicode_char=ch, layout="jis") == ("right", idx, +1)

    # 右腕 6軸 (US 配列 UIOP[] / JKL;'\)
    for idx, ch in enumerate(["u", "i", "o", "p", "[", "]"]):
        assert resolve(ord(ch), unicode_char=ch, layout="us") == ("right", idx, -1)
    for idx, ch in enumerate(["j", "k", "l", ";", "'", "\\"]):
        assert resolve(ord(ch), unicode_char=ch, layout="us") == ("right", idx, +1)

    # トリガー未初期化時の 0.0 誤検出ガード
    cal = mod._TriggerCalibrator()
    assert cal.read("l2", 0.0) == 0.0
    assert cal.read("l2", -1.0) == 0.0
    assert cal.read("l2", 1.0) == pytest.approx(1.0)


@pytest.mark.unit
def test_ps5_plan_a_and_direct_keyboard_joint_updates():
    cfg = TeleopConfig(
        control_mode="joint",
        joint_speeds_radps=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        deadzone=0.0,
    )
    ctrl = BimanualTeleopController(cfg)
    l0 = list(ctrl.left_q)
    r0 = list(ctrl.right_q)

    # 1. PS5 案A: 左腕は通常スティック(pan/lift)+十字(wrist_flex/roll)+L2(閉)、右腕は R1 シフト(elbow/roll)+△/○
    st_ps5 = DualSenseState(
        lx=-1.0,
        ly=0.5,
        l1=False,
        dpad_y=1,
        dpad_x=-1,
        l2=1.0,
        rx=0.5,
        ry=1.0,
        r1=True,
        tri_cross=1,
        sq_cir=1,
        r2=0.0,
    )
    ctrl.update_from_dualsense(st_ps5, dt=0.2)
    assert ctrl.left_q[0] == pytest.approx(l0[0] - 0.2)  # 左倒し -> 左回転 (-)
    assert ctrl.left_q[1] == pytest.approx(l0[1] + 0.1)  # 奥倒し -> 前倒し (+)
    assert ctrl.left_q[3] == pytest.approx(l0[3] - 0.2)  # 十字上 -> 上向き (-)
    assert ctrl.left_q[4] == pytest.approx(l0[4] - 0.2)  # 十字左 -> (-)
    assert ctrl.left_q[5] == pytest.approx(cfg.gripper_closed_rad)

    assert ctrl.right_q[2] == pytest.approx(r0[2] - 0.2)  # R1 + 上倒し -> 肘持ち上げ (-)
    assert ctrl.right_q[3] == pytest.approx(r0[3] - 0.2)  # △ -> 手首上向き (-)
    assert ctrl.right_q[4] == pytest.approx(r0[4] + 0.1 + 0.2)  # R1+右スティック(0.1) + ○(0.2)
    assert ctrl.right_q[5] == pytest.approx(cfg.gripper_open_rad)

    # 2. キーボード 12軸ダイレクト指令: グリッパも速度積分で閉じ、キー解放後もラッチ保持されること
    ctrl.reset_targets_to_home()
    grip_before = ctrl.left_q[5]
    st_kbd_move = DualSenseState(
        left_joint_cmd=(0.0, 0.0, 0.0, 0.0, 0.0, -1.0),  # Y キーで左グリッパを閉じる
        right_joint_cmd=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),  # J キーで右 pan を右回転
    )
    ctrl.update_from_dualsense(st_kbd_move, dt=0.25)
    closed_grip = ctrl.left_q[5]
    assert closed_grip == pytest.approx(grip_before - 0.25)

    # キーを離したフレーム (全 0.0, l2=0.0) を送ってもグリッパが勝手に開かず保持されること
    st_kbd_idle = DualSenseState(
        left_joint_cmd=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        right_joint_cmd=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        l2=0.0,
        r2=0.0,
    )
    ctrl.update_from_dualsense(st_kbd_idle, dt=0.25)
    assert ctrl.left_q[5] == pytest.approx(closed_grip)


@pytest.mark.unit
def test_eval_diagnostics_and_verify_hdf5(tmp_path):
    pytest.importorskip("h5py")
    import importlib.util
    from pathlib import Path

    from isaaclab_tutorial.teleop.act_policy import BimanualACTConfig, BimanualACTPolicy, save_act_checkpoint

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_bimanual_policy.py"
    spec = importlib.util.spec_from_file_location("eval_bimanual_policy_diag_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. 自動診断ルールの切り分けチェック
    notes_static = mod.summarize_episode_diagnostics(
        max_cmd_delta=0.005,
        max_chunk_span=0.005,
        max_actual_move=0.003,
        min_img_std=25.0,
        max_ood_zscore=1.0,
        has_non_finite=False,
    )
    assert any("静止" in m for m in notes_static)

    notes_stuck = mod.summarize_episode_diagnostics(
        max_cmd_delta=0.40,
        max_chunk_span=0.35,
        max_actual_move=0.005,
        min_img_std=25.0,
        max_ood_zscore=1.0,
        has_non_finite=False,
    )
    assert any("追従" in m or "動いていません" in m for m in notes_stuck)

    # 2. --verify-dataset オフライン診断の実行テスト
    h5_path = tmp_path / "diag.hdf5"
    rec = BimanualDemoRecorder(output_path=h5_path, control_hz=60, record_cameras=True, min_steps=1)
    for step in range(10):
        rec.record_step(
            left_joint_pos=np.full(6, 0.05 * step, dtype=np.float32),
            left_joint_vel=np.zeros(6, dtype=np.float32),
            right_joint_pos=np.full(6, -0.05 * step, dtype=np.float32),
            right_joint_vel=np.zeros(6, dtype=np.float32),
            left_ee_pos=np.zeros(3, dtype=np.float32),
            right_ee_pos=np.zeros(3, dtype=np.float32),
            box_pose=np.zeros(7, dtype=np.float32),
            balls_pose=np.zeros((4, 7), dtype=np.float32),
            action=np.full(12, 0.06 * step, dtype=np.float32),
            images={
                "overhead": np.random.randint(0, 255, (32, 48, 3), dtype=np.uint8),
                "left_wrist": np.random.randint(0, 255, (32, 48, 3), dtype=np.uint8),
                "right_wrist": np.random.randint(0, 255, (32, 48, 3), dtype=np.uint8),
            },
        )
    rec.save_episode(success=True)

    cfg = BimanualACTConfig(
        chunk_size=4,
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        latent_dim=8,
        image_size=(32, 48),
        pretrained_backbone=False,
    )
    policy = BimanualACTPolicy(cfg)
    ckpt = save_act_checkpoint(tmp_path / "ckpt.pt", policy, step=5)
    out_json = tmp_path / "diag.json"
    report = mod.verify_act_on_hdf5(ckpt, h5_path, device="cpu", num_samples=4, debug_json=out_json)
    assert report["pred_finite"] is True
    assert out_json.exists()
    assert len(report["findings"]) >= 1


def test_single_arm_leader_protocol_and_lerobot_conversion(tmp_path):
    """実機 SO-ARM101 リーダー連動の abs_joint_pos 往復と LeRobot->Sim ラジアン変換を検証。"""
    import importlib.util
    import json
    import math
    from pathlib import Path

    from isaaclab_tutorial.teleop.protocol import DualSenseState

    q = (0.1, -0.5, 0.4, 1.1, -0.8, 0.35)
    raw = DualSenseState(abs_joint_pos=q, save_btn=True).to_json_line()
    restored = DualSenseState.from_json_line(raw)
    assert restored.abs_joint_pos == q
    assert restored.save_btn is True

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "so101_leader_client.py"
    spec = importlib.util.spec_from_file_location("so101_leader_client", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    calib = tmp_path / "my_so101.json"
    calib.write_text(json.dumps({"gripper": {"range_min": 1000, "range_max": 2442}}), encoding="utf-8")
    g_scale = mod.compute_gripper_scale_from_calibration(calib)
    assert abs(g_scale - 0.0221254) < 1e-4

    obs = {
        "shoulder_pan.pos": 90.0,
        "shoulder_lift.pos": -45.0,
        "elbow_flex.pos": 30.0,
        "wrist_flex.pos": 60.0,
        "wrist_roll.pos": -30.0,
        "gripper.pos": 50.0,
    }
    rad = mod.lerobot_obs_to_sim_radians(obs, gripper_scale=g_scale, invert_joints={"wrist_roll"})
    assert abs(rad[0] - math.pi / 2) < 1e-6
    assert abs(rad[1] - (-math.pi / 4)) < 1e-6
    assert abs(rad[4] - (math.pi / 6)) < 1e-6  # inverted
    assert abs(rad[5] - (g_scale * 50.0 + mod.DEFAULT_GRIPPER_OFFSET_RAD)) < 1e-6
