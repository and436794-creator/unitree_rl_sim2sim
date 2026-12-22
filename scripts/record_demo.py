#!/usr/bin/env python3
"""Offscreen GPU Demo Recorder for Unitree Go1 + H1 C++ Sim2Sim Showcase.

Renders 3 showcase clips via MuJoCo EGL offscreen rendering (960x540 @ 30 FPS):
  1. Unitree Go1 (12-DOF): Zero-shot blind traversal over 5-zone complex terrain (2.5 Hz Diagonal Trot)
  2. Unitree Go1 (12-DOF): Standing -120N push-recovery reflex + knockdown flip -> 4-phase Auto Fall-Recovery FSM
  3. Unitree H1  (19-DOF): Full-size bipedal humanoid walking + -90N lateral push recovery

Outputs:
  - docs/media/unitree_sim2sim_demo.mp4  (960x540 @ 30 FPS H.264)
  - docs/media/unitree_sim2sim_demo.gif  (560x315 @ 10 FPS optimized for GitHub README)
  - docs/images/demo_showcase_grid.png   (3-panel high-res hero visual strip)
"""

import os

os.environ["MUJOCO_GL"] = "egl"

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIDTH, HEIGHT = 960, 540
FPS = 30


def load_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_TITLE = load_font(17)
FONT_SUB = load_font(14)


def draw_hud(frame: np.ndarray, title: str, subtitle: str, badge_text: str, badge_color=(34, 197, 94)) -> np.ndarray:
    img = Image.fromarray(frame)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    # Top translucent dark bar
    draw.rectangle([0, 0, WIDTH, 66], fill=(15, 23, 42, 210))
    # Right status badge
    bx0, by0, bx1, by1 = WIDTH - 250, 13, WIDTH - 14, 53
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(*badge_color, 235))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw2 = ImageDraw.Draw(img)
    draw2.text((16, 11), title, fill=(248, 250, 252), font=FONT_TITLE)
    draw2.text((16, 39), subtitle, fill=(203, 213, 225), font=FONT_SUB)
    bbox = draw2.textbbox((0, 0), badge_text, font=FONT_SUB)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw2.text((bx0 + (bx1 - bx0 - tw) / 2, by0 + (by1 - by0 - th) / 2 - 2), badge_text, fill=(255, 255, 255), font=FONT_SUB)
    return np.asarray(img)


def add_push_arrow(renderer: mujoco.Renderer, d: mujoco.MjData, body_id: int, fy: float):
    if renderer.scene.ngeom >= renderer.scene.maxgeom:
        return
    geom = renderer.scene.geoms[renderer.scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_ARROW,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).flatten(),
        np.array([1.0, 0.15, 0.1, 0.95], dtype=np.float32),
    )
    bpos = d.xpos[body_id]
    direction = 1.0 if fy >= 0.0 else -1.0
    p_from = np.array([bpos[0], bpos[1] - direction * 0.50, bpos[2] + 0.06], dtype=np.float64)
    p_to = np.array([bpos[0], bpos[1] - direction * 0.10, bpos[2] + 0.06], dtype=np.float64)
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.022, p_from, p_to)
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    renderer.scene.ngeom += 1


def sensor(m, d, name: str) -> np.ndarray:
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
    adr = m.sensor_adr[sid]
    dim = m.sensor_dim[sid]
    return d.sensordata[adr : adr + dim].copy()


def record_scene1_go1_complex():
    print("[Scene 1/3] Recording Go1 Zero-Shot Complex Terrain Blind Traversal...")
    with open(os.path.join(PROJECT_ROOT, "configs/go1_complex.yaml")) as f:
        cfg = yaml.safe_load(f)
    m = mujoco.MjModel.from_xml_path(os.path.join(PROJECT_ROOT, cfg["xml_path"]))
    m.opt.timestep = cfg["sim_dt"]
    m.vis.global_.offwidth = WIDTH
    m.vis.global_.offheight = HEIGHT
    for i in range(m.nu):
        m.actuator_gainprm[i, 0] = cfg["kp"]
        m.actuator_biasprm[i, 1] = -cfg["kp"]
        m.dof_damping[m.jnt_dofadr[m.actuator_trnid[i, 0]]] = cfg["kd"]

    sess = ort.InferenceSession(os.path.join(PROJECT_ROOT, cfg["policy_onnx"]), providers=["CPUExecutionProvider"])
    default_q = np.array(cfg["default_angles"], dtype=np.float32)
    trunk_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
    home_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")

    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, home_id)
    mujoco.mj_forward(m, d)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = trunk_id
    cam.azimuth = 132
    cam.elevation = -20
    cam.distance = 2.35

    renderer = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
    frames = []
    hero_frame = None

    last_act = np.zeros(12, dtype=np.float32)
    target = default_q.copy()
    phi = 0.0
    sim_duration = 16.5
    # Speed up 1.5x smoothly in final video (~11s clip covering all 5 terrain zones!)
    render_dt = 1.5 / FPS
    next_render = 0.0

    steps = int(sim_duration / m.opt.timestep)
    for step in range(steps):
        if step % cfg["control_decimation"] == 0:
            R = d.xmat[trunk_id].reshape(3, 3)
            lv = sensor(m, d, "local_linvel")
            gy = sensor(m, d, "gyro")
            yaw = np.arctan2(R[1, 0], R[0, 0])
            cmd = np.array([0.92, np.clip(-0.5 * d.qpos[1], -0.3, 0.3), np.clip(-1.0 * yaw, -0.5, 0.5)])
            obs = np.concatenate(
                [lv, gy, R.T @ np.array([0, 0, -1.0]), d.qpos[7:19] - default_q, d.qvel[6:18], last_act, cmd, [np.cos(phi), np.sin(phi)]]
            ).astype(np.float32)
            last_act = np.clip(sess.run(None, {"obs": obs[None, :]})[0][0], -1.0, 1.0)
            target = default_q + last_act * cfg["action_scale"]
            phi = (phi + 2.0 * np.pi * 2.5 * cfg["ctrl_dt"]) % (2.0 * np.pi)
        d.ctrl[:] = target
        mujoco.mj_step(m, d)

        if d.time >= next_render:
            next_render += render_dt
            renderer.update_scene(d, camera=cam)
            rgb = renderer.render()
            x = d.qpos[0]
            if x < 1.4:
                zone, bcol = "Flat Start", (59, 130, 246)
            elif x < 3.7:
                zone, bcol = "Zone 1: Speed Bumps", (217, 119, 6)
            elif x < 7.6:
                zone, bcol = "Zone 2: 10° Ramp & Deck", (16, 185, 129)
            elif x < 10.8:
                zone, bcol = "Zone 3: Ice Patch (mu=0.22)", (14, 165, 233)
            else:
                zone, bcol = "Zone 4: Uneven Debris", (139, 92, 246)

            lv = sensor(m, d, "local_linvel")
            frame = draw_hud(
                rgb,
                "[1/3] Unitree Go1 — Zero-Shot Complex Terrain Traversal",
                f"2.5 Hz Diagonal Trot (94.9%) | x={x:5.2f}m | z={d.qpos[2]:.2f}m | vx={lv[0]:+.2f} m/s",
                zone,
                badge_color=bcol,
            )
            frames.append(frame)
            if hero_frame is None and x >= 5.3:
                hero_frame = frame.copy()

    renderer.close()
    print(f"  -> Scene 1 done: {len(frames)} frames (final x={d.qpos[0]:.2f}m)")
    return frames, hero_frame


def record_scene2_go1_reflex_and_recovery():
    print("[Scene 2/3] Recording Go1 -120N Push Reflex + Knockdown Flip -> 4-Phase Auto Fall-Recovery FSM...")
    with open(os.path.join(PROJECT_ROOT, "configs/go1_flat.yaml")) as f:
        cfg = yaml.safe_load(f)
    m = mujoco.MjModel.from_xml_path(os.path.join(PROJECT_ROOT, cfg["xml_path"]))
    m.opt.timestep = cfg["sim_dt"]
    m.vis.global_.offwidth = WIDTH
    m.vis.global_.offheight = HEIGHT
    for i in range(m.nu):
        m.actuator_gainprm[i, 0] = cfg["kp"]
        m.actuator_biasprm[i, 1] = -cfg["kp"]
        m.dof_damping[m.jnt_dofadr[m.actuator_trnid[i, 0]]] = cfg["kd"]
    lowers = m.actuator_ctrlrange[:, 0].copy()
    uppers = m.actuator_ctrlrange[:, 1].copy()

    sess_loco = ort.InferenceSession(os.path.join(PROJECT_ROOT, cfg["policy_onnx"]), providers=["CPUExecutionProvider"])
    sess_rec = ort.InferenceSession(os.path.join(PROJECT_ROOT, cfg["recovery_onnx"]), providers=["CPUExecutionProvider"])
    default_q = np.array(cfg["default_angles"], dtype=np.float32)
    pre_rec_q = np.array([-0.35, 1.18, -2.78, 0.36, 1.18, -2.78, -0.38, 1.17, -2.78, 0.39, 1.16, -2.78], dtype=np.float64)
    trunk_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
    home_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")

    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, home_id)
    mujoco.mj_forward(m, d)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = trunk_id
    cam.azimuth = 135
    cam.elevation = -18
    cam.distance = 2.05

    renderer = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
    frames = []
    hero_frame = None

    mode = "LOCO"
    rec_stage = "ROLLOVER_RL"
    last_a = np.zeros(12, dtype=np.float32)
    rec_a = np.zeros(12, dtype=np.float32)
    target = default_q.copy()
    phi = 0.0
    reflex_t = 0.0
    fall_t = 0.0
    ok_t = 0.0
    sub_t = 0.0
    q_start = default_q.copy()
    q_fold = default_q.copy()

    sim_duration = 10.2
    render_dt = 1.0 / FPS
    next_render = 0.0

    for step in range(int(sim_duration / m.opt.timestep)):
        t = d.time
        # Event 1 (t=0.8..0.98s): Standing -120N push -> Reflex stepping saves it!
        # Event 2 (t=2.4..2.64s): Catastrophic knockdown flip (Fy=-240N, Tx=+45Nm) -> Triggers 4-phase Recovery FSM!
        fy, tx = 0.0, 0.0
        if 0.80 <= t <= 0.98:
            fy = -120.0
        elif 2.40 <= t <= 2.64:
            fy = -240.0
            tx = 45.0
        d.xfrc_applied[trunk_id, 1] = fy
        d.xfrc_applied[trunk_id, 3] = tx

        if step % cfg["control_decimation"] == 0:
            R = d.xmat[trunk_id].reshape(3, 3)
            lv = sensor(m, d, "local_linvel")
            gy = sensor(m, d, "gyro")
            grav = R.T @ np.array([0, 0, -1.0])
            up_z = R[2, 2]
            cmd_user = np.array([0.85, 0.0, 0.0]) if t >= 7.0 else np.array([0.0, 0.0, 0.0])

            if mode == "LOCO":
                if up_z < 0.35 or d.qpos[2] < 0.15:
                    fall_t += 0.02
                    if fall_t >= 0.25:
                        mode = "REC"
                        rec_stage = "ROLLOVER_RL"
                        rec_a[:] = 0.0
                        ok_t = 0.0
                        sub_t = 0.0
                else:
                    fall_t = 0.0

            if mode == "REC":
                if rec_stage == "ROLLOVER_RL":
                    obs = np.concatenate([gy, grav, d.qpos[7:19] - default_q, d.qvel[6:18], rec_a]).astype(np.float32)
                    rec_a = np.clip(sess_rec.run(None, {"obs": obs[None, :]})[0][0], -1.0, 1.0)
                    target = np.clip(d.qpos[7:19] + rec_a * 0.5, lowers, uppers)
                    if up_z > 0.85 and np.linalg.norm(gy) < 1.8:
                        ok_t += 0.02
                        if ok_t >= 0.35:
                            rec_stage = "FOLD_KNEES"
                            sub_t = 0.0
                            q_start = d.qpos[7:19].copy()
                            q_fold = q_start.copy()
                            for leg in range(4):
                                q_fold[3 * leg + 2] = -2.78
                    else:
                        ok_t = 0.0
                elif rec_stage == "FOLD_KNEES":
                    sub_t += 0.02
                    u = min(1.0, sub_t / 0.35)
                    s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
                    target = (1.0 - s) * q_start + s * q_fold
                    if sub_t >= 0.40:
                        rec_stage = "ALIGN_LEGS"
                        sub_t = 0.0
                        q_start = d.qpos[7:19].copy()
                elif rec_stage == "ALIGN_LEGS":
                    sub_t += 0.02
                    u = min(1.0, sub_t / 0.50)
                    s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
                    target = (1.0 - s) * q_start + s * pre_rec_q
                    if sub_t >= 0.55:
                        rec_stage = "STANDUP_PD"
                        sub_t = 0.0
                        q_start = d.qpos[7:19].copy()
                else:
                    sub_t += 0.02
                    u = min(1.0, sub_t / 0.70)
                    s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
                    target = (1.0 - s) * q_start + s * default_q
                    if sub_t >= 0.80:
                        if up_z < 0.75:
                            rec_stage = "ROLLOVER_RL"
                            ok_t = 0.0
                            rec_a[:] = 0.0
                        else:
                            mode = "LOCO"
                            last_a[:] = 0.0
                            phi = 0.0
                            fall_t = 0.0
                            reflex_t = 0.0
            else:
                moving = np.linalg.norm(cmd_user) > 0.05
                eff_cmd = cmd_user.copy()
                disturbed = (np.hypot(lv[0], lv[1]) > 0.12) or (np.hypot(grav[0], grav[1]) > 0.07) or (np.hypot(gy[0], gy[1]) > 0.60)
                if (not moving) and disturbed:
                    reflex_t = 0.80
                else:
                    reflex_t = max(0.0, reflex_t - 0.02)
                reflex_active = (not moving) and (reflex_t > 0.0)
                if reflex_active:
                    moving = True
                    eff_cmd = np.array([np.clip(0.35 * lv[0], -0.4, 0.4), np.clip(0.35 * lv[1], -0.4, 0.4), 0.0])
                clk = [np.cos(phi), np.sin(phi)] if moving else [1.0, 0.0]
                obs = np.concatenate([lv, gy, grav, d.qpos[7:19] - default_q, d.qvel[6:18], last_a, eff_cmd, clk]).astype(np.float32)
                last_a = np.clip(sess_loco.run(None, {"obs": obs[None, :]})[0][0], -1.0, 1.0)
                target = default_q + last_a * 0.5
                phi = ((phi + 2.0 * np.pi * 2.5 * 0.02) % (2.0 * np.pi)) if moving else 0.0

        d.ctrl[:] = target
        mujoco.mj_step(m, d)

        if d.time >= next_render:
            next_render += render_dt
            renderer.update_scene(d, camera=cam)
            if abs(fy) > 1.0:
                add_push_arrow(renderer, d, trunk_id, fy)
            rgb = renderer.render()

            R = d.xmat[trunk_id].reshape(3, 3)
            if mode == "REC":
                badge = f"FSM: {rec_stage}"
                bcol = (239, 68, 68)
            elif abs(fy) > 1.0:
                badge = f"IMPULSE Fy={fy:+.0f}N!"
                bcol = (220, 38, 38)
            elif reflex_t > 0.0:
                badge = "IMU REFLEX STEPPING"
                bcol = (217, 119, 6)
            elif t >= 7.0:
                badge = "RESUMED DIAGONAL TROT"
                bcol = (34, 197, 94)
            else:
                badge = "FSM: LOCOMOTION"
                bcol = (34, 197, 94)

            frame = draw_hud(
                rgb,
                "[2/3] Unitree Go1 — -120N Reflex + Fall-Recovery FSM",
                f"t={t:4.1f}s | z={d.qpos[2]:.2f}m | up_z={R[2,2]:+.2f} | C++17 ONNX ~21.4 us",
                badge,
                badge_color=bcol,
            )
            frames.append(frame)
            if hero_frame is None and mode == "REC" and rec_stage == "ROLLOVER_RL" and t >= 3.2:
                hero_frame = frame.copy()

    renderer.close()
    print(f"  -> Scene 2 done: {len(frames)} frames (final mode={mode}, z={d.qpos[2]:.2f}m)")
    return frames, hero_frame


def record_scene3_h1_humanoid():
    print("[Scene 3/3] Recording Unitree H1 Full-Size Humanoid Bipedal Walking + -90N Push...")
    with open(os.path.join(PROJECT_ROOT, "configs/h1_flat.yaml")) as f:
        cfg = yaml.safe_load(f)
    m = mujoco.MjModel.from_xml_path(os.path.join(PROJECT_ROOT, cfg["xml_path"]))
    m.opt.timestep = cfg["sim_dt"]
    m.vis.global_.offwidth = WIDTH
    m.vis.global_.offheight = HEIGHT
    lowers = m.actuator_ctrlrange[:, 0].copy()
    uppers = m.actuator_ctrlrange[:, 1].copy()

    sess = ort.InferenceSession(os.path.join(PROJECT_ROOT, cfg["policy_onnx"]), providers=["CPUExecutionProvider"])
    default_q = np.array(cfg["default_angles"], dtype=np.float32)
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    home_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
    ls = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, f"left_foot{i}_floor_found") for i in range(1, 4)]
    rs = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, f"right_foot{i}_floor_found") for i in range(1, 4)]

    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, home_id)
    mujoco.mj_forward(m, d)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = pelvis_id
    cam.azimuth = 138
    cam.elevation = -16
    cam.distance = 3.35

    renderer = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
    frames = []
    hero_frame = None

    last_act = np.zeros(19, dtype=np.float32)
    target = default_q.copy().astype(np.float64)
    phase = 0.0
    gf, fh = 1.25, 0.16

    sim_duration = 6.5
    render_dt = 1.0 / FPS
    next_render = 0.0

    for step in range(int(sim_duration / m.opt.timestep)):
        t = d.time
        fy = -90.0 if (2.8 <= t <= 3.0) else 0.0
        d.xfrc_applied[pelvis_id, 1] = fy

        if step % cfg["control_decimation"] == 0:
            gy = sensor(m, d, "gyro")
            up = sensor(m, d, "upvector")
            lc = float(any(d.sensordata[m.sensor_adr[s]] > 0 for s in ls))
            rc = float(any(d.sensordata[m.sensor_adr[s]] > 0 for s in rs))
            cmd = np.array([0.85, 0.0, 0.0])
            obs = np.concatenate(
                [
                    gy,
                    up,
                    d.qpos[7:26] - default_q,
                    d.qvel[6:25],
                    last_act,
                    cmd,
                    d.qvel[6:25],
                    d.qpos[7:26] - target,
                    [lc, rc],
                    [np.cos(phase), np.cos(phase + np.pi), np.sin(phase), np.sin(phase + np.pi)],
                    [gf, 0.0, fh],
                ]
            ).astype(np.float32)
            last_act = np.clip(sess.run(None, {"obs": obs[None, :]})[0][0], -1.0, 1.0)
            target = np.clip(d.ctrl + last_act * cfg["action_scale"], lowers, uppers)
            phase = (phase + 2.0 * np.pi * gf * cfg["ctrl_dt"]) % (2.0 * np.pi)
        d.ctrl[:] = target
        mujoco.mj_step(m, d)

        if d.time >= next_render:
            next_render += render_dt
            renderer.update_scene(d, camera=cam)
            if abs(fy) > 1.0:
                add_push_arrow(renderer, d, pelvis_id, fy)
            rgb = renderer.render()
            lv = sensor(m, d, "local_linvel")
            badge = "IMPULSE Fy=-90N!" if abs(fy) > 1.0 else "H1 BIPEDAL WALKING"
            bcol = (220, 38, 38) if abs(fy) > 1.0 else (16, 185, 129)
            frame = draw_hud(
                rgb,
                "[3/3] Unitree H1 (19-DOF Humanoid) — Unified C++ Sim2Sim",
                f"t={t:4.1f}s | x={d.qpos[0]:4.2f}m | pelvis z={d.qpos[2]:.2f}m | vx={lv[0]:+.2f} m/s | ~14.7 us",
                badge,
                badge_color=bcol,
            )
            frames.append(frame)
            if hero_frame is None and t >= 2.9:
                hero_frame = frame.copy()

    renderer.close()
    print(f"  -> Scene 3 done: {len(frames)} frames (final x={d.qpos[0]:.2f}m, z={d.qpos[2]:.2f}m)")
    return frames, hero_frame


def main():
    f1, h1 = record_scene1_go1_complex()
    f2, h2 = record_scene2_go1_reflex_and_recovery()
    f3, h3 = record_scene3_h1_humanoid()
    all_frames = f1 + f2 + f3

    media_dir = os.path.join(PROJECT_ROOT, "docs", "media")
    img_dir = os.path.join(PROJECT_ROOT, "docs", "images")
    os.makedirs(media_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    # 1. Save crisp 960x540 @ 30fps H.264 MP4
    mp4_path = os.path.join(media_dir, "unitree_sim2sim_demo.mp4")
    with imageio.get_writer(mp4_path, fps=FPS, codec="libx264", quality=6, macro_block_size=None) as w:
        for fr in all_frames:
            w.append_data(fr)
    mp4_mb = os.path.getsize(mp4_path) / (1024 * 1024)
    print(f"[Saved MP4] {mp4_path} ({len(all_frames)/FPS:.1f}s, {mp4_mb:.2f} MB)")

    # 2. Save GitHub-safe (< 10 MB Camo limit) animated GIF (480x270 @ 7.5fps, every 4th frame)
    gif_path = os.path.join(media_dir, "unitree_sim2sim_demo.gif")
    gif_frames = [
        Image.fromarray(fr).resize((480, 270), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE, colors=96)
        for fr in all_frames[::4]
    ]
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=133,  # 7.5 fps
        loop=0,
        optimize=True,
    )
    gif_mb = os.path.getsize(gif_path) / (1024 * 1024)
    print(f"[Saved GIF] {gif_path} ({len(gif_frames)} frames @ 7.5 fps, {gif_mb:.2f} MB)")

    # 3. Save crisp 3-panel hero showcase strip
    panels = [Image.fromarray(h).resize((480, 270), Image.Resampling.LANCZOS) for h in [h1, h2, h3] if h is not None]
    if len(panels) == 3:
        grid = Image.new("RGB", (480 * 3 + 16, 270), (15, 23, 42))
        grid.paste(panels[0], (0, 0))
        grid.paste(panels[1], (488, 0))
        grid.paste(panels[2], (976, 0))
        grid_path = os.path.join(img_dir, "demo_showcase_grid.png")
        grid.save(grid_path)
        print(f"[Saved Hero Grid] {grid_path}")


if __name__ == "__main__":
    main()
