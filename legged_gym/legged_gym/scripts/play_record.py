"""
Play a trained policy and record video using Isaac Gym camera sensor.
Output: H.264 MP4 via ffmpeg (matching existing video format).

Usage:
    python legged_gym/scripts/play_record.py \
        --task=grh1_puls_ground \
        --checkpoint_path=logs/grh1_puls_ground/.../model_11500.pt \
        --video_dir=logs/grh1_puls_ground/.../vidio \
        --video_name=model_11500_standup \
        --record_time=10
"""

import sys
import os
import subprocess
import shutil
import tempfile

import isaacgym
from isaacgym import gymapi, gymutil
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *
from legged_gym.utils import task_registry

import torch
import numpy as np
import cv2
import time


def play_and_record(args):
    """Play policy and record video via ffmpeg H.264 encoding."""

    # --- override env_cfg for play mode ---
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 100)
    env_cfg.terrain.num_rows = 4
    env_cfg.terrain.num_cols = 4
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.control.action_scale = 0.3
    env_cfg.curriculum.pull_force = False
    env_cfg.env.test = True
    env_cfg.domain_rand.use_random = False
    env_cfg.domain_rand.push_robots = False

    # --- create env ---
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    print(f"[INFO] Environment created. num_envs={env.num_envs}, device={env.device}")

    # --- load policy ---
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env, env_cfg=env_cfg, name=args.task, args=args, train_cfg=train_cfg
    )
    policy = ppo_runner.get_inference_policy(device=env.device)
    print(f"[INFO] Policy loaded and ready for inference.")

    # --- create camera sensor ---
    camera_props = gymapi.CameraProperties()
    camera_props.width = args.camera_width
    camera_props.height = args.camera_height
    camera_props.enable_tensors = True
    camera_props.horizontal_fov = 60.0
    camera_props.near_plane = 0.1
    camera_props.far_plane = 100.0

    env_handle = env.envs[0]
    cam_handle = env.gym.create_camera_sensor(env_handle, camera_props)
    if cam_handle == -1:
        print("[ERROR] Failed to create camera sensor! Is graphics device available?")
        return
    print(f"[INFO] Camera created: {args.camera_width}x{args.camera_height} @ FOV=60")

    # Position camera behind and above the robot
    cam_pos = gymapi.Vec3(2.0, -2.0, 1.5)
    cam_target = gymapi.Vec3(0.0, 0.0, 0.8)
    env.gym.set_camera_location(cam_handle, env_handle, cam_pos, cam_target)

    # --- init ---
    obs = env.get_observations()
    env.gym.render_all_camera_sensors(env.sim)
    env.gym.start_access_image_tensors(env.sim)

    # --- setup output ---
    os.makedirs(args.video_dir, exist_ok=True)
    video_path = os.path.join(args.video_dir, f"{args.video_name}.mp4")
    sim_dt = env_cfg.sim.dt * env_cfg.control.decimation
    fps = args.output_fps
    total_steps = int(args.record_time / sim_dt)
    if total_steps <= 0:
        total_steps = int(env.max_episode_length)
    print(f"[INFO] Recording: {total_steps} frames @ sim_dt={sim_dt:.4f}s → {args.record_time}s, output fps={fps}")

    # --- temp directory for frames ---
    tmpdir = tempfile.mkdtemp(prefix="play_record_")
    print(f"[INFO] Temp frame dir: {tmpdir}")

    sim_start = time.time()
    frame_idx = 0

    for step in range(total_steps):
        # policy inference
        with torch.inference_mode():
            actions = policy(obs.detach())

        # step environment
        env.gym.fetch_results(env.sim, True)
        obs, _, rews, dones, infos = env.step(actions.detach())

        # render camera sensor
        env.gym.render_all_camera_sensors(env.sim)
        env.gym.fetch_results(env.sim, True)

        # update camera to follow robot
        robot_pos = env.root_states[0, :3].cpu().numpy()
        cam_pos = gymapi.Vec3(
            robot_pos[0] + 2.0, robot_pos[1] - 2.0, robot_pos[2] + 1.5
        )
        cam_target = gymapi.Vec3(robot_pos[0], robot_pos[1], robot_pos[2] + 0.8)
        env.gym.set_camera_location(cam_handle, env_handle, cam_pos, cam_target)

        # get camera image and save as PNG
        rgb_image = env.gym.get_camera_image(
            env.sim, env_handle, cam_handle, gymapi.IMAGE_COLOR
        )
        if rgb_image.size == 0:
            print(f"[ERROR] Empty camera image at step {step}")
            continue

        frame = rgb_image.reshape(args.camera_height, args.camera_width, 4)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        frame_path = os.path.join(tmpdir, f"frame_{frame_idx:06d}.png")
        cv2.imwrite(frame_path, frame_bgr)
        frame_idx += 1

        if step % 100 == 0:
            elapsed = time.time() - sim_start
            print(f"[PROGRESS] step={step}/{total_steps} | {step/max(1,total_steps)*100:.0f}% | elapsed={elapsed:.1f}s")

    # --- cleanup gym ---
    env.gym.end_access_image_tensors(env.sim)
    env.gym.destroy_camera_sensor(env.sim, env_handle, cam_handle)
    sim_elapsed = time.time() - sim_start
    print(f"[INFO] Simulation done: {frame_idx} frames in {sim_elapsed:.1f}s")

    # --- encode video with ffmpeg (H.264, matching existing format) ---
    print(f"[INFO] Encoding {frame_idx} frames to H.264 MP4 via ffmpeg...")
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", os.path.join(tmpdir, "frame_%06d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv444p",
        "-preset", "medium",
        "-crf", "18",
        "-r", str(fps),
        video_path,
    ]
    print(f"[INFO] ffmpeg: {' '.join(ffmpeg_cmd)}")
    result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] ffmpeg failed:\n{result.stderr}")
    else:
        print(f"[INFO] ffmpeg stderr:\n{result.stderr[-500:]}")

    # --- cleanup temp frames ---
    shutil.rmtree(tmpdir, ignore_errors=True)

    if os.path.exists(video_path):
        file_size_mb = os.path.getsize(video_path) / (1024 * 1024)
        total_elapsed = time.time() - sim_start
        print(f"[DONE] Video saved to: {video_path}")
        print(f"[DONE] Size: {file_size_mb:.1f} MB, Frames: {frame_idx}, Total time: {total_elapsed:.1f}s")
    else:
        print(f"[ERROR] Video was not created!")


if __name__ == '__main__':
    custom_parameters = [
        {"name": "--task", "type": str, "default": "grh1_puls_ground", "help": "Task name."},
        {"name": "--checkpoint_path", "type": str, "help": "Path to checkpoint .pt file."},
        {"name": "--video_dir", "type": str, "default": "./videos", "help": "Output video directory."},
        {"name": "--video_name", "type": str, "default": "play", "help": "Output video filename (without .mp4)."},
        {"name": "--camera_width", "type": int, "default": 1920, "help": "Camera image width."},
        {"name": "--camera_height", "type": int, "default": 1080, "help": "Camera image height."},
        {"name": "--record_time", "type": int, "default": 10, "help": "Recording duration in seconds."},
        {"name": "--output_fps", "type": int, "default": 30, "help": "Output video FPS."},
        {"name": "--resume", "action": "store_true", "default": False, "help": "Resume training from a checkpoint."},
        {"name": "--experiment_name", "type": str, "help": "Name of the experiment."},
        {"name": "--run_name", "type": str, "help": "Name of the run."},
        {"name": "--load_run", "type": str, "help": "Name of the run to load."},
        {"name": "--checkpoint", "type": int, "help": "Saved model checkpoint number."},
        {"name": "--headless", "action": "store_true", "default": False, "help": "Force display off."},
        {"name": "--horovod", "action": "store_true", "default": False, "help": "Use horovod."},
        {"name": "--rl_device", "type": str, "default": "cuda:0", "help": "Device for RL algorithm."},
        {"name": "--num_envs", "type": int, "help": "Number of environments."},
        {"name": "--seed", "type": int, "help": "Random seed."},
        {"name": "--max_iterations", "type": int, "help": "Maximum number of training iterations."},
    ]

    args = gymutil.parse_arguments(
        description="RL Policy Play + Record",
        custom_parameters=custom_parameters,
    )

    # name alignment (same as helpers.py)
    args.sim_device_id = args.compute_device_id
    args.sim_device = args.sim_device_type
    if args.sim_device == 'cuda':
        args.sim_device += f":{args.sim_device_id}"

    play_and_record(args)
