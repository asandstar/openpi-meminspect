import collections
import csv
import dataclasses
import datetime
import json
import logging
import math
import os
import pathlib
from typing import Optional

import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_spatial"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )

    # Optional MemInspect / custom-BDDL mode.
    # If single_bddl_file is provided, the runner skips built-in LIBERO benchmark suites
    # and evaluates exactly one custom BDDL task.
    single_bddl_file: Optional[str] = os.environ.get("SINGLE_BDDL_FILE")
    single_task_description: Optional[str] = os.environ.get("SINGLE_TASK_DESCRIPTION")
    policy_prompt: Optional[str] = os.environ.get("POLICY_PROMPT")
    single_task_name: str = "meminspect_task9"
    custom_max_steps: int = 520
    disable_env_success_check: bool = False

    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "data/libero/videos"  # Path to save videos
    output_dir: Optional[str] = None
    save_artifacts: bool = False
    save_observation_schema: bool = True
    save_actions: bool = True
    save_object_poses: bool = True

    seed: int = 7  # Random Seed (for reproducibility)


def eval_libero(args: Args) -> None:
    # Set random seed
    np.random.seed(args.seed)

    custom_task_mode = args.single_bddl_file is not None

    # Initialize LIBERO task suite or custom single-BDDL task.
    if custom_task_mode:
        task_suite = None
        num_tasks_in_suite = 1
        logging.info(f"Single-BDDL task mode: {args.single_bddl_file}")
        logging.info(f"Single task name: {args.single_task_name}")
        if args.single_task_description is None:
            logging.warning("single_task_description is not set; using BDDL filename stem as task description.")
    else:
        benchmark_dict = benchmark.get_benchmark_dict()
        task_suite = benchmark_dict[args.task_suite_name]()
        num_tasks_in_suite = task_suite.n_tasks
        logging.info(f"Task suite: {args.task_suite_name}")

    artifact_paths = _setup_artifacts(args)
    video_out_path = artifact_paths["videos"] if artifact_paths else pathlib.Path(args.video_out_path)
    video_out_path.mkdir(parents=True, exist_ok=True)
    episode_results = []
    observation_schema_written = False

    if custom_task_mode:
        max_steps = args.custom_max_steps
    elif args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    # Start evaluation
    total_episodes, total_successes = 0, 0
    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        if custom_task_mode:
            initial_states = None
            env, task_description = _get_single_bddl_env(
                args.single_bddl_file,
                args.single_task_description,
                LIBERO_ENV_RESOLUTION,
                args.seed,
            )
            if args.disable_env_success_check:
                patched = _disable_env_success_check(env)
                logging.warning(
                    "Disabled env success checker for custom BDDL artifact collection. Patched: %s",
                    patched,
                )
            policy_prompt = str(args.policy_prompt or task_description)
        else:
            # Get task
            task = task_suite.get_task(task_id)

            # Get default LIBERO initial states
            initial_states = task_suite.get_task_init_states(task_id)

            # Initialize LIBERO environment and task description
            env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
            policy_prompt = str(task_description)

        # Start episodes
        task_episodes, task_successes = 0, 0
        for episode_idx in tqdm.tqdm(range(args.num_trials_per_task)):
            logging.info(f"\nTask: {task_description}")
            if custom_task_mode:
                logging.info(f"Policy prompt: {policy_prompt}")

            episode_error = ""
            done = False
            action_records = []
            object_pose_records = []
            object_pose_status = None

            action_plan = collections.deque()

            # Reset environment.
            # Built-in LIBERO benchmark suites use fixed initial states.
            # Custom BDDL mode uses env.reset() directly because there is no task_suite init-state table.
            if custom_task_mode:
                obs = env.reset()
            else:
                env.reset()
                obs = env.set_init_state(initial_states[episode_idx])

            # Setup
            t = 0
            replay_images = []

            logging.info(f"Starting episode {task_episodes+1}...")
            while t < max_steps + args.num_steps_wait:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < args.num_steps_wait:
                        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    if artifact_paths and args.save_observation_schema and not observation_schema_written:
                        _write_json(
                            artifact_paths["observations"] / "observation_schema.json",
                            _get_observation_schema(obs),
                        )
                        observation_schema_written = True

                    # Get preprocessed image
                    # IMPORTANT: rotate 180 degrees to match train preprocessing
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                    )
                    wrist_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                    )

                    # Save preprocessed image for replay video
                    replay_images.append(img)

                    if not action_plan:
                        # Finished executing previous action chunk -- compute new chunk
                        # Prepare observations dict
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": np.concatenate(
                                (
                                    obs["robot0_eef_pos"],
                                    _quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"],
                                )
                            ),
                            "prompt": policy_prompt,
                        }

                        # Query model to get action
                        action_chunk = client.infer(element)["actions"]
                        assert (
                            len(action_chunk) >= args.replan_steps
                        ), f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                        action_plan.extend(action_chunk[: args.replan_steps])

                    action = action_plan.popleft()
                    if artifact_paths and args.save_actions:
                        action_record = _get_action_record(t - args.num_steps_wait, action)
                        action_records.append(action_record)

                    if artifact_paths and args.save_object_poses:
                        object_pose_result = _get_object_poses(env)
                        if object_pose_result["available"]:
                            object_pose_records.append(
                                {
                                    "step": t - args.num_steps_wait,
                                    "poses": object_pose_result["poses"],
                                }
                            )
                        elif object_pose_status is None:
                            object_pose_status = {
                                "available": False,
                                "reason": object_pose_result["reason"],
                            }

                    # Execute action in environment
                    obs, reward, done, info = env.step(action.tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                except Exception as e:
                    episode_error = str(e)
                    logging.exception("Caught exception during rollout.")
                    break

            task_episodes += 1
            total_episodes += 1

            # Save a replay video of the episode
            suffix = "success" if done else "failure"
            task_segment = task_description.replace(" ", "_")
            video_name = f"rollout_task{task_id:03d}_episode{episode_idx:03d}_{task_segment}_{suffix}.mp4"
            video_path = video_out_path / video_name
            imageio.mimwrite(
                video_path,
                [np.asarray(x) for x in replay_images],
                fps=10,
            )

            if artifact_paths:
                episode_key = f"episode_{task_id:03d}_{episode_idx:03d}"
                if args.save_actions:
                    _write_jsonl(artifact_paths["actions"] / f"{episode_key}.jsonl", action_records)
                if args.save_object_poses:
                    if object_pose_records:
                        _write_jsonl(artifact_paths["object_poses"] / f"{episode_key}.jsonl", object_pose_records)
                    else:
                        status = object_pose_status or {"available": False, "reason": "No real env steps completed."}
                        _write_json(
                            artifact_paths["object_poses"] / f"{episode_key}_status.json",
                            {"object_pose_status": status},
                        )

                episode_results.append(
                    {
                        "task_suite_name": _task_suite_label(args),
                        "task_id": task_id,
                        "task_description": task_description,
                        "trial_index": episode_idx,
                        "success": bool(done),
                        "steps": max(0, t - args.num_steps_wait),
                        "video_path": str(video_path),
                        "error": episode_error,
                    }
                )
                _write_episode_results(artifact_paths["run_dir"], episode_results)

            # Log current results
            logging.info(f"Success: {done}")
            logging.info(f"# episodes completed so far: {total_episodes}")
            logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

        # Log final results
        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")

    logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _get_single_bddl_env(single_bddl_file: str, task_description: Optional[str], resolution: int, seed: int):
    """Initializes a LIBERO environment directly from a custom BDDL file."""
    task_bddl_file = pathlib.Path(single_bddl_file)
    description = task_description or task_bddl_file.stem.replace("_", " ")

    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, description


def _disable_env_success_check(env):
    """Disable LIBERO's success checker on env wrappers that expose it."""
    patched = []
    seen = set()
    candidate = env
    for _ in range(5):
        if candidate is None or id(candidate) in seen:
            break
        seen.add(id(candidate))
        if hasattr(candidate, "_check_success"):
            candidate._check_success = lambda: False
            patched.append(type(candidate).__name__)
        candidate = getattr(candidate, "env", None)
    return patched


def _task_suite_label(args: Args) -> str:
    return args.single_task_name if args.single_bddl_file is not None else args.task_suite_name


def _setup_artifacts(args: Args):
    if not args.save_artifacts:
        return None

    if args.output_dir is None:
        timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = pathlib.Path("outputs") / "openpi_pi05_libero" / timestamp
    else:
        run_dir = pathlib.Path(args.output_dir)

    paths = {
        "run_dir": run_dir,
        "videos": run_dir / "videos",
        "actions": run_dir / "actions",
        "observations": run_dir / "observations",
        "object_poses": run_dir / "object_poses",
        "metadata": run_dir / "metadata",
        "logs": run_dir / "logs",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    args.video_out_path = str(paths["videos"])
    _write_json(
        paths["metadata"] / "run_metadata.json",
        {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "task_suite_name": _task_suite_label(args),
            "requested_task_suite_name": args.task_suite_name,
            "single_bddl_file": args.single_bddl_file,
            "single_task_name": args.single_task_name,
            "single_task_description": args.single_task_description,
            "policy_prompt": args.policy_prompt,
            "disable_env_success_check": args.disable_env_success_check,
            "seed": args.seed,
            "num_trials_per_task": args.num_trials_per_task,
            "host": args.host,
            "port": args.port,
            "resize_size": args.resize_size,
            "replan_steps": args.replan_steps,
            "output_dir": str(run_dir),
            "cwd": os.getcwd(),
        },
    )
    return paths


def _write_episode_results(run_dir, rows):
    fieldnames = [
        "task_suite_name",
        "task_id",
        "task_description",
        "trial_index",
        "success",
        "steps",
        "video_path",
        "error",
    ]
    csv_path = run_dir / "episode_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    _write_json(run_dir / "episode_results.json", rows)


def _write_json(path, value):
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(value), f, indent=2)
        f.write("\n")


def _write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(_json_safe(row)) + "\n")


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _get_observation_schema(obs):
    schema = []
    for key, value in sorted(obs.items()):
        array = np.asarray(value)
        schema.append({"key": key, "shape": list(array.shape), "dtype": str(array.dtype)})
    return {"observations": schema}


def _get_action_record(step, action):
    action_array = np.asarray(action)
    return {
        "step": step,
        "action": action_array.tolist(),
        "action_min": float(np.min(action_array)),
        "action_max": float(np.max(action_array)),
    }


def _get_object_poses(env):
    sim = getattr(env, "sim", None)
    model = getattr(sim, "model", None)
    data = getattr(sim, "data", None)
    if model is None or data is None:
        return {"available": False, "reason": "env.sim.model or env.sim.data is unavailable."}

    body_names = getattr(model, "body_names", None)
    body_xpos = getattr(data, "body_xpos", None)
    body_xquat = getattr(data, "body_xquat", None)
    if body_names is None or body_xpos is None:
        return {"available": False, "reason": "sim body names or body positions are unavailable."}

    poses = []
    for body_id, body_name in enumerate(body_names):
        name = body_name.decode("utf-8") if isinstance(body_name, bytes) else str(body_name)
        if not name or name in {"world", "table", "floor"} or name.startswith("robot"):
            continue
        pose = {"body_id": body_id, "body_name": name, "position": np.asarray(body_xpos[body_id]).tolist()}
        if body_xquat is not None:
            pose["quaternion"] = np.asarray(body_xquat[body_id]).tolist()
        poses.append(pose)

    if not poses:
        return {"available": False, "reason": "No non-robot body poses found."}
    return {"available": True, "poses": poses}


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
