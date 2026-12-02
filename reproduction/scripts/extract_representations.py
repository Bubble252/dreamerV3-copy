#!/usr/bin/env python3
"""Extract fixed-episode DreamerV3 representations from a checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "reproduction" / "configs" / "diagnostics.json"


class EpisodeRecorder:
    def __init__(self, array_names: list[str]):
        self.array_names = list(array_names)
        self.data: dict[str, list[np.ndarray]] = {
            name: [] for name in self.array_names
        }

    def append(self, name: str, value: Any) -> None:
        if name not in self.data:
            self.data[name] = []
        self.data[name].append(np.asarray(value))

    def finalize(self) -> dict[str, np.ndarray]:
        arrays = {
            name: np.stack(values)
            for name, values in self.data.items()
            if values
        }
        missing = sorted(set(self.array_names) - set(arrays))
        if missing:
            raise ValueError(f"empty representation arrays: {missing}")
        return arrays


class DummyLogger:
    def __init__(self):
        self.step = 0

    def scalar(self, *args, **kwargs):
        return None

    def video(self, *args, **kwargs):
        return None

    def write(self, *args, **kwargs):
        return None


def recursive_update(base: dict, update: dict) -> None:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            recursive_update(base[key], value)
        else:
            base[key] = value


def load_config(domain: str, task: str, seed: int, device: str):
    from ruamel.yaml import YAML

    data = YAML(typ="safe").load((REPO_ROOT / "configs.yaml").read_text())
    config_dict: dict[str, Any] = {}
    for name in ("defaults", domain, "debug"):
        recursive_update(config_dict, data[name])
    config_dict.update(
        {
            "task": task,
            "seed": seed,
            "device": device,
            "compile": False,
            "video_pred_log": False,
            "envs": 1,
            "eval_episode_num": 1,
            "log_every": 10,
            "size": tuple(config_dict["size"]),
        }
    )
    config_dict["time_limit"] = int(config_dict["time_limit"]) // int(
        config_dict["action_repeat"]
    )
    return types.SimpleNamespace(**config_dict)


def to_numpy(value) -> np.ndarray:
    return value.detach().cpu().numpy()


def flatten_prediction(value) -> float:
    return float(np.asarray(to_numpy(value)).reshape(-1)[0])


def prepare_array(name: str, value: Any) -> np.ndarray:
    array = np.asarray(value)
    if name in {"post.stoch", "prior.stoch"}:
        return array.reshape(array.shape[:-2] + (-1,)).astype(np.float32, copy=False)
    if name in {
        "action_logprob",
        "reward",
        "discount",
        "reward_pred",
        "continuation_pred",
        "value",
    }:
        return array.astype(np.float32, copy=False)
    return array


def normalize_compiled_state_dict(
    state_dict: dict[str, Any],
) -> dict[str, Any]:
    return {
        key.replace("_orig_mod.", ""): value
        for key, value in state_dict.items()
    }


def build_agent(checkpoint_path: Path, domain: str, task: str, seed: int, device: str):
    sys.path.insert(0, str(REPO_ROOT))
    # dm_control initializes its renderer during the first import. Initialize it
    # from PYOPENGL_PLATFORM=osmesa before dreamer.py sets MUJOCO_GL=osmesa.
    from dm_control import suite as _dm_control_suite  # noqa: F401
    import torch
    import dreamer as dreamer_module

    config = load_config(domain, task, seed, device)
    env = dreamer_module.make_env(config, "eval", 0)
    config.num_actions = (
        env.action_space.n
        if hasattr(env.action_space, "n")
        else env.action_space.shape[0]
    )
    agent = dreamer_module.Dreamer(
        env.observation_space,
        env.action_space,
        config,
        DummyLogger(),
        iter(()),
    ).to(config.device)
    checkpoint = torch.load(checkpoint_path, map_location=config.device)
    agent.load_state_dict(
        normalize_compiled_state_dict(checkpoint["agent_state_dict"])
    )
    agent.eval()
    agent.requires_grad_(requires_grad=False)
    try:
        env.close()
    except AttributeError:
        # gym 0.22 forwards close() to the DMC env, which has no close method.
        pass
    return (
        agent,
        lambda episode_id: dreamer_module.make_env(
            config, "eval", episode_id
        ),
        config,
    )


def repeat_state(state: dict, repeats: int):
    return {
        key: value.repeat(repeats, *([1] * (value.ndim - 1)))
        for key, value in state.items()
    }


def action_sensitivity(
    agent,
    post: dict,
    action,
    deltas: list[float],
):
    import torch

    base_action = action.clamp(-1.0, 1.0)
    base_state = agent._wm.dynamics.img_step(post, base_action)
    base_feat = agent._wm.dynamics.get_feat(base_state)
    base_reward = agent._wm.heads["reward"](base_feat).mode()
    base_value = agent._task_behavior.value(base_feat).mode()

    action_dim = base_action.shape[-1]
    perturbed = []
    for dimension in range(action_dim):
        for delta in deltas:
            candidate = base_action.clone()
            candidate[:, dimension] = torch.clamp(
                candidate[:, dimension] + float(delta), -1.0, 1.0
            )
            perturbed.append(candidate)
    perturbed = torch.cat(perturbed, dim=0)
    state = repeat_state(post, len(perturbed))
    next_state = agent._wm.dynamics.img_step(state, perturbed)
    feat = agent._wm.dynamics.get_feat(next_state)
    reward = agent._wm.heads["reward"](feat).mode()
    value = agent._task_behavior.value(feat).mode()
    shape = (action_dim, len(deltas))
    return {
        "action_sensitivity_feature": np.linalg.norm(
            to_numpy(feat) - to_numpy(base_feat), axis=-1
        ).reshape(shape),
        "action_sensitivity_reward": (
            to_numpy(reward) - to_numpy(base_reward)
        ).reshape(shape),
        "action_sensitivity_value": (
            to_numpy(value) - to_numpy(base_value)
        ).reshape(shape),
    }


def state_from_arrays(
    arrays: dict[str, np.ndarray],
    index: int,
    device,
):
    import torch

    return {
        "stoch": torch.as_tensor(
            arrays["post.stoch"][index].reshape(
                arrays["post.logit"].shape[1:],
            )[None],
            device=device,
        ),
        "deter": torch.as_tensor(arrays["deter"][index][None], device=device),
    }


def open_loop_diagnostics(
    agent,
    arrays: dict[str, np.ndarray],
    horizons: list[int],
) -> dict[str, np.ndarray]:
    import torch

    device = next(agent._wm.parameters()).device
    actions = torch.as_tensor(arrays["action"], device=device)
    steps = len(actions)
    reward_errors = []
    image_errors = []
    kl_values = []
    next_images: list[np.ndarray] = []
    for horizon in horizons:
        rewards = []
        images = []
        kls = []
        for start in range(max(0, steps - horizon)):
            state = {
                key: value.to(device)
                for key, value in state_from_arrays(arrays, start, device).items()
            }
            for offset in range(horizon):
                state = agent._wm.dynamics.img_step(
                    state, actions[start + offset][None], sample=False
                )
            feat = agent._wm.dynamics.get_feat(state)
            predicted_reward = flatten_prediction(
                agent._wm.heads["reward"](feat).mode()
            )
            rewards.append(abs(predicted_reward - float(arrays["reward"][start + horizon])))
            predicted_prob = to_numpy(torch.softmax(state["logit"][0], dim=-1))
            target_prob = arrays["post.prob"][start + horizon]
            kls.append(
                float(
                    np.sum(
                        target_prob
                        * (
                            np.log(np.clip(target_prob, 1e-8, 1.0))
                            - np.log(np.clip(predicted_prob, 1e-8, 1.0))
                        )
                    )
                )
            )
            if "observation_image" in arrays:
                predicted_image = to_numpy(
                    agent._wm.heads["decoder"](feat)["image"].mode()[0]
                )
                target = arrays["observation_image"][start + horizon].astype(
                    np.float32
                ) / 255.0
                images.append(float(np.mean((predicted_image - target) ** 2)))
                if horizon == horizons[0]:
                    next_images.append(predicted_image)
        reward_errors.append(float(np.mean(rewards)) if rewards else float("nan"))
        if "observation_image" in arrays:
            image_errors.append(float(np.mean(images)) if images else float("nan"))
        kl_values.append(float(np.mean(kls)) if kls else float("nan"))
    result = {
        "open_loop_reward_mse_by_horizon": np.asarray(
            reward_errors, dtype=np.float32
        ),
        "posterior_prior_kl_by_horizon": np.asarray(kl_values, dtype=np.float32),
    }
    if "observation_image" in arrays:
        result["open_loop_mse_by_horizon"] = np.asarray(
            image_errors, dtype=np.float32
        )
        if next_images:
            if len(next_images) < steps:
                next_images.extend([next_images[-1]] * (steps - len(next_images)))
            result["open_loop_prediction"] = np.stack(next_images[:steps]).astype(
                np.float32
            )
    return result


def extract_episode(
    agent,
    env,
    config,
    episode_id: int,
    domain: str,
    max_steps: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import torch

    obs = env.reset()
    array_names = [
        "post.logit",
        "post.prob",
        "post.stoch",
        "prior.logit",
        "prior.prob",
        "prior.stoch",
        "deter",
        "feat",
        "action",
        "action_logprob",
        "reward",
        "discount",
        "reward_pred",
        "continuation_pred",
        "value",
        "is_first",
        "is_last",
        "is_terminal",
        "action_sensitivity_feature",
        "action_sensitivity_reward",
        "action_sensitivity_value",
    ]
    has_visual_decoder = "image" in agent._wm.heads["decoder"].cnn_shapes
    if has_visual_decoder:
        array_names.extend(
            ["observation_image", "reconstruction_image", "reconstruction_mse"]
        )
    recorder = EpisodeRecorder(
        array_names
    )
    done = False
    latent = None
    previous_action = None
    step = 0
    while not done and (max_steps is None or step < max_steps):
        batch = {
            key: np.ascontiguousarray(np.asarray(value))[None]
            for key, value in obs.items()
            if not key.startswith("log_")
        }
        with torch.no_grad():
            processed = agent._wm.preprocess(batch)
            embed = agent._wm.encoder(processed)
            post, prior = agent._wm.dynamics.obs_step(
                latent,
                previous_action,
                embed,
                processed["is_first"],
            )
            feat = agent._wm.dynamics.get_feat(post)
            actor = agent._task_behavior.actor(feat)
            action = actor.mode()
            action_logprob = actor.log_prob(action).sum(-1)
            reward_pred = agent._wm.heads["reward"](feat).mode()
            continuation_pred = agent._wm.heads["cont"](feat).mean
            value_pred = agent._task_behavior.value(feat).mode()

            post_prob = torch.softmax(post["logit"], -1)
            prior_prob = torch.softmax(prior["logit"], -1)
            arrays = {
                "post.logit": to_numpy(post["logit"])[0].reshape(
                    post["logit"].shape[1], -1
                ),
                "post.prob": to_numpy(post_prob)[0],
                "post.stoch": to_numpy(post["stoch"])[0],
                "prior.logit": to_numpy(prior["logit"])[0].reshape(
                    prior["logit"].shape[1], -1
                ),
                "prior.prob": to_numpy(prior_prob)[0],
                "prior.stoch": to_numpy(prior["stoch"])[0],
                "deter": to_numpy(post["deter"])[0],
                "feat": to_numpy(feat)[0],
                "action": to_numpy(action)[0],
                "action_logprob": flatten_prediction(action_logprob),
                "reward_pred": flatten_prediction(reward_pred),
                "continuation_pred": flatten_prediction(continuation_pred),
                "value": flatten_prediction(value_pred),
                "is_first": bool(obs["is_first"]),
            }

            action_np = to_numpy(action)[0]
            obs, reward, done, info = env.step({"action": action_np})
            obs["reward"] = np.asarray(reward, dtype=np.float32)
            obs["discount"] = np.asarray(info.get("discount", 1.0 - float(done)))
            arrays.update(
                {
                    "reward": float(reward),
                    "discount": float(obs["discount"]),
                    "is_last": bool(done),
                    "is_terminal": bool(obs.get("is_terminal", False)),
                }
            )
            arrays.update(
                action_sensitivity(
                    agent,
                    post,
                    action,
                    [
                        -0.5,
                        0.5,
                    ],
                )
            )
            if has_visual_decoder:
                reconstruction = agent._wm.heads["decoder"](feat)["image"].mode()
                reconstruction_np = to_numpy(reconstruction[0])
                observation_np = np.asarray(obs["image"])
                arrays.update(
                    {
                        "observation_image": observation_np,
                        "reconstruction_image": reconstruction_np,
                        "reconstruction_mse": float(
                            np.mean(
                                (
                                    reconstruction_np
                                    - observation_np.astype(np.float32) / 255.0
                                )
                                ** 2
                            )
                        ),
                    }
                )
            arrays = {
                name: prepare_array(name, value) for name, value in arrays.items()
            }
            for name, value in arrays.items():
                recorder.append(name, value)
            latent = {key: value.detach() for key, value in post.items()}
            previous_action = action.detach()
        step += 1

    metadata = {
        "episode": episode_id,
        "steps": step,
        "policy": "eval_mode",
        "task": config.task,
        "domain": domain,
        "implementation": "dreamerv3-torch",
    }
    arrays = recorder.finalize()
    arrays.update(open_loop_diagnostics(agent, arrays, [1, 5, 15, 45]))
    return arrays, metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--domain", choices=["dmc_proprio", "dmc_vision"], required=True
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    if not args.config.is_file():
        parser.error(f"diagnostics config not found: {args.config}")

    agent, make_eval_env, config = build_agent(
        args.checkpoint, args.domain, args.task, args.seed, args.device
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "domain": args.domain,
        "task": args.task,
        "seed": args.seed,
        "episodes": [],
        "arrays": {},
    }
    for episode_id in range(args.episodes):
        env = make_eval_env(episode_id)
        arrays, metadata = extract_episode(
            agent, env, config, episode_id, args.domain, args.max_steps
        )
        try:
            env.close()
        except AttributeError:
            pass
        episode_path = args.output / f"episode_{episode_id:02d}.npz"
        np.savez_compressed(episode_path, **arrays)
        metadata["path"] = str(episode_path)
        metadata["arrays"] = {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in arrays.items()
        }
        (args.output / f"episode_{episode_id:02d}.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n"
        )
        manifest["episodes"].append(metadata)
        manifest["arrays"] = metadata["arrays"]
    (args.output / "representation_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
