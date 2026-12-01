#!/usr/bin/env python3
"""Extract fixed-episode arrays from an r2dreamer DreamerV3 checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


ARRAY_NAMES = [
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


def to_numpy(value) -> np.ndarray:
    return value.detach().cpu().numpy()


def scalar(value) -> float:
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


def observation_tensor(obs: dict[str, Any], device: str) -> dict[str, Any]:
    import torch

    result = {}
    for key, value in obs.items():
        if key.startswith("log_"):
            continue
        array = np.asarray(value)
        if array.ndim == 0:
            array = array[None]
        result[key] = torch.as_tensor(array[None], device=device)
    return result


def load_config(source_root: Path, domain: str, task: str, seed: int, device: str):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(
        version_base=None, config_dir=str(source_root / "configs")
    ):
        config = compose(
            config_name="configs",
            overrides=[
                f"env={domain}",
                f"env.task={task}",
                f"seed={seed}",
                f"device={device}",
                "env.env_num=1",
                "env.eval_episode_num=1",
                "model.rep_loss=dreamer",
                "model.compile=False",
                "trainer.video_pred_log=False",
            ],
        )
    return config


def build_agent(
    checkpoint: Path,
    source_root: Path,
    domain: str,
    task: str,
    seed: int,
    device: str,
):
    sys.path.insert(0, str(source_root))
    import torch
    from dreamer import Dreamer
    from envs import make_env

    config = load_config(source_root, domain, task, seed, device)
    env = make_env(config.env, 0)
    agent = Dreamer(config.model, env.observation_space, env.action_space).to(device)
    state = torch.load(checkpoint, map_location=device)
    agent.load_state_dict(state["agent_state_dict"])
    agent.eval()
    agent.requires_grad_(requires_grad=False)
    return agent, config


def action_sensitivity(agent, post_stoch, post_deter, action, deltas: list[float]):
    import torch

    base_action = action.clamp(-1.0, 1.0)
    base_stoch, base_deter = agent._frozen_rssm.img_step(
        post_stoch, post_deter, base_action
    )
    base_feat = agent._frozen_rssm.get_feat(base_stoch, base_deter)
    base_reward = agent._frozen_reward(base_feat).mode()
    base_value = agent._frozen_value(base_feat).mode()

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
    stoch = post_stoch.repeat(len(perturbed), 1, 1)
    deter = post_deter.repeat(len(perturbed), 1)
    next_stoch, next_deter = agent._frozen_rssm.img_step(stoch, deter, perturbed)
    feat = agent._frozen_rssm.get_feat(next_stoch, next_deter)
    reward = agent._frozen_reward(feat).mode()
    value = agent._frozen_value(feat).mode()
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


def open_loop_diagnostics(
    agent,
    arrays: dict[str, np.ndarray],
    horizons: list[int],
) -> dict[str, np.ndarray]:
    import torch

    actions = torch.as_tensor(arrays["action"], device=agent.device)
    steps = len(actions)
    reward_errors = []
    image_errors = []
    kl_values = []
    next_images: list[np.ndarray] = []
    stoch_shape = arrays["post.logit"].shape[1:]
    for horizon in horizons:
        rewards = []
        images = []
        kls = []
        for start in range(max(0, steps - horizon)):
            stoch = torch.as_tensor(
                arrays["post.stoch"][start].reshape(stoch_shape)[None],
                device=agent.device,
            )
            deter = torch.as_tensor(
                arrays["deter"][start][None], device=agent.device
            )
            for offset in range(horizon):
                stoch, deter = agent._frozen_rssm.img_step(
                    stoch, deter, actions[start + offset][None]
                )
            feat = agent._frozen_rssm.get_feat(stoch, deter)
            predicted_reward = scalar(agent._frozen_reward(feat).mode())
            rewards.append(
                abs(predicted_reward - float(arrays["reward"][start + horizon]))
            )
            prior_logit = agent._frozen_rssm._img_net(deter)
            predicted_prob = to_numpy(torch.softmax(prior_logit[0], dim=-1))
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
                    agent.decoder(stoch, deter)["image"].mode()[0]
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
    config,
    source_root: Path,
    episode_id: int,
    domain: str,
    max_steps: int | None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import torch
    from envs import make_env

    env = make_env(config.env, episode_id)
    obs = env.reset()
    state = agent.get_initial_state(1)
    array_names = list(ARRAY_NAMES)
    has_visual_decoder = "image" in agent.decoder.cnn_shapes
    if has_visual_decoder:
        array_names.extend(
            ["observation_image", "reconstruction_image", "reconstruction_mse"]
        )
    arrays: dict[str, list[Any]] = {name: [] for name in array_names}
    done = False
    step = 0
    while not done and (max_steps is None or step < max_steps):
        batch = observation_tensor(obs, config.device)
        raw_image = (
            to_numpy(batch["image"][0]).astype(np.uint8, copy=False)
            if has_visual_decoder
            else None
        )
        with torch.no_grad():
            p_obs = agent.preprocess(batch)
            embed = agent._frozen_encoder(p_obs)
            prev_stoch = state["stoch"]
            prev_deter = state["deter"]
            prev_action = state["prev_action"]
            post_stoch, post_deter, post_logit = agent._frozen_rssm.obs_step(
                prev_stoch,
                prev_deter,
                prev_action,
                embed,
                batch["is_first"],
            )
            feat = agent._frozen_rssm.get_feat(post_stoch, post_deter)
            action_dist = agent._frozen_actor(feat)
            action = action_dist.mode
            reward_pred = agent._frozen_reward(feat).mode()
            continuation_pred = agent._frozen_cont(feat).mean
            value = agent._frozen_value(feat).mode()

            if step == 0:
                prior_stoch = post_stoch
                prior_logit = post_logit
            else:
                prior_stoch, prior_deter = agent._frozen_rssm.img_step(
                    prev_stoch, prev_deter, prev_action
                )
                prior_logit = agent._frozen_rssm._img_net(prior_deter)
            post_prob = torch.softmax(post_logit, dim=-1)
            prior_prob = torch.softmax(prior_logit, dim=-1)
            action_np = to_numpy(action)[0]
            next_obs, reward, done, info = env.step(action_np)
            stoch_shape = tuple(post_logit.shape[1:])
            current = {
                "post.logit": to_numpy(post_logit)[0].reshape(stoch_shape),
                "post.prob": to_numpy(post_prob)[0],
                "post.stoch": to_numpy(post_stoch)[0],
                "prior.logit": to_numpy(prior_logit)[0].reshape(stoch_shape),
                "prior.prob": to_numpy(prior_prob)[0],
                "prior.stoch": to_numpy(prior_stoch)[0],
                "deter": to_numpy(post_deter)[0],
                "feat": to_numpy(feat)[0],
                "action": action_np,
                "action_logprob": scalar(action_dist.log_prob(action).sum(-1)),
                "reward": float(reward),
                "discount": float(info.get("discount", 1.0 - float(done))),
                "reward_pred": scalar(reward_pred),
                "continuation_pred": scalar(continuation_pred),
                "value": scalar(value),
                "is_first": bool(obs["is_first"]),
                "is_last": bool(done),
                "is_terminal": bool(obs.get("is_terminal", False)),
            }
            current.update(
                action_sensitivity(
                    agent,
                    post_stoch,
                    post_deter,
                    action,
                    [-0.5, 0.5],
                )
            )
            if has_visual_decoder:
                reconstruction = agent.decoder(post_stoch, post_deter)["image"].mode()
                reconstruction_np = to_numpy(reconstruction[0])
                observation_np = raw_image
                current.update(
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
        for name, value in current.items():
            arrays[name].append(prepare_array(name, value))
        from tensordict import TensorDict

        state = TensorDict(
            {"stoch": post_stoch, "deter": post_deter, "prev_action": action},
            batch_size=(1,),
        )
        obs = next_obs
        step += 1
    env.close()
    finalized = {name: np.stack(values) for name, values in arrays.items()}
    finalized.update(open_loop_diagnostics(agent, finalized, [1, 5, 15, 45]))
    metadata = {
        "episode": episode_id,
        "steps": step,
        "policy": "eval_mode",
        "task": config.env.task,
        "domain": domain,
        "implementation": "r2dreamer",
        "source_root": str(source_root),
    }
    return finalized, metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument(
        "--domain", choices=["dmc_proprio", "dmc_vision"], required=True
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    agent, config = build_agent(
        args.checkpoint,
        args.source_root.resolve(),
        args.domain,
        args.task,
        args.seed,
        args.device,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "domain": args.domain,
        "task": args.task,
        "seed": args.seed,
        "implementation": "r2dreamer",
        "episodes": [],
        "arrays": {},
    }
    for episode_id in range(args.episodes):
        arrays, metadata = extract_episode(
            agent,
            config,
            args.source_root.resolve(),
            episode_id,
            args.domain,
            args.max_steps,
        )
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
