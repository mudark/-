# https://gymnasium.farama.org/environments/classic_control/cart_pole/
import os

import gymnasium as gym
import numpy as np
import torch

from a_sac_models import MODEL_DIR, GaussianPolicy


def test(env, actor, model_params, num_episodes):
    rms_mean = model_params["rms_mean"]
    rms_var = model_params["rms_var"]

    # i=1
    # while True:
    for i in range(num_episodes):
        episode_reward = 0

        observation, _ = env.reset()

        episode_steps = 0
        done = False

        while not done:
            episode_steps += 1

            # RMS 정규화
            norm_obs = (observation - rms_mean) / np.sqrt(rms_var + 1e-8)

            action = actor.get_action(norm_obs, exploration= True) #False)

            next_observation, reward, terminated, truncated, _ = env.step(action)

            episode_reward += reward
            observation = next_observation
            done = terminated or truncated

        print(
            f"[EPISODE: {i}] "
            f"EPISODE_STEPS: {episode_steps:4d}, "
            f"EPISODE REWARD: {episode_reward:7.1f}"
        )

def main_play(num_episodes: int, env_name: str) -> None:
    env = gym.make(env_name, render_mode="human")

    n_features = env.observation_space.shape[0]
    n_actions = env.action_space.shape[0]

    policy = GaussianPolicy(n_features=n_features, n_actions=n_actions, action_space=env.action_space)
    # model_params = torch.load(os.path.join(MODEL_DIR, "sac_{0}_latest.pth".format(env_name)), weights_only=True)
    model_params = torch.load(
        os.path.join(MODEL_DIR, "sac_{0}_latest.pth".format(env_name)),
        weights_only=False
    )
    # policy.load_state_dict(model_params)
    if "policy_state_dict" in model_params:
        policy.load_state_dict(model_params["policy_state_dict"])
        print("성공적으로 정책 가중치를 로드했습니다!")
    else:
        # 만약 저 키가 없다면 전체를 그냥 로드해봅니다.
        policy.load_state_dict(model_params)
    
    print(model_params.keys())
    policy.eval()

    test(
        env,
        policy,
        model_params,
        num_episodes=num_episodes
    )

    env.close()

if __name__ == "__main__":
    NUM_EPISODES = 5
    # ENV_NAME = "Ant-v5"
    ENV_NAME = "BipedalWalkerHardcore-v3" # "Pendulum-v1"

    main_play(num_episodes=NUM_EPISODES, env_name=ENV_NAME)
