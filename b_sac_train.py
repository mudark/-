import os
import time
from datetime import datetime
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from a_sac_models import MODEL_DIR, GaussianPolicy, SoftQNetwork, NumpyReplayBuffer, DEVICE, RND, RunningMeanStd, PrioritizedReplayBuffer

import wandb

class SAC:
    def __init__(self, envs: gym.vector.VectorEnv, test_env: gym.Env, config: dict, use_wandb: bool, rnd: RND) -> None:
        self.envs = envs
        self.num_envs = envs.num_envs 
        self.test_env = test_env
        self.use_wandb = use_wandb
        self.rnd = rnd
        self.rms = RunningMeanStd(shape=envs.single_observation_space.shape)
        self.best_reward = -float('inf')
        self.rnd_reward_rms = RunningMeanStd(shape=())

        self.env_name = config["env_name"]
        self.current_time = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")

        if use_wandb:
            self.wandb = wandb.init(project=f"sac_{self.env_name}", name=self.current_time, config=config)
        else:
            self.wandb = None

        # 하이퍼파라미터
        self.max_num_episodes = config["max_num_episodes"]
        self.batch_size = config["batch_size"]
        self.learning_rate = config["learning_rate"]
        self.gamma = config["gamma"]
        self.print_episode_interval = config["print_episode_interval"]
        self.validation_time_steps_interval = config["validation_time_steps_interval"]
        self.validation_num_episodes = config["validation_num_episodes"]
        self.episode_reward_avg_solved = config["episode_reward_avg_solved"]
        self.steps_between_train = config["steps_between_train"]
        self.soft_update_tau = config["soft_update_tau"]
        self.replay_buffer_size = config["replay_buffer_size"]
        self.learning_starts = config["learning_starts"]
        self.automatic_entropy_tuning = config["automatic_entropy_tuning"]

        n_features = envs.single_observation_space.shape[0]
        n_actions = envs.single_action_space.shape[0]

        # Policy & Q 네트워크 초기화
        self.policy = GaussianPolicy(n_features=n_features, n_actions=n_actions, action_space=envs.single_action_space)
        self.q_network = SoftQNetwork(n_features=n_features, n_actions=n_actions).to(DEVICE)
        self.target_q_network = SoftQNetwork(n_features=n_features, n_actions=n_actions).to(DEVICE)
        self.target_q_network.load_state_dict(self.q_network.state_dict())

        # Optimizer & Scheduler
        self.policy_optimizer = optim.AdamW(self.policy.parameters(), lr=self.learning_rate)
        self.q_network_optimizer = optim.AdamW(self.q_network.parameters(), lr=self.learning_rate)

        self.policy_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.policy_optimizer, T_max=config.get("T_max"), eta_min=1e-5
        )
        self.q_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.q_network_optimizer, T_max=config.get("T_max"), eta_min=1e-5
        )

        # Replay Buffer
        self.replay_buffer = NumpyReplayBuffer(obs_dim=n_features, action_dim=n_actions, capacity=self.replay_buffer_size)
        self.per_buffer = PrioritizedReplayBuffer(obs_dim=n_features,action_dim=n_actions,capacity=self.replay_buffer_size)
        # Entropy tuning
        if self.automatic_entropy_tuning:
            self.target_entropy = -float(n_actions) 
            self.log_alpha = torch.tensor(-1.0, requires_grad=True, device=DEVICE)
            self.alpha_optimizer = optim.AdamW([self.log_alpha], lr=self.learning_rate)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = config.get("alpha")
        print("alpha =", self.log_alpha.exp().item() if self.automatic_entropy_tuning else self.alpha)

        # 기타 상태 변수
        self.time_steps = 0
        self.training_time_steps = 0
        self.max_alpha = 5.0
        self.save_interval_episodes = config.get("save_interval_episodes", 100)

        self.config = config
        self.recent_rewards = deque(maxlen=20)
        self.recent_lengths = deque(maxlen=20)

        self.last_save_episode = 0
        latest_filename = f"sac_{self.env_name}_latest.pth"
        self.load_model(latest_filename)


    def train_loop(self) -> None:
        current_rnd_loss = 0.0
        validation_episode_reward_avg = -1500
        policy_loss = q_1_td_loss = q_2_td_loss = alpha_loss = mu = entropy = 0.0

        initial_beta = self.config["initial_beta"]
        final_beta = self.config["final_beta"]
        decay_steps = self.config["decay_steps"]

        self.last_validation_episode = 0
        self.last_print_episode = 0

        observations, _ = self.envs.reset()

        episode_rewards = np.zeros(self.num_envs)
        episode_steps = np.zeros(self.num_envs)
        completed_episodes = 0

        sps_start_time = time.time()
        sps_start_steps = self.time_steps

        while True : #completed_episodes < self.max_num_episodes:

            beta = max(final_beta, initial_beta - (initial_beta - final_beta) * (self.time_steps / decay_steps))
            norm_obs = self.rms.normalize(observations) if hasattr(self,'rms') else observations

            if self.time_steps < self.learning_starts:
                actions = np.array([self.envs.single_action_space.sample() for _ in range(self.num_envs)])
            else:
                actions = self.policy.get_action(norm_obs, exploration=True)

            next_observations, rewards, terminations, truncations, infos = self.envs.step(actions)
            self.time_steps += self.num_envs
            dones = np.logical_or(terminations, truncations)
            real_next_obs = next_observations.copy()

            if "_final_observation" in infos:
                for i in range(self.num_envs):
                    if infos["_final_observation"][i]:
                        real_next_obs[i] = infos["final_observation"][i]

            if hasattr(self,'rms'):
                self.rms.update(real_next_obs)

            shaped_rewards = rewards.astype(np.float32)
            any_episode_ended = False

            for i in range(self.num_envs):
                episode_steps[i] += 1
                episode_rewards[i] += rewards[i]

                if dones[i]:
                    completed_episodes += 1
                    any_episode_ended = True

                    self.recent_rewards.append(episode_rewards[i])
                    self.recent_lengths.append(episode_steps[i])

                    episode_rewards[i] = 0
                    episode_steps[i] = 0

            self.replay_buffer.extend(observations, actions, real_next_obs, shaped_rewards, terminations)
            self.per_buffer.push(observations, actions, real_next_obs, shaped_rewards, terminations)
            updates_to_do = (self.time_steps // self.steps_between_train) - self.training_time_steps

            if updates_to_do > 0:
                updates_to_do = min(updates_to_do, 16)

                for _ in range(updates_to_do):
                    (
                        policy_loss,
                        q_1_td_loss,
                        q_2_td_loss,
                        alpha_loss,
                        mu,
                        entropy,
                        current_rnd_loss
                    ) = self.train(beta)

            if any_episode_ended:
                avg_reward = np.mean(self.recent_rewards) if len(self.recent_rewards) > 0 else 0
                avg_length = np.mean(self.recent_lengths) if len(self.recent_lengths) > 0 else 0

                # 1. 모델 자동 저장 및 SPS 출력
                if completed_episodes - self.last_save_episode >= self.save_interval_episodes:
                    self.last_save_episode = completed_episodes
                    self.model_save(avg_reward)
                    
                    time_elapsed = time.time() - sps_start_time
                    steps_elapsed = self.time_steps - sps_start_steps
                    sps = int(steps_elapsed / time_elapsed) if time_elapsed > 0 else 0
                    
                    print(f"--- [Epi. {completed_episodes:4,}, Steps {self.time_steps:8,}] 모델 자동 저장 ---")
                    print(f"    Avg Reward: {avg_reward:>7.1f} | SPS: {sps:5d} | Train Steps: {self.training_time_steps:6,}")
                    
                    sps_start_time = time.time()
                    sps_start_steps = self.time_steps
                else:
                    # 저장 주기가 아니더라도 SPS 계산은 필요함
                    time_elapsed = time.time() - sps_start_time
                    steps_elapsed = self.time_steps - sps_start_steps
                    sps = int(steps_elapsed / time_elapsed) if time_elapsed > 0 else 0

                # 2. 발리데이션 검증 (결과값 저장)
                val_avg = validation_episode_reward_avg # 기본값 유지용
                if completed_episodes - self.last_validation_episode >= 20:
                    self.last_validation_episode = completed_episodes
                    _, val_avg = self.validate() # 리턴되는 평균값을 정확히 수령!

                # 3. W&B 실시간 로그 업로드 (이중 train 제거하고 로그만 깔끔하게)
                if self.use_wandb:
                    self.log_wandb(
                        val_avg=val_avg,
                        ep_reward_avg=avg_reward,
                        ep_len_avg=avg_length,
                        sps=sps,
                        p_loss=policy_loss,
                        q1_loss=q_1_td_loss,
                        q2_loss=q_2_td_loss,
                        a_loss=alpha_loss,
                        mu=mu,
                        ent=entropy,
                        rnd_loss=current_rnd_loss,
                        ep=completed_episodes, # 혹은 self.time_steps
                        beta=beta
                    )

            observations = next_observations

        print("Total Training End.")

        if self.wandb:
            self.wandb.finish()

    def log_wandb(self, val_avg, ep_reward_avg, ep_len_avg, sps, p_loss, q1_loss, q2_loss, a_loss, mu, ent, rnd_loss, ep, beta) -> None:
        self.wandb.log({
            "Metrics/Validation Mean Reward": val_avg,
            "Metrics/Train Moving Avg Reward": ep_reward_avg,
            "Metrics/Train Moving Avg Survival": ep_len_avg,
            "System/Steps Per Second (SPS)": sps,
            "Losses/Policy Loss": p_loss,
            "Losses/Critic 1 Loss": q1_loss,
            "Losses/Critic 2 Loss": q2_loss,
            "Losses/Alpha Loss": a_loss,
            "Losses/RND Loss": rnd_loss,
            "Hyperparams/Alpha": self.alpha,
            "Hyperparams/Mu": mu,
            "Hyperparams/Entropy": ent,
            "Hyperparams/Beta (RND)": beta,
            "System/Replay Buffer Size": self.replay_buffer.size,
            "System/Training Steps": self.training_time_steps,
        }, step=ep)
        print("#", end="", flush=True)

    def train(self, beta: float):
        self.training_time_steps += 1
        per_size = int(self.batch_size * 0.1)
        rand_size = self.batch_size - per_size

        # 샘플링
        if len(self.per_buffer) < per_size or self.replay_buffer.size_func() < rand_size:
            # 버퍼가 부족하면 전체를 랜덤 버퍼에서 샘플링
            observations, actions, next_observations, rewards, dones = self.replay_buffer.sample(self.batch_size)
            weights = torch.ones(self.batch_size, device=DEVICE)
            indices = None
        else:
            obs1, act1, next1, rew1, done1, weights, indices = self.per_buffer.sample(per_size, beta=0.4)
            obs2, act2, next2, rew2, done2 = self.replay_buffer.sample(rand_size)

            # 차원 맞추기
            if obs1.dim() == 3: obs1 = obs1.view(obs1.size(0), -1)
            if next1.dim() == 3: next1 = next1.view(next1.size(0), -1)
            if act1.dim() == 3: act1 = act1.view(act1.size(0), -1)

            # 디바이스 통일
            obs1, act1, next1, rew1, done1, weights = [x.to(DEVICE) for x in (obs1, act1, next1, rew1, done1, weights)]
            obs2, act2, next2, rew2, done2 = [x.to(DEVICE) for x in (obs2, act2, next2, rew2, done2)]

            # 크기 체크
            if obs1.size(0) != per_size or obs2.size(0) != rand_size:
                # 크기가 안 맞으면 전체를 랜덤 버퍼에서 샘플링
                observations, actions, next_observations, rewards, dones = self.replay_buffer.sample(self.batch_size)
                weights = torch.ones(self.batch_size, device=DEVICE)
                indices = None
            else:
                # 합치기
                observations = torch.cat([obs1, obs2], dim=0)
                actions = torch.cat([act1, act2], dim=0)
                next_observations = torch.cat([next1, next2], dim=0)
                rewards = torch.cat([rew1, rew2], dim=0)
                dones = torch.cat([done1, done2], dim=0)

        rewards = rewards.view(-1, 1)
        dones = dones.view(-1, 1)

        # RMS 정규화
        if hasattr(self, "rms"):
            observations = self.rms.normalize(observations)
            next_observations = self.rms.normalize(next_observations)

        # RND 보상 추가
        if hasattr(self, "rnd"):
            with torch.no_grad():
                intrinsic_rewards = self.rnd.get_reward(next_observations).unsqueeze(1)
                self.rnd_reward_rms.update(intrinsic_rewards.cpu().numpy())
                intrinsic_rewards *= (1.0 / np.sqrt(self.rnd_reward_rms.var + 1e-8)).item()
                intrinsic_rewards = torch.clamp(intrinsic_rewards, -5.0, 5.0)
            combined_rewards = rewards + beta * intrinsic_rewards
        else:
            combined_rewards = rewards

        rnd_loss = 0.0
        if hasattr(self, "rnd") and self.training_time_steps % 4 == 0:
            rnd_loss = self.rnd.update(next_observations)

        # --------------------
        # Critic 업데이트
        # --------------------
        with torch.no_grad():
            next_state_action, next_state_log_pi, _, _ = self.policy.sample(next_observations)
            qf1_next_target, qf2_next_target = self.target_q_network(next_observations, next_state_action)
            min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - self.alpha * next_state_log_pi
            target_values = combined_rewards + self.gamma * min_qf_next_target * (1.0 - dones.float())

        with torch.amp.autocast("cuda"):
            qf1, qf2 = self.q_network(observations, actions)
            qf1_loss = F.mse_loss(qf1.float(), target_values.float())
            qf2_loss = F.mse_loss(qf2.float(), target_values.float())
            qf_loss = qf1_loss + qf2_loss

        self.q_network_optimizer.zero_grad()
        qf_loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), 3.0)
        self.q_network_optimizer.step()

        # TD 오차 계산 (기존)
        td_errors = (qf1.detach() - target_values.detach()).abs()

        # 안전하게 CPU로 이동 후 numpy 1D 배열로 변환
        td_errors_np = td_errors.detach().cpu().numpy().reshape(-1)

        # indices를 안전하게 numpy 1D 배열로 통일
        if isinstance(indices, torch.Tensor):
            indices_np = indices.detach().cpu().numpy().reshape(-1)
        else:
            # indices가 None, 스칼라, 리스트, np.ndarray 등 어떤 형태든 처리
            if indices is None:
                indices_np = np.array([], dtype=np.int64)
            else:
                indices_np = np.array(indices)
                # 스칼라인 경우 1D로 변환
                if indices_np.ndim == 0:
                    indices_np = indices_np.reshape(1)

        # 길이 불일치 방어: 길이가 맞지 않으면 가능한 범위만 업데이트하거나 건너뜀
        if indices_np.size == 0:
            # 인덱스가 비어있으면 업데이트할 게 없음
            pass
        else:
            if indices_np.shape[0] != td_errors_np.shape[0]:
                # 안전하게 최소 길이만큼만 사용
                min_len = min(indices_np.shape[0], td_errors_np.shape[0])
                indices_np = indices_np[:min_len]
                td_errors_np = td_errors_np[:min_len]

            # 호출 (이제 indices_np는 1D numpy, td_errors_np는 1D numpy)
            self.per_buffer.update_priorities(indices_np, td_errors_np)


        # --------------------
        # Actor 업데이트
        # --------------------
        sample_actions, log_pi, mu, entropy = self.policy.sample(observations, reparameterization_trick=True)
        with torch.amp.autocast("cuda"):
            qf1_pi, qf2_pi = self.q_network(observations, sample_actions)
            min_qf_pi = torch.min(qf1_pi, qf2_pi)

        policy_loss = -(min_qf_pi - self.alpha * log_pi).mean()
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 3.0)
        self.policy_optimizer.step()

        # Entropy 튜닝
        if self.automatic_entropy_tuning:
            alpha_loss = (-self.log_alpha.exp() * (log_pi.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            nn.utils.clip_grad_norm_([self.log_alpha], 3.0)
            self.alpha_optimizer.step()
            with torch.no_grad():
                self.alpha = self.log_alpha.exp().item()
                self.alpha = max(self.alpha, 0.07)
                self.alpha = min(self.alpha, self.max_alpha)
                self.log_alpha.data = torch.log(torch.tensor(self.alpha, device=DEVICE))
        else:
            alpha_loss = torch.tensor(0.0, device=DEVICE)

        # 타깃 네트워크 soft update
        self.soft_synchronize_models(self.q_network, self.target_q_network, self.soft_update_tau)

        self.policy_scheduler.step()
        self.q_scheduler.step()

        return (
            policy_loss.item(),
            qf1_loss.item(),
            qf2_loss.item(),
            alpha_loss.item(),
            mu.mean().item(),
            entropy.item(),
            rnd_loss
        )


    def soft_synchronize_models(self, source_model, target_model, tau):
        source_model_state = source_model.state_dict()
        target_model_state = target_model.state_dict()
        for k, v in source_model_state.items():
            target_model_state[k] = (1.0 - tau) * target_model_state[k] + tau * v
        target_model.load_state_dict(target_model_state)
    
    def load_model(self, model_filename: str) -> None:
        model_path = os.path.join(MODEL_DIR, model_filename)

        if not os.path.exists(model_path):
            print(f"[WARNING] 모델 없음: {model_path}")
            return

        print(f"[LOAD] {model_path}")

        checkpoint = torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=False
        )

        if 'replay_buffer' in checkpoint:
            self.replay_buffer.load_state_dict(checkpoint['replay_buffer'])

        if "rnd_state_dict" in checkpoint and checkpoint["rnd_state_dict"] is not None:
            if hasattr(self, 'rnd'):
                self.rnd.load_state_dict(checkpoint["rnd_state_dict"])

        if (
            "rnd_optimizer_state_dict" in checkpoint
            and checkpoint["rnd_optimizer_state_dict"] is not None
            and hasattr(self.rnd, "optimizer")
        ):
            self.rnd.optimizer.load_state_dict(checkpoint["rnd_optimizer_state_dict"])

        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])

        if 'target_q_network_state_dict' in checkpoint:
            self.target_q_network.load_state_dict(checkpoint['target_q_network_state_dict'])
        else:
            self.target_q_network.load_state_dict(checkpoint['q_network_state_dict'])

        if 'policy_optimizer_state_dict' in checkpoint:
            self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])

        if 'q_network_optimizer_state_dict' in checkpoint:
            self.q_network_optimizer.load_state_dict(checkpoint['q_network_optimizer_state_dict'])

        if self.automatic_entropy_tuning:
            if checkpoint.get('log_alpha') is not None:
                self.log_alpha.data.copy_(checkpoint['log_alpha'].to(DEVICE))

            if checkpoint.get('alpha_optimizer_state_dict') is not None:
                self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer_state_dict'])

            self.alpha = self.log_alpha.exp().item()

        if "rnd_reward_rms_mean" in checkpoint:
            self.rnd_reward_rms.mean = checkpoint["rnd_reward_rms_mean"]
            self.rnd_reward_rms.var = checkpoint["rnd_reward_rms_var"]
            self.rnd_reward_rms.count = checkpoint["rnd_reward_rms_count"]
        
        self.rms.mean = checkpoint['rms_mean']
        self.rms.var = checkpoint['rms_var']
        self.rms.count = checkpoint['rms_count']

        self.time_steps = checkpoint.get('time_steps', 0)
        self.training_time_steps = (self.time_steps // self.steps_between_train)

        self.per_buffer = PrioritizedReplayBuffer(
            obs_dim=self.envs.single_observation_space.shape[0],
            action_dim=self.envs.single_action_space.shape[0],
            capacity=self.replay_buffer_size
        )

        # [수정] 무조건 버퍼를 무시하고 덮어씌우던 로직 제거. 체크포인트에 있으면 가져오고 없으면 계산.
        #self.training_time_steps = checkpoint.get('training_time_steps', self.time_steps // self.steps_between_train)

        print("=== LOAD SUCCESS ===")
        print(f"time_steps = {self.time_steps:,}")
        print(f"training_steps = {self.training_time_steps:,}")
        print(f"alpha = {self.alpha:.6f}")
        print("Replay Size:", self.replay_buffer.size)
        print("Q:", next(self.q_network.parameters()).mean().item())
        print("TargetQ:", next(self.target_q_network.parameters()).mean().item())
        print("updates_to_do =", (self.time_steps // self.steps_between_train) - self.training_time_steps)
        print("====================")

    def model_save(self, validation_episode_reward_avg: float):

        filename = f"sac_{self.env_name}_latest.pth"

        save_dict = {
            "policy_state_dict": self.policy.state_dict(),
            "q_network_state_dict": self.q_network.state_dict(),
            "target_q_network_state_dict": self.target_q_network.state_dict(),

            "policy_optimizer_state_dict": self.policy_optimizer.state_dict(),
            "q_network_optimizer_state_dict": self.q_network_optimizer.state_dict(),

            "log_alpha": self.log_alpha.detach().cpu() if self.automatic_entropy_tuning else None,
            "alpha_optimizer_state_dict": self.alpha_optimizer.state_dict() if self.automatic_entropy_tuning else None,

            "rms_mean": self.rms.mean,
            "rms_var": self.rms.var,
            "rms_count": self.rms.count,

            # 추가
            "time_steps": self.time_steps,
            "training_time_steps": self.training_time_steps,

            "replay_buffer": self.replay_buffer.state_dict(),

            "rnd_state_dict": self.rnd.state_dict() if hasattr(self, 'rnd') else None,
            "rnd_optimizer_state_dict": self.rnd.optimizer.state_dict() if hasattr(self.rnd, "optimizer") else None,

            "rnd_reward_rms_mean": self.rnd_reward_rms.mean,
            "rnd_reward_rms_var": self.rnd_reward_rms.var,
            "rnd_reward_rms_count": self.rnd_reward_rms.count,
        }
        torch.save(save_dict, os.path.join(MODEL_DIR, filename))
        print(f"[SAVE] {filename}")

    def validate(self) -> tuple[np.ndarray, float]:
        episode_reward_lst = np.zeros(shape=(self.validation_num_episodes,), dtype=float)

        for i in range(self.validation_num_episodes):
            episode_reward = 0
            observation, _ = self.test_env.reset()
            done = False

            while not done:
                norm_obs = self.rms.normalize(observation) if hasattr(self, 'rms') else observation
                action = self.policy.get_action(norm_obs, exploration=False)
                next_observation, reward, terminated, truncated, _ = self.test_env.step(action)
                episode_reward += reward
                observation = next_observation
                done = terminated or truncated

            episode_reward_lst[i] = episode_reward

        episode_reward_avg = np.average(episode_reward_lst)
        max_r = self.replay_buffer.rewards[:self.replay_buffer.size].max() if self.replay_buffer.size > 0 else 0
        print(f"[Monitor] Replay Max Reward: {max_r:.2f}"
              f"[Validation] Avg Reward: {episode_reward_avg:.3f}"
              f"Max:{episode_reward_lst.max():.1f} "
              f"Min:{episode_reward_lst.min():.1f}")
        return episode_reward_lst, episode_reward_avg

def main() -> None:
    print("TORCH VERSION:", torch.__version__)
    ENV_NAME = "BipedalWalkerHardcore-v3"

    def make_env(rank):
      def _init():
          # 각 프로세스마다 다른 시드를 부여하여 데이터 다양성 확보
          env = gym.make(ENV_NAME)
          # 필요시 env.reset(seed=1000 + rank) 등으로 활용 가능
          return env
      return _init

    # [수정] Windows 환경의 통신 오버헤드 테스트를 위해 환경 수를 8로 줄이고 SyncVectorEnv로 변경
    NUM_ENVS = 4
    envs = gym.vector.AsyncVectorEnv([make_env(i) for i in range(NUM_ENVS)])
    test_env = gym.make(ENV_NAME)

    config = {
        "env_name": ENV_NAME,                              
        "max_num_episodes": 200_000,                        
        "batch_size": 512,                                 
        
        "steps_between_train": 6,                           
        
        "learning_starts": 20_000,                          
        "learning_rate": 0.003,                            
        "gamma": 0.99,                                      
        "soft_update_tau": 0.05 ,#0.005,                           
        
        "initial_beta": 0.007,
        "final_beta": 0.003,
        "T_max" : 2_000_000,
        "decay_steps": 5_000_000,

        "print_episode_interval": 20,                       
        "validation_time_steps_interval": 10_000,           
        "validation_num_episodes": 20,                       
        "episode_reward_avg_solved": 300,  
        "alpha":0.25,                
        "automatic_entropy_tuning": False, # True, 
        "replay_buffer_size": 1_000_000,
        "save_interval_episodes": 100,  
    }

    use_wandb = True
    rnd = RND(obs_dim=envs.single_observation_space.shape[0])
    sac = SAC(envs=envs, test_env=test_env, config=config, use_wandb=use_wandb, rnd=rnd)
    sac.train_loop()


if __name__ == "__main__":
    main()