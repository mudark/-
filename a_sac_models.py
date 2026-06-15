import collections
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal

CURRENT_PATH = os.path.dirname(os.path.realpath(__file__))
MODEL_DIR = os.path.join(CURRENT_PATH, "models")
if not os.path.exists(MODEL_DIR):
    os.mkdir(MODEL_DIR)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOG_SIG_MAX = 2
LOG_SIG_MIN = -3
epsilon = 1e-6

class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, dtype=np.float32)
        self.var = np.ones(shape, dtype=np.float32)
        self.count = 0
        
        # [개선] 텐서 변환 시 매번 메모리를 할당하지 않도록 캐싱 변수 추가
        self._mean_tensor = None
        self._var_tensor = None

    def update(self, x):
        if x.ndim == 1:
            x = np.expand_dims(x, axis=0)
            
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + delta**2 * self.count * batch_count / tot_count
        self.mean, self.var, self.count = new_mean, m_2 / tot_count, tot_count
        
        # 통계가 업데이트되면 텐서 캐시 초기화
        self._mean_tensor = None
        self._var_tensor = None

    def normalize(self, x):
        if torch.is_tensor(x):
            # [개선] 매 스텝 텐서를 새로 생성하지 않고 캐싱된 텐서를 재사용 (메모리 누수/속도 저하 방지)
            if self._mean_tensor is None or self._mean_tensor.device != x.device:
                self._mean_tensor = torch.tensor(self.mean, dtype=x.dtype, device=x.device)
                self._var_tensor = torch.tensor(self.var, dtype=x.dtype, device=x.device)
            return (x - self._mean_tensor) / (torch.sqrt(self._var_tensor) + 1e-8)
            
        return (x - self.mean) / (np.sqrt(self.var) + 1e-8)

class RND(nn.Module):
    def __init__(self, obs_dim, device=DEVICE):
        super().__init__()
        self.device = device
        self.target = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, 32))
        for p in self.target.parameters(): p.requires_grad = False
        
        self.predictor = nn.Sequential(
            nn.Linear(obs_dim, 128), 
            nn.ReLU(), 
            nn.Linear(128, 128), 
            nn.ReLU(), 
            nn.Linear(128, 32)
        )
        
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=1e-4)
        self.to(device)

    def get_reward(self, obs):
        # [개선] 불필요한 디바이스 이동 방어 코드 추가
        if obs.device != self.device:
            obs = obs.to(self.device)
        target_feat = self.target(obs)
        pred_feat = self.predictor(obs)
        reward = (target_feat - pred_feat).pow(2).mean(dim=1).detach()
        return reward

    def update(self, obs):
        if obs.device != self.device:
            obs = obs.to(self.device)
        target_feat = self.target(obs).detach()
        pred_feat = self.predictor(obs)
        loss = (target_feat - pred_feat).pow(2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

class GaussianPolicy(nn.Module):
    def __init__(self, n_features, n_actions, hidden_dim=256, action_space=None):
        super(GaussianPolicy, self).__init__()

        self.linear1 = nn.Linear(n_features, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.linear3 = nn.Linear(hidden_dim, hidden_dim)
        self.ln3 = nn.LayerNorm(hidden_dim)

        self.mean_linear = nn.Linear(hidden_dim, n_actions)
        self.log_std_linear = nn.Linear(hidden_dim, n_actions)

        if action_space is None:
            self.register_buffer("action_scale", torch.tensor(1.))
            self.register_buffer("action_bias", torch.tensor(0.))
        else:
            self.register_buffer("action_scale", torch.FloatTensor((action_space.high - action_space.low) / 2.))
            self.register_buffer("action_bias", torch.FloatTensor((action_space.high + action_space.low) / 2.))

        self.to(DEVICE)

    def forward(self, state):
        # [개선] 신경망 내부의 타입/디바이스 검사 로직 제거 (외부에서 처리하도록 위임하여 연산 속도 극대화)
        x = F.relu(self.ln1(self.linear1(state)))
        x = F.relu(self.ln2(self.linear2(x)))
        x = F.relu(self.ln3(self.linear3(x)))
        
        mean = self.mean_linear(x)
        log_std = self.log_std_linear(x)
        log_std = torch.clamp(log_std, min=LOG_SIG_MIN, max=LOG_SIG_MAX)
        return mean, log_std

    def get_action(self, state, exploration: bool = True):
        # state가 numpy 배열인 경우 여기서 텐서로 변환
        if isinstance(state, np.ndarray):
            state = torch.tensor(state, dtype=torch.float32, device=DEVICE)
            
        if exploration:
            action, _, _, _ = self.sample(state)
        else:
            with torch.no_grad():
                mean, _ = self.forward(state)
                action = torch.tanh(mean) * self.action_scale + self.action_bias
        return action.detach().cpu().numpy()

    def sample(self, state, reparameterization_trick=False):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        dist = Normal(mean, std)

        if reparameterization_trick:
            x_t = dist.rsample()
        else:
            x_t = dist.sample()

        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias

        log_prob = dist.log_prob(x_t)
        # [개선] log_prob 계산 시 수치적 안정성 강화
        y_t_squared = y_t.pow(2)
        log_prob = log_prob - torch.log(self.action_scale * (1.0 - y_t_squared) + epsilon)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        entropy = dist.entropy().mean()
        return action, log_prob, mean, entropy

class SoftQNetwork(nn.Module):
    def __init__(self, n_features, n_actions):
        super().__init__()

        input_dim = n_features + n_actions

        self.q1 = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )

        self.q2 = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)

        q1 = self.q1(x)
        q2 = self.q2(x)

        return q1, q2

class NumpyReplayBuffer:
    def __init__(self, obs_dim: int, action_dim: int, capacity: int):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

        self.observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.next_observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=bool)

    def extend(self, obs_batch, action_batch, next_obs_batch, reward_batch, done_batch) -> None:
        batch_size = obs_batch.shape[0]
        end_idx = self.ptr + batch_size

        if end_idx <= self.capacity:
            self.observations[self.ptr:end_idx] = obs_batch
            self.actions[self.ptr:end_idx] = action_batch
            self.next_observations[self.ptr:end_idx] = next_obs_batch
            self.rewards[self.ptr:end_idx, 0] = reward_batch
            self.dones[self.ptr:end_idx, 0] = done_batch
        else:
            overflow = end_idx - self.capacity
            remain = batch_size - overflow

            self.observations[self.ptr:self.capacity] = obs_batch[:remain]
            self.actions[self.ptr:self.capacity] = action_batch[:remain]
            self.next_observations[self.ptr:self.capacity] = next_obs_batch[:remain]
            self.rewards[self.ptr:self.capacity, 0] = reward_batch[:remain]
            self.dones[self.ptr:self.capacity, 0] = done_batch[:remain]

            self.observations[:overflow] = obs_batch[remain:]
            self.actions[:overflow] = action_batch[remain:]
            self.next_observations[:overflow] = next_obs_batch[remain:]
            self.rewards[:overflow, 0] = reward_batch[remain:]
            self.dones[:overflow, 0] = done_batch[remain:]

        self.ptr = (self.ptr + batch_size) % self.capacity
        self.size = min(self.size + batch_size, self.capacity)

    def sample(self, batch_size: int):
        # 1. 고보상 후보군 추출 (배치의 2배수로 연산 최적화)
        candidate_idx = np.random.randint(0, self.size, size=batch_size * 2)
        candidate_rewards = self.rewards[candidate_idx, 0]

        # 2. 엘리트(성공 샘플) 비율 20% 적용 및 안전장치 추가
        success_ratio = 0.2
        top_k = max(1, int(batch_size * success_ratio))

        # 3. 보상이 높은 상위 20% 엘리트 추출
        best = np.argsort(candidate_rewards)[-top_k:]
        elite_idx = candidate_idx[best]

        # 4. 나머지 80% 무작위 추출 및 병합
        random_idx = np.random.randint(0, self.size, size=batch_size - top_k)
        indices = np.concatenate([elite_idx, random_idx])

        # 5. 메모리 할당 및 타입 변환 최적화 분리 적용
        obs = torch.from_numpy(self.observations[indices]).to(DEVICE, non_blocking=True)
        actions = torch.from_numpy(self.actions[indices]).to(DEVICE, non_blocking=True)
        next_obs = torch.from_numpy(self.next_observations[indices]).to(DEVICE, non_blocking=True)
        rewards = torch.from_numpy(self.rewards[indices]).to(DEVICE, non_blocking=True)
        dones = torch.from_numpy(self.dones[indices].astype(np.float32)).to(DEVICE, non_blocking=True)

        return obs, actions, next_obs, rewards, dones

    def size_func(self) -> int:
        return self.size
    
    def state_dict(self):
        return {
            "observations": self.observations,
            "actions": self.actions,
            "next_observations": self.next_observations,
            "rewards": self.rewards,
            "dones": self.dones,
            "ptr": self.ptr,
            "size": self.size,
            "capacity": self.capacity,
        }

    def load_state_dict(self, state):
        self.observations[:] = state["observations"]
        self.actions[:] = state["actions"]
        self.next_observations[:] = state["next_observations"]
        self.rewards[:] = state["rewards"]
        self.dones[:] = state["dones"]

        self.ptr = state["ptr"]
        self.size = state["size"]

class PrioritizedReplayBuffer:
    def __init__(self, obs_dim, action_dim, capacity, alpha=0.6):
        self.capacity = int(capacity)
        self.alpha = float(alpha)
        self.buffer = [None] * self.capacity  # 고정 길이 리스트로 변경 (성능/메모리 안정성)
        self.pos = 0
        self.size = 0
        self.priorities = np.zeros((self.capacity,), dtype=np.float32)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)

    def _prepare_sample(self, obs, action, next_obs, reward, done):
        # 1D 또는 스칼라 입력을 안전하게 처리하여 고정 길이 배열 반환
        obs = np.array(obs, dtype=np.float32).reshape(-1)[:self.obs_dim].copy()
        next_obs = np.array(next_obs, dtype=np.float32).reshape(-1)[:self.obs_dim].copy()
        action = np.array(action, dtype=np.float32).reshape(-1)[:self.action_dim].copy()
        reward = float(np.array(reward).astype(np.float32).reshape(-1)[0])
        done = bool(np.array(done).reshape(-1)[0])
        return obs, action, next_obs, reward, done

    def push(self, obs, action, next_obs, reward, done):
        """
        단일 샘플 또는 배치(첫 차원=batch)를 모두 처리.
        - obs, action, next_obs: numpy array 또는 list
        - reward, done: 스칼라 또는 1D 배열(배치)
        """
        obs_arr = np.array(obs)
        # 배치인지 단일 샘플인지 판별
        if obs_arr.ndim == 1:
            # 단일 샘플
            sample = self._prepare_sample(obs, action, next_obs, reward, done)
            max_prio = self.priorities.max() if self.size > 0 else 1.0
            self.buffer[self.pos] = sample
            self.priorities[self.pos] = max_prio
            self.pos = (self.pos + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
        else:
            # 배치: 각 행을 개별 샘플로 저장
            batch_size = obs_arr.shape[0]
            actions_arr = np.array(action)
            next_obs_arr = np.array(next_obs)
            rewards_arr = np.array(reward)
            dones_arr = np.array(done)
            for i in range(batch_size):
                sample = self._prepare_sample(obs_arr[i], actions_arr[i], next_obs_arr[i],
                                              rewards_arr[i], dones_arr[i])
                max_prio = self.priorities.max() if self.size > 0 else 1.0
                self.buffer[self.pos] = sample
                self.priorities[self.pos] = max_prio
                self.pos = (self.pos + 1) % self.capacity
                self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, beta=0.4):
        assert self.size > 0, "PrioritizedReplayBuffer is empty"
        batch_size = int(batch_size)
        if self.size == self.capacity:
            prios = self.priorities
        else:
            prios = self.priorities[:self.size]

        probs = prios ** self.alpha
        probs_sum = probs.sum()
        if probs_sum <= 0 or np.isnan(probs_sum):
            # 우연히 우선순위가 모두 0이거나 NaN이면 균등 확률로 샘플링
            probs = np.ones_like(probs) / probs.shape[0]
        else:
            probs = probs / probs_sum

        indices = np.random.choice(self.size, batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]

        total = float(self.size)
        weights = (total * probs[indices]) ** (-beta)
        weights = weights / (weights.max() + 1e-8)

        obs, actions, next_obs, rewards, dones = zip(*samples)

        # np.stack으로 강제 배치 형태로 만들고 DEVICE로 이동
        obs_t = torch.from_numpy(np.stack(obs)).to(DEVICE, non_blocking=True)
        actions_t = torch.from_numpy(np.stack(actions)).to(DEVICE, non_blocking=True)
        next_obs_t = torch.from_numpy(np.stack(next_obs)).to(DEVICE, non_blocking=True)
        rewards_t = torch.from_numpy(np.stack(rewards).astype(np.float32)).unsqueeze(1).to(DEVICE, non_blocking=True)
        dones_t = torch.from_numpy(np.stack(dones).astype(np.float32)).unsqueeze(1).to(DEVICE, non_blocking=True)
        weights_t = torch.from_numpy(weights.astype(np.float32)).to(DEVICE, non_blocking=True)

        return obs_t, actions_t, next_obs_t, rewards_t, dones_t, weights_t, indices

    def update_priorities(self, indices, td_errors):
        # indices -> numpy 1D
        if isinstance(indices, torch.Tensor):
            indices = indices.detach().cpu().numpy()
        else:
            indices = np.array(indices)

        if indices.ndim == 0:
            indices = indices.reshape(1)

        # td_errors -> numpy 1D
        if isinstance(td_errors, torch.Tensor):
            td_errors = td_errors.detach().cpu().numpy()
        else:
            td_errors = np.array(td_errors)

        td_errors = np.atleast_1d(td_errors).reshape(-1)

        # 길이 불일치 방어
        if len(indices) != len(td_errors):
            min_len = min(len(indices), len(td_errors))
            indices = indices[:min_len]
            td_errors = td_errors[:min_len]

        for idx, err in zip(indices, td_errors):
            idx = int(idx)
            self.priorities[idx] = float(abs(err)) + 1e-6

    def __len__(self):
        return int(self.size)
