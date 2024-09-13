from collections import deque
from typing import Type, Optional, Dict, ClassVar, Any, Union

from stable_baselines3.common import logger
import os, sys
from gymnasium import spaces
import random

import numpy as np
import torch as th
from utils.policies.td_policies import TD3Policy, CnnPolicy, BasePolicy, MultiInputPolicy
from stable_baselines3.sac.policies import MultiInputPolicy as SACMultiInputPolicy
# from torch.distributions import
from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.utils import get_schedule_fn
from tqdm import tqdm
from stable_baselines3.common.utils import polyak_update, get_parameters_by_name

from utils.test.debug import get_network_statistics, check_none_parameters
from copy import deepcopy
from utils.common import set_seed
is_BP_value = True


def soft_update(target, source, tau):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_((1.0 - tau) * target_param.data + tau * param.data)


def check(returns, r, done, dim=0):
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots()
    ax1.plot(th.stack([th.stack(returns).cpu().T[dim], th.stack(r).cpu().T[dim]]).T)
    ax1.legend(["return", "reward"])
    ax2 = ax1.twinx()
    ax2.plot(th.stack(done).cpu().T[dim], 'r-')
    ax2.set_ylabel('done', color='r')
    ax1.grid()
    plt.show()


def compute_monte_carlo_returns(r, done, next_value, gamma):
    re = next_value[-1]
    returns = []
    for i in reversed(range(len(r))):
        re = r[i] + gamma * re * (~done[i])
        returns.insert(0, re)

    return th.stack(returns)


def compute_sarsa_returns(r, done, next_value, gamma, h=36):
    length = len(r)
    returns = 0
    next_value = th.stack(next_value)
    r = th.stack(r + [th.zeros_like(r[0]) for i in range(h)])
    done = th.stack(done + [th.ones_like(r[0]) for i in range(h)]).to(th.bool)
    active = ~done
    accumulative_r = r[h:]
    for i in reversed(range(h)):
        accumulative_r = r[i:(i + length)] + accumulative_r * gamma * active[i:(i + length)]

    next_value_index = (th.arange(length, dtype=th.int32) + h).clamp_max(length - 1)
    next_value_power = 1 + next_value_index - th.arange(length, dtype=th.int32)
    returns = accumulative_r + \
              next_value[next_value_index] * gamma ** (next_value_power.unsqueeze(1) @ th.ones((1, len(r[0])), dtype=th.int32)).to(next_value.device) \
              * done[next_value_index]
    return returns


def compute_dreamer_returns(r, done, next_value, gamma, max_h=36, lamda=0.99):
    returns = 0
    for h in range(max_h):
        sarsa_returns = compute_sarsa_returns(r, done, next_value, gamma, h)
        if h != max_h - 1:
            returns += (1 - lamda) * (lamda ** h) * sarsa_returns
        else:
            returns += (lamda ** (max_h - 1)) * sarsa_returns

    return returns


# def compute

class RLBuffer:
    reward = []
    action = []
    done = []
    obs = []
    pre_obs = []
    next_value = []
    pre_active = []

    def clear(self):
        self.reward = []
        self.action = []
        self.done = []
        self.obs = []
        self.pre_obs = []
        self.next_value = []
        self.pre_active = []

    def __len__(self):
        return len(self.reward)


class DataBuffer2:
    def __init__(
            self,
            length,
            batch_size,
    ):
        assert length >= batch_size
        self.length = int(length)
        self.batch_size = int(batch_size)
        self.reward = []
        self.obs = []
        self.next_obs = []
        self.done = []
        self.action = []
        self._is_buffer_init = False
        self._index_all = range(self.length)
        self._current_update_index = 0

    def append(self, data):
        if not self._is_buffer_init:
            available_index = th.where(data[5])[0]
            self.obs = data[0][available_index]
            self.reward = data[1][available_index]
            self.action = data[2][available_index]
            self.next_obs = data[3][available_index]
            self.done = data[4][available_index]
            # self.value = data[6][available_index]
            self._is_buffer_init = True

        elif len(self.done) == self.length:
            available_index = th.where(data[5])[0]
            new_data_len = len(available_index)
            index = th.arange(self._current_update_index, self._current_update_index + new_data_len) % self.length
            self._current_update_index = (index[-1] + 1) % self.length
            self.obs[index] = data[0][available_index]
            self.reward[index] = data[1][available_index]
            self.action[index] = data[2][available_index]
            self.next_obs[index] = data[3][available_index]
            self.done[index] = data[4][available_index]
            # self.value[index] = data[6][available_index]

        else:
            free_length = self.length - len(self.done)
            available_index = th.where(data[5])[0]
            cut_available_index = available_index[:free_length]
            self.obs.append(data[0][cut_available_index])
            self.reward = th.cat([self.reward, data[1][cut_available_index]])
            self.action = th.cat([self.action, data[2][cut_available_index]])
            self.next_obs.append(data[3][cut_available_index])
            self.done = th.cat([self.done, data[4][cut_available_index]])
            # self.value = th.cat([self.value, data[6][available_index]])

            if free_length < len(available_index):
                self.append((
                    data[0][available_index[free_length:]],
                    data[1][available_index[free_length:]],
                    data[2][available_index[free_length:]],
                    data[3][available_index[free_length:]],
                    data[4][available_index[free_length:]],
                    data[5][available_index[free_length:]],
                    # data[6][available_index[free_length:]],
                ))

    def sample(self, batch_size=None):
        assert self.sample_available
        index = random.sample(range(len(self)), self.batch_size)
        return self.obs[index], self.reward[index], self.action[index], self.next_obs[index], self.done[index]

    def __len__(self):
        return len(self.done)

    def clear(self):
        self.obs = []
        self.reward = []
        self.action = []
        self.next_obs = []
        self.done = []

        self._is_buffer_init = False

    @property
    def max_Len(self):
        return self.length

    @property
    def sample_available(self):
        return len(self) >= self.batch_size


class DataBuffer3(DataBuffer2):
    def __init__(self, gamma=0.99, **kwargs):
        super().__init__(**kwargs)
        self._cache_buffer = RLBuffer()
        self.gamma = gamma
        self.returns = None

    # self.replay_buffer.append((pre_obs.clone().detach(), reward.clone().detach(), clipped_actions.clone().detach(), obs.clone().detach(), done, pre_active))

    def add(
            self,
            pre_obs,
            reward,
            action,
            obs,
            done,
            next_value,
            pre_active
    ):
        self._cache_buffer.pre_obs.append(pre_obs)
        self._cache_buffer.reward.append(reward)
        self._cache_buffer.action.append(action)
        self._cache_buffer.obs.append(obs)
        self._cache_buffer.done.append(done)
        self._cache_buffer.next_value.append(next_value)
        self._cache_buffer.pre_active.append(pre_active)

    def release(self):
        # returns = compute_monte_carlo_returns(
        #     r=self._cache_buffer.reward,
        #     done=self._cache_buffer.done,
        #     next_value=self._cache_buffer.next_value,
        #     gamma=self.gamma
        # )
        returns = compute_sarsa_returns(r=self._cache_buffer.reward,
                                        done=self._cache_buffer.done,
                                        next_value=self._cache_buffer.next_value,
                                        gamma=self.gamma)

        # returns = compute_dreamer_returns(
        #     r=self._cache_buffer.reward,
        #     done=self._cache_buffer.done,
        #     next_value=self._cache_buffer.next_value,
        #     gamma=self.gamma,
        # )

        for i in range(len(returns)):
            self.append((
                self._cache_buffer.pre_obs[i],
                self._cache_buffer.reward[i],
                self._cache_buffer.action[i],
                self._cache_buffer.obs[i],
                self._cache_buffer.done[i],
                self._cache_buffer.pre_active[i],
                returns[i]
            ))
        self._cache_buffer.clear()

    def clear(self):
        super().clear()
        self.returns = []

    def append(self, data):
        if not self._is_buffer_init:
            available_index = th.where(data[5])[0]
            self.obs = data[0][available_index]
            self.reward = data[1][available_index]
            self.action = data[2][available_index]
            self.next_obs = data[3][available_index]
            self.done = data[4][available_index]
            self.returns = data[6][available_index]
            self._is_buffer_init = True

        elif len(self.done) == self.length:
            available_index = th.where(data[5])[0]
            new_data_len = len(available_index)
            index = th.arange(self._current_update_index, self._current_update_index + new_data_len) % self.length
            self._current_update_index = (index[-1] + 1) % self.length
            self.obs[index] = data[0][available_index]
            self.reward[index] = data[1][available_index]
            self.action[index] = data[2][available_index]
            self.next_obs[index] = data[3][available_index]
            self.done[index] = data[4][available_index]
            self.returns[index] = data[6][available_index]

        else:
            free_length = self.length - len(self.done)
            available_index = th.where(data[5])[0]
            cut_available_index = available_index[:free_length]
            self.obs.append(data[0][cut_available_index])
            self.reward = th.cat([self.reward, data[1][cut_available_index]])
            self.action = th.cat([self.action, data[2][cut_available_index]])
            self.next_obs.append(data[3][cut_available_index])
            self.done = th.cat([self.done, data[4][cut_available_index]])
            self.returns = th.cat([self.returns, data[6][available_index]])

            if free_length < len(available_index):
                self.append((
                    data[0][available_index[free_length:]],
                    data[1][available_index[free_length:]],
                    data[2][available_index[free_length:]],
                    data[3][available_index[free_length:]],
                    data[4][available_index[free_length:]],
                    data[5][available_index[free_length:]],
                    data[6][available_index[free_length:]],
                ))

    def sample(self, batch_size=None):
        if batch_size is not None:
            index = random.sample(range(len(self)), batch_size)
        else:
            assert self.sample_available
            index = random.sample(range(len(self)), self.batch_size)
        return self.obs[index], self.reward[index], self.action[index], self.next_obs[index], self.done[index], self.returns[index]

    @property
    def len_cache(self):
        return len(self._cache_buffer)


class DataBuffer:
    def __init__(
            self,
            length,
            batch_size,
            shuffle=True,
            dtype=tuple,

    ):
        self.length = int(length)
        self.buffer = deque(
            # iterable=dtype,
            maxlen=int(self.length)
        )
        self.dtype = dtype
        self.batch_size = int(batch_size)
        self.shuffle = shuffle

    def sample(self, batch_size=None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        assert self.sample_available
        if self.dtype is tuple:
            data = random.sample(self.buffer, batch_size)
            pre_obs_list = [each_data[0] for each_data in data]
            reward = th.stack([each_data[1] for each_data in data])
            action = th.stack([each_data[2] for each_data in data])
            obs_list = [each_data[3] for each_data in data]
            done = th.stack([each_data[4] for each_data in data])

            pre_obs = {}
            for key in pre_obs_list[0].keys():
                pre_obs[key] = th.stack([each_pre_obs_list[key] for each_pre_obs_list in pre_obs_list])
            obs = {}
            for key in obs_list[0].keys():
                obs[key] = th.stack([each_obs_list[key] for each_obs_list in obs_list])
            return pre_obs, reward, action, obs, done
        else:
            data = None
            raise ValueError("Dtype in replay buffer should be in [tuple]")

    def append(self, data):
        """
            data: s, r, a, s', d, pre_active
        """
        for i in range(len(data[-1])):
            if data[-1][i]:
                self.buffer.append([each_data[i] for each_data in data])

    def __len__(self):
        return len(self.buffer)

    @property
    def max_Len(self):
        return self.length

    @property
    def sample_available(self):
        return len(self) >= self.batch_size


class TemporalDifferBase:
    policy_aliases: ClassVar[Dict[str, Type[BasePolicy]]] = {
        "MultiInputPolicy": MultiInputPolicy,
        "CnnPolicy": CnnPolicy,
        "TD3Policy": TD3Policy,
    }
    observation_space: spaces.Space
    action_space: spaces.Space
    num_envs: int
    lr_schedule: Schedule

    def __init__(
            self,
            env,
            policy: Union[Type, str],
            policy_kwargs: Optional[Dict] = None,
            learning_rate: Union[float, Schedule] = 1e-3,
            logger_kwargs: Optional[Dict[str, Any]] = None,
            commit: Optional[str] = None,
            save_path: Optional[str] = sys,
            dump_step: int = 1e4,
            horizon: float = 32,
            tau: float = 0.005,
            gamma: float = 0.99,
            lamda: float = 0.99,
            n_steps: int = 5,
            buffer_size: int = int(1e6),
            batch_size: int = int(2e5),
            clip_range_vf: float = 0.1,
            pre_stop: float = 0.1,
            policy_noise: float = 0.,
            device: Optional[str] = "cpu",
            seed: int = 42,
            # **kwargs
    ):
        root = os.path.dirname(os.path.abspath(sys.argv[0]))
        self.save_path = f"{root}/saved" if save_path is None else save_path
        self.device = th.device(device)

        self.env = env
        self.env.to(self.device)
        self.num_envs = env.num_envs
        self.observation_space: spaces.Dict = env.observation_space
        self.action_space: spaces.Box = env.action_space

        self._dump_step = dump_step
        self.learning_rate = learning_rate
        self.commit = commit
        self.name = "TDBase"

        self._setup_lr_schedule()
        self.logger_kwargs = {} if logger_kwargs is None else logger_kwargs
        self.policy = self._create_policy(policy, policy_kwargs).to(self.device)

        self.H = horizon
        self.tau = tau
        self.gamma = gamma
        self.lamda = lamda

        self.clip_range_vf = clip_range_vf
        self.pre_stop = pre_stop
        self.n_steps = n_steps
        self.init_policy_noise = policy_noise
        self.policy_noise = policy_noise

        self._build()
        self.replay_buffer = DataBuffer3(
            length=buffer_size,
            batch_size=batch_size,
        )

        self._seed = seed
        self._set_seed()

    def _set_seed(self):
        set_seed(self._seed)

    def _build(self):
        self._create_save_path()

        # build a separate evaluation env so that it will not disturb the normal process of training
        self.eval_env = deepcopy(self.env)

        self.actor = self.policy.actor
        self.critic = self.policy.critic
        self.critic_target = self.policy.critic_target
        self.actor_target = self.policy.actor_target

        self.actor_batch_norm_stats = get_parameters_by_name(self.policy.actor, ["running_"])
        self.critic_batch_norm_stats = get_parameters_by_name(self.policy.critic, ["running_"])
        self.actor_batch_norm_stats_target = get_parameters_by_name(self.policy.actor_target, ["running_"])
        self.critic_batch_norm_stats_target = get_parameters_by_name(self.policy.critic_target, ["running_"])

        # del self.policy.actor_target
        self.env.reset()
        self.eval_env.reset()

    def _create_save_path(self):
        index = 1
        path = f"{self.save_path}/{self.name}_{self.commit}_{index}" if self.commit is not None \
            else f"{self.save_path}/{self.name}_{index}"
        while os.path.exists(path):
            index += 1
            path = f"{self.save_path}/{self.name}_{self.commit}_{index}" if self.commit is not None \
                else f"{self.save_path}/{self.name}_{index}"
        self.policy_save_path = path

    def _create_logger(self,
                       format_strings=None,
                       ) -> logger.Logger:
        if format_strings is None:
            format_strings = ["stdout", "tensorboard"]
        l = logger.configure(self.policy_save_path, format_strings)
        return l

    def _create_policy(
            self,
            policy: Type[BasePolicy],
            policy_kwargs: Optional[Dict],
    ):
        policy_kwargs = {} if policy_kwargs is None else policy_kwargs

        if isinstance(policy, str):
            policy_class = self.policy_aliases[policy]
        else:
            policy_class = policy

        policy = policy_class(
            self.observation_space,
            self.action_space,
            self.lr_schedule,
            **policy_kwargs
        )

        # policy.critic_bp = deepcopy(policy.critic)
        policy.critic_bp = policy.critic
        return policy

    def _setup_lr_schedule(self) -> None:
        """Transform to callable if needed."""
        self.lr_schedule = get_schedule_fn(self.learning_rate)

    def log(self, timestep: int):
        raise NotImplementedError

    def learn(
            self,
            total_timesteps: int,
    ):
        assert self.H >= 1, "horizon must be greater than 1"
        self.policy.train()
        self._logger = self._create_logger(**self.logger_kwargs)

        eq_buffer_len = 100
        # initialization
        eq_rewards_buffer, eq_len_buffer, eq_success_buffer = \
            deque(maxlen=eq_buffer_len), deque(maxlen=eq_buffer_len), deque(maxlen=eq_buffer_len)

        for _ in range(eq_buffer_len):
            eq_success_buffer.append(False)

        current_step, previous_step, previous_time = 0, 0, 0
        try:
            with tqdm(total=total_timesteps) as pbar:
                while current_step < total_timesteps:
                    process_factor = current_step / total_timesteps
                    actor_loss, critic_loss = 0., 0.  # th.tensor(0, device=self.device), th.tensor(0, device=self.device)
                    obs = self.env.get_observation()

                    # info_id_list = [i for i in range(self.num_envs)]
                    active_steps = th.zeros((self.num_envs,), device=self.device)
                    accumulative_discount = th.zeros((self.num_envs,), device=self.device)
                    pre_active = th.ones((self.num_envs,), device=self.device, dtype=th.bool)  # is this step effective or not
                    # negative_agent_list = []

                    for inner_step in range(self.H):
                        # dream a horizon of experience
                        pre_obs = obs
                        # iteration
                        actions = self.policy.actor.get_action(obs, self.policy_noise) - 0
                        clipped_actions = th.clip(
                            actions, th.as_tensor(self.action_space.low, device=self.device), th.as_tensor(self.action_space.high, device=self.device)
                        )
                        values_bp, _ = th.cat(self.policy.critic_bp(obs, clipped_actions), dim=1).min(dim=1)  # retain the gradient # debug
                        # values_bp = th.cat(self.policy.critic_bp(obs, actions), dim=1).mean(dim=1)
                        # value, _ = th.cat(self.policy.critic(obs.detach(), clipped_actions.detach()), dim=1).min(dim=1) # debug

                        # step
                        obs, reward, done, info = self.env.step(clipped_actions)
                        reward, done = reward.to(self.device), done.to(self.device)
                        current_step += self.num_envs

                        # compute the temporal difference
                        with th.no_grad():
                            next_actions = self.actor.get_action(obs)
                            clipped_next_actions = th.clip(
                                next_actions, th.as_tensor(self.action_space.low, device=self.device), th.as_tensor(self.action_space.high, device=self.device)
                            )
                            next_values, _ = th.cat(self.policy.critic_target(obs.detach(), clipped_next_actions.detach()), dim=1).min(dim=1)
                        # next_values = th.cat(self.policy.critic_target(obs.detach(), next_actions.detach()), dim=1).mean(dim=1)

                        # compute the loss
                        discount_factor = self.lamda ** inner_step
                        # actor_loss += -1 * reward * discount_factor * pre_active * (1 - process_factor / 2)
                        if inner_step >= 1 and is_BP_value:
                            # the next value of previous step thus divide lambda
                            actor_loss += -1 * values_bp * discount_factor / self.lamda * pre_active * (process_factor / 2) * self.gamma
                        active_steps += pre_active
                        accumulative_discount += discount_factor * pre_active
                        self.replay_buffer.add(pre_obs=pre_obs.clone().detach(),
                                               reward=reward.clone().detach(),
                                               action=clipped_actions.clone().detach(),
                                               obs=obs.clone().detach(),
                                               done=done.clone().detach(),
                                               pre_active=pre_active,
                                               next_value=next_values.clone().detach()
                                               )
                        pre_active = (~done.to(self.device))

                        if inner_step == 0:
                            self.env.stack()

                        # or pre_active.sum() <= self.env.num_envs / 2
                        if (not pre_active.any()) or (pre_active.sum() <= self.env.num_envs * self.pre_stop):
                            break

                    # the last next_value of the last step
                    if is_BP_value:
                        actions = self.policy.actor(obs, self.policy_noise)
                        clipped_actions = th.clip(
                            actions, th.as_tensor(self.action_space.low, device=self.device), th.as_tensor(self.action_space.high, device=self.device)
                        )
                        values_bp, _ = th.cat(self.policy.critic_bp(obs, clipped_actions), dim=1).min(dim=1)
                        # values_bp = th.cat(self.policy.critic(obs, clipped_actions), dim=1).mean(dim=1)
                        actor_loss += -1 * values_bp * discount_factor / self.lamda * pre_active * (process_factor / 2) * self.gamma

                    fail_in_dream = th.where(done)[0].cpu()
                    # update
                    actor_loss = (actor_loss / active_steps).mean()
                    self.policy.actor.optimizer.zero_grad()
                    actor_loss.backward()
                    # record grad
                    get_network_statistics(self.actor, self._logger, is_record=pbar.n - previous_step >= self._dump_step)
                    # th.nn.utils.clip_grad_value_(self.policy.actor.parameters(), clip_value=1)
                    self.policy.actor.optimizer.step()

                    self.replay_buffer.release()
                    # reset terminated agents
                    self.env.recover()
                    self.env.examine()
                    # reset the negative agents that fail in dream
                    if len(fail_in_dream):
                        self.env.reset_by_id(fail_in_dream)

                    # update critic
                    if self.replay_buffer.sample_available:
                        obs, rewards, actions, next_obs, done, returns = self.replay_buffer.sample() # debug
                        for i in range(self.n_steps):
                            values, _ = th.cat(self.policy.critic(obs, actions), dim=1).min(dim=1)
                            target = returns
                            if self.clip_range_vf is None:
                                # No clipping
                                target = returns
                            else:
                                # Clip the difference between old and new value
                                # NOTE: this depends on the reward scaling
                                target = returns + th.clamp(
                                    values - returns, -self.clip_range_vf, self.clip_range_vf
                                )
                            critic_loss = th.nn.functional.mse_loss(target, values)
                            self.policy.critic.optimizer.zero_grad()
                            critic_loss.backward()
                            # th.nn.utils.clip_grad_value_(self.policy.critic.parameters(), clip_value=1)
                            self.policy.critic.optimizer.step()

                    polyak_update(params=self.policy.critic.parameters(), target_params=self.policy.critic_target.parameters(), tau=self.tau)
                    polyak_update(params=self.critic_batch_norm_stats, target_params=self.critic_batch_norm_stats_target, tau=1.)
                    polyak_update(params=self.policy.actor.parameters(), target_params=self.policy.actor_target.parameters(), tau=self.tau)
                    polyak_update(params=self.actor_batch_norm_stats, target_params=self.actor_batch_norm_stats_target, tau=1.)

                    # evaluate
                    if pbar.n - previous_step >= self._dump_step:
                        self.policy.eval()
                        with th.no_grad():
                            eval_info_id_list = [i for i in range(self.num_envs)]
                            self.eval_env.reset_by_id()
                            obs = self.eval_env.get_observation()
                            while True:
                                actions = self.policy.actor_target.get_action(obs)
                                clipped_actions = th.clip(
                                    actions, th.as_tensor(self.action_space.low, device=self.device), th.as_tensor(self.action_space.high, device=self.device)
                                )
                                obs, reward, done, info = self.eval_env.step(clipped_actions)
                                for index in reversed(eval_info_id_list):
                                    if done[index]:
                                        eval_info_id_list.remove(index)
                                        eq_rewards_buffer.append(info[index]["episode"]["r"])
                                        eq_len_buffer.append(info[index]["episode"]["l"])
                                        eq_success_buffer.append(info[index]["is_success"])
                                if done.all():
                                    break
                        self.policy.train()

                    if pbar.n - previous_step >= self._dump_step and len(eq_rewards_buffer) > 0:
                        self.policy_noise = (self.init_policy_noise * th.clamp(th.as_tensor(process_factor), 0.2, 1)).to(self.device)
                        self._logger.record("rollout/ep_rew_mean", sum(eq_rewards_buffer) / len(eq_rewards_buffer))
                        self._logger.record("rollout/ep_len_mean", sum(eq_len_buffer) / len(eq_len_buffer))
                        self._logger.record("rollout/success_rate", sum(eq_success_buffer) / len(eq_success_buffer))
                        self._logger.record("train/actor_loss", actor_loss.item())
                        self._logger.record("train/critic_loss", critic_loss.item() if isinstance(critic_loss, th.Tensor) else critic_loss)
                        self._logger.record("train/horizon_mean", active_steps.mean().item())
                        self._logger.dump(current_step)
                    pbar.update((inner_step + 1) * self.num_envs)

        except KeyboardInterrupt:
            pass

        return self.policy

    def save(self, path: Optional[str] = None):
        if path is None:
            path = self.policy_save_path
        th.save(self.policy, path + ".pth")
        print(f"Model saved at {path}")

    def predict(self, obs):
        self.policy.eval()
        obs = {key: th.as_tensor(value) for key, value in obs.items()}
        action = self.policy.predict(obs)
        clipped_actions = th.clip(
            action, th.as_tensor(self.action_space.low, device=self.device), th.as_tensor(self.action_space.high, device=self.device)
        )
        with th.no_grad():
            return clipped_actions

    # @staticmethod
    def load(self, path: Optional[str]):
        path += ".pth" if not path.endswith(".pth") else path
        self.policy = th.load(path).to(self.policy.device)
        return self

    @property
    def logger(self):
        return self._logger


TemporalDiffer = TemporalDifferBase
