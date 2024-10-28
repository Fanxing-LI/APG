import io
import pathlib

from typing import Type, Optional, Dict, ClassVar, Any, Union, List, Iterable, Tuple

import os, sys
from gymnasium import spaces
import numpy as np
import torch as th
from stable_baselines3.common.buffers import BaseBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm, SelfOnPolicyAlgorithm

from stable_baselines3.common.vec_env import VecEnv, VecNormalize

from VisFly.utils.policies.td_policies import BasePolicy, MultiInputPolicy
from stable_baselines3.common.type_aliases import Schedule, MaybeCallback, TrainFreq, TrainFrequencyUnit, RolloutReturn, GymEnv, RolloutBufferSamples
from tqdm import tqdm
from stable_baselines3.common.utils import polyak_update, get_parameters_by_name, safe_mean, obs_as_tensor
from torch.nn import functional as F

from VisFly.utils.test.debug import get_network_statistics
from copy import deepcopy
from VisFly.utils.common import set_seed, DataBuffer3, eq_rollout_buffer, DataBuffer2
from stable_baselines3.sac.sac import SAC, SelfSAC
from common import FullDictReplayBuffer, DictReplayBuffer

is_BP_value = True
is_r_value = True
is_SAC_train_actor = False


class RolloutBuffer(BaseBuffer):
    """
    Rollout buffer used in on-policy algorithms like A2C/PPO.
    It corresponds to ``buffer_size`` transitions collected
    using the current policy.
    This experience will be discarded after the policy update.
    In order to use PPO objective, we also store the current value of each state
    and the log probability of each taken action.

    The term rollout here refers to the model-free notion and should not
    be used with the concept of rollout used in model-based RL or planning.
    Hence, it is only involved in policy and value function training but not action selection.

    :param buffer_size: Max number of element in the buffer
    :param observation_space: Observation space
    :param action_space: Action space
    :param device: PyTorch device
    :param gae_lambda: Factor for trade-off of bias vs variance for Generalized Advantage Estimator
        Equivalent to classic advantage when set to 1.
    :param gamma: Discount factor
    :param n_envs: Number of parallel environments
    """

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    episode_starts: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    pre_done: np.ndarray

    def __init__(
            self,
            buffer_size: int,
            observation_space: spaces.Space,
            action_space: spaces.Space,
            device: Union[th.device, str] = "auto",
            gae_lambda: float = 1,
            gamma: float = 0.99,
            n_envs: int = 1,
    ):
        super().__init__(
            buffer_size, observation_space, action_space, device, n_envs=n_envs
        )
        self.gae_lambda = gae_lambda
        self.gamma = gamma
        self.generator_ready = False
        self.reset()

    def reset(self) -> None:
        self.observations = np.zeros(
            (self.buffer_size, self.n_envs, *self.obs_shape), dtype=np.float32
        )
        self.actions = np.zeros(
            (self.buffer_size, self.n_envs, self.action_dim), dtype=np.float32
        )
        self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.returns = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.episode_starts = np.zeros(
            (self.buffer_size, self.n_envs), dtype=np.float32
        )
        self.values = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.log_probs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.advantages = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.pre_done = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.generator_ready = False
        super().reset()

    def compute_returns_and_advantage(
            self, last_values: th.Tensor, dones: np.ndarray
    ) -> None:
        """
        Post-processing step: compute the lambda-return (TD(lambda) estimate)
        and GAE(lambda) advantage.

        Uses Generalized Advantage Estimation (https://arxiv.org/abs/1506.02438)
        to compute the advantage. To obtain Monte-Carlo advantage estimate (A(s) = R - V(S))
        where R is the sum of discounted reward with value bootstrap
        (because we don't always have full episode), set ``gae_lambda=1.0`` during initialization.

        The TD(lambda) estimator has also two special cases:
        - TD(1) is Monte-Carlo estimate (sum of discounted rewards)
        - TD(0) is one-step estimate with bootstrapping (r_t + gamma * v(s_{t+1}))

        For more information, see discussion in https://github.com/DLR-RM/stable-baselines3/pull/375.

        :param last_values: state value estimation for the last step (one for each env)
        :param dones: if the last step was a terminal step (one bool for each env).
        """
        # Convert to numpy
        last_values = last_values.clone().cpu().numpy().flatten()

        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones
                next_values = last_values
            else:
                # debug here why step + 1 i think its step -1
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.values[step + 1]
            delta = (
                    self.rewards[step]
                    + self.gamma * next_values * next_non_terminal
                    - self.values[step]
            )
            last_gae_lam = (
                    delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            )
            self.advantages[step] = last_gae_lam
        # TD(lambda) estimator, see Github PR #375 or "Telescoping in TD(lambda)"
        # in David Silver Lecture 4: https://www.youtube.com/watch?v=PnHCvfgC_ZA
        self.returns = self.advantages + self.values

    def add(
            self,
            obs: np.ndarray,
            action: np.ndarray,
            reward: np.ndarray,
            episode_start: np.ndarray,
            value: th.Tensor,
            log_prob: th.Tensor,
    ) -> None:
        """
        :param obs: Observation
        :param action: Action
        :param reward:
        :param episode_start: Start of episode signal.
        :param value: estimated value of the current state
            following the current policy.
        :param log_prob: log probability of the action
            following the current policy.
        """
        if len(log_prob.shape) == 0:
            # Reshape 0-d tensor to avoid error
            log_prob = log_prob.reshape(-1, 1)

        # Reshape needed when using multiple envs with discrete observations
        # as numpy cannot broadcast (n_discrete,) to (n_discrete, 1)
        if isinstance(self.observation_space, spaces.Discrete):
            obs = obs.reshape((self.n_envs, *self.obs_shape))

        # Reshape to handle multi-dim and discrete action spaces, see GH #970 #1392
        action = action.reshape((self.n_envs, self.action_dim))

        self.observations[self.pos] = np.array(obs)
        self.actions[self.pos] = np.array(action)
        self.rewards[self.pos] = np.array(reward)
        self.episode_starts[self.pos] = np.array(episode_start)
        self.values[self.pos] = value.clone().cpu().numpy().flatten()
        self.log_probs[self.pos] = log_prob.clone().cpu().numpy()
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True

    def get(
            self, batch_size: Optional[int] = None
    ) -> Generator[RolloutBufferSamples, None, None]:
        assert self.full, ""
        indices = np.random.permutation(self.buffer_size * self.n_envs)
        # Prepare the data
        if not self.generator_ready:
            _tensor_names = [
                "observations",
                "actions",
                "values",
                "log_probs",
                "advantages",
                "returns",
            ]

            for tensor in _tensor_names:
                self.__dict__[tensor] = self.swap_and_flatten(self.__dict__[tensor])
            self.generator_ready = True

        # Return everything, don't create minibatches
        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs

        start_idx = 0
        while start_idx < self.buffer_size * self.n_envs:
            yield self._get_samples(indices[start_idx: start_idx + batch_size])
            start_idx += batch_size

    def _get_samples(
            self,
            batch_inds: np.ndarray,
            env: Optional[VecNormalize] = None,
    ) -> RolloutBufferSamples:
        data = (
            self.observations[batch_inds],
            self.actions[batch_inds],
            self.values[batch_inds].flatten(),
            self.log_probs[batch_inds].flatten(),
            self.advantages[batch_inds].flatten(),
            self.returns[batch_inds].flatten(),
        )
        return RolloutBufferSamples(*tuple(map(self.to_torch, data)))

class ADR(OnPolicyAlgorithm):
    policy_aliases: ClassVar[Dict[str, Type[BasePolicy]]] = {
        "MultiInputPolicy": MultiInputPolicy,
    }
    observation_space: spaces.Space
    action_space: spaces.Space
    num_envs: int
    lr_schedule: Schedule

    def __init__(
            self,
            env,
            policy: Union[Type, str],
            env_class: Type[VecEnv] = None,
            env_kwargs: Optional[Dict[str, Any]] = None,
            policy_kwargs: Optional[Dict] = None,
            learning_rate: Union[float, Schedule] = 1e-3,
            commit: Optional[str] = None,
            save_path: Optional[str] = None,
            horizon: float = 1,
            tau: float = 0.005,
            gamma: float = 0.99,
            vf_coef: float = 0.5,
            gae_lambda: float = 0.95,
            lamda: float = 0.99,
            n_epochs: int = 1,
            n_steps: Tuple[int, str] = (100, "step"),
            batch_size: int = 256,
            pre_stop: float = 0.1,
            device: Optional[str] = "auto",
            seed: int = 42,
            ent_coef: Union[str, float] = "auto",
            use_sde: bool = False,
            sde_sample_freq: int = -1,
            stats_window_size: int = 100,
            tensorboard_log: Optional[str] = None,
            max_grad_norm: float = 0.5,
            verbose: int = 1,
            replay_buffer_class: Optional[Type[DictReplayBuffer]] = None,
            replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
            rollout_buffer_class: Optional[Type[RolloutBuffer]] = None,
            rollout_buffer_kwargs: Optional[Dict[str, Any]] = None,
            actor_gradient_steps: Optional[int] = None,
            _init_setup_model: bool = True,

    ):
        root = os.path.dirname(os.path.abspath(sys.argv[0]))
        self.save_path = f"{root}/saved" if save_path is None else save_path
        self.H = horizon
        self.tau = tau
        self.gamma = gamma
        self.lamda = lamda
        self.name = "MTD"
        self.commit = commit

        self.env = env
        self.env_class = env_class
        self.env_kwargs = env_kwargs
        self.num_envs = env.num_envs

        self.learning_rate = learning_rate

        self.ent_coef = ent_coef

        self.pre_stop = pre_stop
        self._seed = seed
        self._set_seed()

        self.actor_gradient_steps = actor_gradient_steps
        self._actor_n_updates = 0

        self.batch_size = batch_size
        self.n_epochs = n_epochs

        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            rollout_buffer_class=rollout_buffer_class,
            rollout_buffer_kwargs=rollout_buffer_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log if tensorboard_log is not None else self.save_path,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            seed=seed,
            device=device,
            _init_setup_model=_init_setup_model,
        )

    def _set_seed(self):
        set_seed(self._seed)

    def _setup_model(self) -> None:
        self._set_seed()
        super()._setup_model()
        self.env.to(self.device)
        self.policy.critic_bp = self.policy.critic

        self._create_save_path()

    def _create_save_path(self):
        index = 1
        path = f"{self.save_path}/{self.name}_{self.commit}_{index}" if self.commit is not None \
            else f"{self.save_path}/{self.name}_{index}"
        while os.path.exists(path):
            index += 1
            path = f"{self.save_path}/{self.name}_{self.commit}_{index}" if self.commit is not None \
                else f"{self.save_path}/{self.name}_{index}"
        self.policy_save_path = path

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
    ) -> bool:
        """
        Collect experiences using the current policy and fill a ``RolloutBuffer``.
        The term rollout here refers to the model-free notion and should not
        be used with the concept of rollout used in model-based RL or planning.

        :param env: The training environment
        :param callback: Callback that will be called at each step
            (and at the beginning and end of the rollout)
        :param rollout_buffer: Buffer to fill with rollouts
        :param n_rollout_steps: Number of experiences to collect per environment
        :return: True if function returned with at least `n_rollout_steps`
            collected, False if callback terminated rollout prematurely.
        """
        assert self._last_obs is not None, "No previous observation was provided"
        # Switch to eval mode (this affects batch norm / dropout)
        n_steps = 0
        rollout_buffer.reset()
        # Sample new weights for the state dependent exploration
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()

        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                # Sample a new noise matrix
                self.policy.reset_noise(env.num_envs)

                # Convert to pytorch tensor or to TensorDict
            obs_tensor = obs_as_tensor(self._last_obs, self.device)
            actions, values, log_probs = self.policy(obs_tensor)
            actions = actions.cpu().numpy()

            # Rescale and perform action
            clipped_actions = actions

            if isinstance(self.action_space, spaces.Box):
                if self.policy.squash_output:
                    # Unscale the actions to match env bounds
                    # if they were previously squashed (scaled in [-1, 1])
                    clipped_actions = self.policy.unscale_action(clipped_actions)
                else:
                    # Otherwise, clip the actions to avoid out of bound error
                    # as we are sampling from an unbounded Gaussian distribution
                    clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)

            new_obs, rewards, dones, infos = env.step(clipped_actions)

            self.num_timesteps += env.num_envs

            # Give access to local variables
            callback.update_locals(locals())
            if not callback.on_step():
                return False

            self._update_info_buffer(infos)
            n_steps += 1

            # Handle timeout by bootstraping with value function
            # see GitHub issue #633
            for idx, done in enumerate(dones):
                if (
                    done
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]  # type: ignore[arg-type]
                    rewards[idx] += self.gamma * terminal_value

            rollout_buffer.add(
                self._last_obs,  # type: ignore[arg-type]
                actions,
                rewards,
                self._last_episode_starts,  # type: ignore[arg-type]
                values,
                log_probs,
            )
            self._last_obs = new_obs  # type: ignore[assignment]
            self._last_episode_starts = dones

        with th.no_grad():
            # Compute value for the last timestep
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))  # type: ignore[arg-type]

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)

        callback.update_locals(locals())

        callback.on_rollout_end()

        return True

    def learn(
        self: SelfOnPolicyAlgorithm,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "OnPolicyAlgorithm",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> SelfOnPolicyAlgorithm:
        iteration = 0

        total_timesteps, callback = self._setup_learn(
            total_timesteps,
            callback,
            reset_num_timesteps,
            tb_log_name if self.commit is None else tb_log_name + f"_{self.commit}",
            progress_bar,
        )

        callback.on_training_start(locals(), globals())

        assert self.env is not None

        while self.num_timesteps < total_timesteps:
            continue_training = self.collect_rollouts(self.env, callback, self.rollout_buffer, n_rollout_steps=self.n_steps)

            if not continue_training:
                break

            iteration += 1
            self._update_current_progress_remaining(self.num_timesteps, total_timesteps)

            # Display training infos
            if log_interval is not None and iteration % log_interval == 0:
                assert self.ep_info_buffer is not None
                time_elapsed = max((time.time_ns() - self.start_time) / 1e9, sys.float_info.epsilon)
                fps = int((self.num_timesteps - self._num_timesteps_at_start) / time_elapsed)
                self.logger.record("time/iterations", iteration, exclude="tensorboard")
                if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0:
                    self.logger.record("rollout/ep_rew_mean", safe_mean([ep_info["r"] for ep_info in self.ep_info_buffer]))
                    self.logger.record("rollout/ep_len_mean", safe_mean([ep_info["l"] for ep_info in self.ep_info_buffer]))
                self.logger.record("time/fps", fps)
                self.logger.record("time/time_elapsed", int(time_elapsed), exclude="tensorboard")
                self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
                self.logger.dump(step=self.num_timesteps)

            self.train()

        callback.on_training_end()

        return self

    def train(self, gradient_steps: int, batch_size: int = 64, actor_gradient_steps=None) -> None:
        actor_gradient_steps = gradient_steps if actor_gradient_steps is None else actor_gradient_steps
        self.policy.set_training_mode(True)

        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        # Update learning rate according to lr schedule
        self._update_learning_rate(optimizers)

        critic_losses, actor_losses, ent_coef_losses, ent_coefs = [], [], [], []
        for i in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size=batch_size)  # debug

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob, h = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                # Important: detach the variable from the graph
                # so we don't change it with other losses
                # see https://github.com/rail-berkeley/softlearning/issues/60
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            # Optimize entropy coefficient, also called
            # entropy temperature or alpha in the paper
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                # target = returns - self.gamma * (~done) * ent_coef * next_log_prob
                next_actions, next_log_prob, h = self.actor.action_log_prob(replay_data.next_observations)
                # Compute the next Q values: min over all critics targets
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                # add entropy term
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                # td error + entropy term
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

            # Get current Q-values estimates for each critic network
            # using action from the replay buffer
            current_q_values = self.critic(replay_data.observations, replay_data.actions)

            # Compute critic loss
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)  # for type checker
            critic_losses.append(critic_loss.item())  # type: ignore[union-attr]

            # Optimize the critic
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            th.nn.utils.clip_grad_value_(self.policy.critic.parameters(), clip_value=5)
            self.critic.optimizer.step()

            polyak_update(params=self.policy.critic.parameters(), target_params=self.policy.critic_target.parameters(), tau=self.tau)
            polyak_update(params=self.batch_norm_stats, target_params=self.batch_norm_stats_target, tau=1.)

        for j in range(actor_gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size=self.num_envs)
            self.train_actor(replay_data=replay_data, ent_coef=ent_coef)

        self._actor_n_updates += actor_gradient_steps
        self._n_updates += gradient_steps

        self.logger.record("train/actor_n_updates", self._actor_n_updates)
        self.logger.record("train/n_updates", self._n_updates)
        self.logger.record("train/ent_coef", safe_mean(ent_coefs))
        self.logger.record("train/critic_loss", safe_mean(critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", safe_mean(ent_coef_losses))

    # def _store_transition(
    #         self,
    #         replay_buffer: FullDictReplayBuffer,
    #         buffer_action: np.ndarray,
    #         new_obs: Union[np.ndarray, Dict[str, np.ndarray]],
    #         reward: np.ndarray,
    #         dones: np.ndarray,
    #         infos: List[Dict[str, Any]],
    #         states: np.ndarray,
    # ) -> None:
    #     """
    #     Store transition in the replay buffer.
    #     We store the normalized action and the unnormalized observation.
    #     It also handles terminal observations (because VecEnv resets automatically).
    # 
    #     :param replay_buffer: Replay buffer object where to store the transition.
    #     :param buffer_action: normalized action
    #     :param new_obs: next observation in the current episode
    #         or first observation of the episode (when dones is True)
    #     :param reward: reward for the current transition
    #     :param dones: Termination signal
    #     :param infos: List of additional information about the transition.
    #         It may contain the terminal observations and information about timeout.
    #     """
    #     # Store only the unnormalized version
    #     if self._vec_normalize_env is not None:
    #         new_obs_ = self._vec_normalize_env.get_original_obs()
    #         reward_ = self._vec_normalize_env.get_original_reward()
    #     else:
    #         # Avoid changing the original ones
    #         self._last_original_obs, new_obs_, reward_ = self._last_obs, new_obs, reward
    # 
    #     # Avoid modification by reference
    #     next_obs = deepcopy(new_obs_)
    #     # As the VecEnv resets automatically, new_obs is already the
    #     # first observation of the next episode
    #     for i, done in enumerate(dones):
    #         if done and infos[i].get("terminal_observation") is not None:
    #             if isinstance(next_obs, dict):
    #                 next_obs_ = infos[i]["terminal_observation"]
    #                 # VecNormalize normalizes the terminal observation
    #                 if self._vec_normalize_env is not None:
    #                     next_obs_ = self._vec_normalize_env.unnormalize_obs(next_obs_)
    #                 # Replace next obs for the correct envs
    #                 for key in next_obs.keys():
    #                     next_obs[key][i] = next_obs_[key]
    #             else:
    #                 next_obs[i] = infos[i]["terminal_observation"]
    #                 # VecNormalize normalizes the terminal observation
    #                 if self._vec_normalize_env is not None:
    #                     next_obs[i] = self._vec_normalize_env.unnormalize_obs(next_obs[i, :])
    # 
    #     replay_buffer.add(
    #         self._last_original_obs,  # type: ignore[arg-type]
    #         next_obs,  # type: ignore[arg-type]
    #         buffer_action,
    #         reward_,
    #         dones,
    #         infos,
    #         states
    #     )
    # 
    #     self._last_obs = new_obs
    #     # Save the unnormalized observation
    #     if self._vec_normalize_env is not None:
    #         self._last_original_obs = new_obs_

    # def collect_rollouts(
    #         self,
    #         env: VecEnv,
    #         callback: BaseCallback,
    #         train_freq: TrainFreq,
    #         replay_buffer: FullDictReplayBuffer,
    #         action_noise: Optional[ActionNoise] = None,
    #         learning_starts: int = 0,
    #         log_interval: Optional[int] = None,
    # ) -> RolloutReturn:
    #     """
    #     Collect experiences and store them into a ``ReplayBuffer``.
    #
    #     :param env: The training environment
    #     :param callback: Callback that will be called at each step
    #         (and at the beginning and end of the rollout)
    #     :param train_freq: How much experience to collect
    #         by doing rollouts of current policy.
    #         Either ``TrainFreq(<n>, TrainFrequencyUnit.STEP)``
    #         or ``TrainFreq(<n>, TrainFrequencyUnit.EPISODE)``
    #         with ``<n>`` being an integer greater than 0.
    #     :param action_noise: Action noise that will be used for exploration
    #         Required for deterministic policy (e.g. TD3). This can also be used
    #         in addition to the stochastic policy for SAC.
    #     :param learning_starts: Number of steps before learning for the warm-up phase.
    #     :param replay_buffer:
    #     :param log_interval: Log data every ``log_interval`` episodes
    #     :return:
    #     """
    #     # Switch to eval mode (this affects batch norm / dropout)
    #     self.policy.set_training_mode(False)
    #
    #     num_collected_steps, num_collected_episodes = 0, 0
    #
    #     assert isinstance(env, VecEnv), "You must pass a VecEnv"
    #     assert train_freq.frequency > 0, "Should at least collect one step or episode."
    #
    #     if env.num_envs > 1:
    #         assert train_freq.unit == TrainFrequencyUnit.STEP, "You must use only one env when doing episodic training."
    #
    #     if self.use_sde:
    #         self.actor.reset_noise(env.num_envs)
    #
    #     callback.on_rollout_start()
    #     continue_training = True
    #     while should_collect_more_steps(train_freq, num_collected_steps, num_collected_episodes):
    #         if self.use_sde and self.sde_sample_freq > 0 and num_collected_steps % self.sde_sample_freq == 0:
    #             # Sample a new noise matrix
    #             self.actor.reset_noise(env.num_envs)
    #
    #         # Select action randomly or according to policy
    #         actions, buffer_actions = self._sample_action(learning_starts, action_noise, env.num_envs)
    #
    #         # Rescale and perform action
    #         states = env.full_state.clone().detach()
    #         new_obs, rewards, dones, infos = env.step(actions)
    #
    #         self.num_timesteps += env.num_envs
    #         num_collected_steps += 1
    #
    #         # Give access to local variables
    #         callback.update_locals(locals())
    #         # Only stop training if return value is False, not when it is None.
    #         if not callback.on_step():
    #             return RolloutReturn(num_collected_steps * env.num_envs, num_collected_episodes, continue_training=False)
    #
    #         # Retrieve reward and episode length if using Monitor wrapper
    #         self._update_info_buffer(infos, dones)
    #
    #         # Store data in replay buffer (normalized action and unnormalized observation)
    #         self._store_transition(replay_buffer, buffer_actions, new_obs, rewards, dones, infos, states)  # type: ignore[arg-type]
    #
    #         self._update_current_progress_remaining(self.num_timesteps, self._total_timesteps)
    #
    #         # For DQN, check if the target network should be updated
    #         # and update the exploration schedule
    #         # For SAC/TD3, the update is dones as the same time as the gradient update
    #         # see https://github.com/hill-a/stable-baselines/issues/900
    #         self._on_step()
    #
    #         for idx, done in enumerate(dones):
    #             if done:
    #                 # Update stats
    #                 num_collected_episodes += 1
    #                 self._episode_num += 1
    #
    #                 if action_noise is not None:
    #                     kwargs = dict(indices=[idx]) if env.num_envs > 1 else {}
    #                     action_noise.reset(**kwargs)
    #
    #                 # Log training infos
    #                 if log_interval is not None and self._episode_num % log_interval == 0:
    #                     self._dump_logs()
    #     callback.on_rollout_end()
    #
    #     return RolloutReturn(num_collected_steps * env.num_envs, num_collected_episodes, continue_training)
    #
    # def save(
    #         self,
    #         path: Union[str, pathlib.Path, io.BufferedIOBase] = None,
    #         exclude: Optional[Iterable[str]] = None,
    #         include: Optional[Iterable[str]] = None,
    # ) -> None:
    #     path = self.save_path if path is None else path
    #     super().save(
    #         path,
    #         exclude=exclude,
    #         include=include,
    #     )
    #
    # def _sample_action(
    #         self,
    #         learning_starts: int,
    #         action_noise: Optional[ActionNoise] = None,
    #         n_envs: int = 1,
    # ) -> Tuple[np.ndarray, np.ndarray]:
    #     """
    #     Sample an action according to the exploration policy.
    #     This is either done by sampling the probability distribution of the policy,
    #     or sampling a random action (from a uniform distribution over the action space)
    #     or by adding noise to the deterministic output.
    #
    #     :param action_noise: Action noise that will be used for exploration
    #         Required for deterministic policy (e.g. TD3). This can also be used
    #         in addition to the stochastic policy for SAC.
    #     :param learning_starts: Number of steps before learning for the warm-up phase.
    #     :param n_envs:
    #     :return: action to take in the environment
    #         and scaled action that will be stored in the replay buffer.
    #         The two differs when the action space is not normalized (bounds are not [-1, 1]).
    #     """
    #     # Select action randomly or according to policy
    #     if self.num_timesteps < learning_starts and not (self.use_sde and self.use_sde_at_warmup):
    #         # Warmup phase
    #         unscaled_action = np.array([self.action_space.sample() for _ in range(n_envs)])
    #     else:
    #         # Note: when using continuous actions,
    #         # we assume that the policy uses tanh to scale the action
    #         # We use non-deterministic action in the case of SAC, for TD3, it does not matter
    #         assert self._last_obs is not None, "self._last_obs was not set"
    #         unscaled_action, _ = self.predict(self._last_obs, deterministic=False)
    #         # unscaled_action, _, h = self.predict(self._last_obs, deterministic=False)
    #         # self.env.latent = h
    #
    #     # Rescale the action from [low, high] to [-1, 1]
    #     if isinstance(self.action_space, spaces.Box):
    #         scaled_action = self.policy.scale_action(unscaled_action)
    #
    #         # Add noise to the action (improve exploration)
    #         if action_noise is not None:
    #             scaled_action = np.clip(scaled_action + action_noise(), -1, 1)
    #
    #         # We store the scaled action in the buffer
    #         buffer_action = scaled_action
    #         action = self.policy.unscale_action(scaled_action)
    #     else:
    #         # Discrete case, no need to normalize or clip
    #         buffer_action = unscaled_action
    #         action = buffer_action
    #     return action, buffer_action
    #

    def save(
            self,
            path: Union[str, pathlib.Path, io.BufferedIOBase] = None,
            exclude: Optional[Iterable[str]] = None,
            include: Optional[Iterable[str]] = None,
    ) -> None:
        print(f"Model has been saved as {self.policy_save_path}")
        super().save(
            path if path is not None else self.policy_save_path,
            exclude=exclude,
            include=include,
        )
