"""Discrete MAPPO with decentralized actors and a centralized critic.

Each actor consumes only its region's numerical observation and action mask.
The shared centralized critic consumes the concatenated observations for all
regions and estimates one value per agent during training.
"""
from __future__ import annotations

import random


class MAPPOAgent:
    def __init__(self, state_size: int, agent_count: int, action_count: int, seed: int,
                 learning_rate: float = 3e-4, discount_factor: float = 0.95,
                 gae_lambda: float = 0.95, clip_ratio: float = 0.2,
                 entropy_coefficient: float = 0.01, value_coefficient: float = 0.5,
                 update_epochs: int = 4, minibatch_size: int = 64, hidden_size: int = 128,
                 critic_state_size: int | None = None):
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("MAPPO requires PyTorch; install the project's rl extra") from error
        self.torch = torch
        self.device = torch.device("cpu")
        self.state_size = state_size
        self.critic_state_size = state_size if critic_state_size is None else critic_state_size
        self.agent_count = agent_count
        self.action_count = action_count
        self.discount_factor = discount_factor
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coefficient = entropy_coefficient
        self.value_coefficient = value_coefficient
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.rng = random.Random(seed)
        torch.manual_seed(seed)

        def actor():
            body = torch.nn.Sequential(torch.nn.Linear(state_size, hidden_size), torch.nn.Tanh(),
                                       torch.nn.Linear(hidden_size, hidden_size), torch.nn.Tanh())
            head = torch.nn.Linear(hidden_size, action_count)
            return torch.nn.ModuleDict({"body": body, "head": head})

        self.actors = torch.nn.ModuleList([actor() for _ in range(agent_count)]).to(self.device)
        self.critic = torch.nn.Sequential(
            torch.nn.Linear(self.critic_state_size * agent_count, hidden_size), torch.nn.Tanh(),
            torch.nn.Linear(hidden_size, hidden_size), torch.nn.Tanh(),
            torch.nn.Linear(hidden_size, agent_count),
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.actors.parameters()) + list(self.critic.parameters()), lr=learning_rate)
        self.rollout: list[dict] = []
        self.training_states = [set() for _ in range(agent_count)]

    def _masked_logits(self, logits, masks):
        torch = self.torch
        masks = torch.as_tensor(masks, dtype=torch.bool, device=self.device)
        if masks.shape[-1] != self.action_count or not torch.all(masks.any(dim=-1)):
            raise ValueError("Each action mask must have configured length and a valid action")
        return logits.masked_fill(~masks, -torch.inf)

    def act(self, observations, action_masks, critic_observations=None):
        """Sample one decentralized action per agent with centralized values."""
        torch = self.torch
        states = [tuple(float(x) for x in observation) for observation in observations]
        separate_critic_observations = critic_observations is not None
        # Actors keep local inputs while the critic may receive the joint state during training.
        critic_states = states if critic_observations is None else [
            tuple(float(x) for x in observation) for observation in critic_observations]
        if len(critic_states) != self.agent_count or any(len(state) != self.critic_state_size for state in critic_states):
            raise ValueError("Central critic observations do not match the configured size")
        for index, state in enumerate(states):
            self.training_states[index].add(state)
        state_tensor = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        joint_state = torch.as_tensor(critic_states, dtype=torch.float32, device=self.device).reshape(1, -1)
        masks = torch.as_tensor(action_masks, dtype=torch.bool, device=self.device)
        with torch.no_grad():
            values = self.critic(joint_state).squeeze(0)
            actions, log_probabilities = [], []
            for index, actor in enumerate(self.actors):
                logits = actor["head"](actor["body"](state_tensor[index:index + 1]))
                logits = self._masked_logits(logits, masks[index])
                distribution = torch.distributions.Categorical(logits=logits)
                action = distribution.sample()
                actions.append(int(action.item()))
                log_probabilities.append(float(distribution.log_prob(action).item()))
        result = (states, actions, log_probabilities, values.cpu().tolist(), masks.cpu().tolist())
        return result + (critic_states,) if separate_critic_observations else result

    def remember(self, states, actions, rewards, log_probabilities, values, masks,
                 active, global_terminal, critic_states=None):
        critic_states = states if critic_states is None else critic_states
        if len(critic_states) != self.agent_count or any(len(state) != self.critic_state_size for state in critic_states):
            raise ValueError("Central critic observations do not match the configured size")
        self.rollout.append({"states": states, "actions": actions, "rewards": list(map(float, rewards)),
            "log_probabilities": log_probabilities, "values": list(map(float, values)),
            "masks": masks, "active": list(map(bool, active)), "critic_states": critic_states,
            "global_terminal": bool(global_terminal)})

    def select_actions(self, observations, action_masks, deterministic=True):
        """Decentralized execution: actor sees local observation only."""
        torch = self.torch
        states = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        masks = torch.as_tensor(action_masks, dtype=torch.bool, device=self.device)
        actions = []
        with torch.no_grad():
            for index, actor in enumerate(self.actors):
                logits = actor["head"](actor["body"](states[index:index + 1]))
                logits = self._masked_logits(logits, masks[index])
                if deterministic:
                    action = torch.argmax(logits, dim=-1)
                else:
                    action = torch.distributions.Categorical(logits=logits).sample()
                actions.append(int(action.item()))
        return actions

    def update(self):
        if not self.rollout:
            return
        torch = self.torch
        rows = self.rollout
        time_steps = len(rows)
        states = torch.tensor([row["states"] for row in rows], dtype=torch.float32, device=self.device)
        joint_states = torch.tensor([row["critic_states"] for row in rows], dtype=torch.float32,
                                    device=self.device).reshape(time_steps, -1)
        actions = torch.tensor([row["actions"] for row in rows], dtype=torch.int64, device=self.device)
        rewards = torch.tensor([row["rewards"] for row in rows], dtype=torch.float32, device=self.device)
        old_log_probabilities = torch.tensor([row["log_probabilities"] for row in rows], dtype=torch.float32, device=self.device)
        old_values = torch.tensor([row["values"] for row in rows], dtype=torch.float32, device=self.device)
        masks = torch.tensor([row["masks"] for row in rows], dtype=torch.bool, device=self.device)
        active = torch.tensor([row["active"] for row in rows], dtype=torch.bool, device=self.device)
        terminal = torch.tensor([row["global_terminal"] for row in rows], dtype=torch.float32, device=self.device)

        advantages = torch.zeros_like(rewards)
        next_advantage = torch.zeros(self.agent_count, dtype=torch.float32, device=self.device)
        next_value = torch.zeros(self.agent_count, dtype=torch.float32, device=self.device)
        for index in range(time_steps - 1, -1, -1):
            # A global terminal flag stops every agent's return from crossing an episode boundary.
            continuation = 1.0 - terminal[index]
            delta = rewards[index] + self.discount_factor * next_value * continuation - old_values[index]
            next_advantage = delta + self.discount_factor * self.gae_lambda * continuation * next_advantage
            advantages[index] = next_advantage
            next_value = old_values[index]
        returns = advantages + old_values
        normalized_advantages = advantages.clone()
        for agent_index in range(self.agent_count):
            valid = active[:, agent_index]
            if valid.sum() > 1:
                values = advantages[valid, agent_index]
                normalized_advantages[valid, agent_index] = (values - values.mean()) / (values.std(unbiased=False) + 1e-8)

        for _ in range(self.update_epochs):
            order = list(range(time_steps))
            self.rng.shuffle(order)
            for start in range(0, time_steps, self.minibatch_size):
                batch = torch.tensor(order[start:start + self.minibatch_size], dtype=torch.int64, device=self.device)
                actor_losses, entropies = [], []
                for agent_index, actor in enumerate(self.actors):
                    logits = actor["head"](actor["body"](states[batch, agent_index]))
                    logits = self._masked_logits(logits, masks[batch, agent_index])
                    distribution = torch.distributions.Categorical(logits=logits)
                    logp = distribution.log_prob(actions[batch, agent_index])
                    ratio = torch.exp(logp - old_log_probabilities[batch, agent_index])
                    adv = normalized_advantages[batch, agent_index]
                    unclipped = ratio * adv
                    clipped = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * adv
                    # Exclude inactive agents from policy and entropy losses for this step.
                    actor_mask = active[batch, agent_index].float()
                    denominator = actor_mask.sum().clamp_min(1.0)
                    actor_losses.append(-(torch.minimum(unclipped, clipped) * actor_mask).sum() / denominator)
                    entropies.append((distribution.entropy() * actor_mask).sum() / denominator)
                predicted_values = self.critic(joint_states[batch])
                value_loss = torch.nn.functional.mse_loss(predicted_values, returns[batch])
                policy_loss = torch.stack(actor_losses).mean()
                entropy = torch.stack(entropies).mean()
                loss = policy_loss + self.value_coefficient * value_loss - self.entropy_coefficient * entropy
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(self.actors.parameters()) + list(self.critic.parameters()), 0.5)
                self.optimizer.step()
        self.rollout.clear()

    def save(self, filename):
        self.torch.save({"actors": self.actors.state_dict(), "critic": self.critic.state_dict(),
                         "training_state_counts": [len(states) for states in self.training_states]}, filename)
