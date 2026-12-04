"""Tabular Q-learning agent used after the environment is calibrated."""

import random
import math


class TabularQLearner:
    def __init__(self, action_count, seed, learning_rate=0.1,
                 discount_factor=0.95, epsilon=1.0):
        self.action_count = action_count
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.q_values = {}
        self.action_visits = {}

    def _state_values(self, state):
        if state not in self.q_values:
            self.q_values[state] = [0.0] * self.action_count

        return self.q_values[state]

    def _valid_actions(self, valid_actions=None):
        if valid_actions is None:
            return list(range(self.action_count))
        if len(valid_actions) != self.action_count:
            raise ValueError("Action mask length must equal action_count")
        actions = [index for index, valid in enumerate(valid_actions) if valid]
        if not actions:
            raise ValueError("At least one action must be valid")
        return actions

    def select_action(self, state, greedy=False, valid_actions=None):
        actions = self._valid_actions(valid_actions)
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.choice(actions)
        values = self.q_values.get(state, [0.0] * self.action_count)
        best_action = actions[0]

        # Keeping the first maximum makes greedy tie-breaking deterministic.
        for action in actions[1:]:
            if values[action] > values[best_action]:
                best_action = action

        return best_action

    def update(self, state, action, reward, next_state, terminal, next_valid_actions=None):
        values = self._state_values(state)
        state_action = (state, action)
        visits = self.action_visits.get(state_action, 0) + 1
        self.action_visits[state_action] = visits
        learning_rate = self.learning_rate / math.sqrt(visits)

        if terminal:
            # Terminal transitions have no future value to bootstrap from.
            target = reward
        else:
            valid_actions = self._valid_actions(next_valid_actions)
            next_values = self._state_values(next_state)
            target = reward + self.discount_factor * max(next_values[index] for index in valid_actions)

        values[action] += learning_rate * (target - values[action])

    def decay_epsilon(self, decay_rate, minimum):
        self.epsilon = max(minimum, self.epsilon * decay_rate)
