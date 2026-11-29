"""Compact discrete observation encoding shared by Study 3 v2 learners."""

from study_3_pollutant_dynamics.legacy.rl_formulation import _value_bin
from study_3_pollutant_dynamics.economics.sector_economics import SECTORS


MITIGATION_ACTIONS_V2 = ("mitigate_prevention", "mitigate_cleanup", "mitigate_containment", "mitigate_balanced")
ACTION_NAMES_V2 = (
    "maintain", *("develop_" + sector for sector in SECTORS), *MITIGATION_ACTIONS_V2,
    "prepare_small", "prepare_large",
    *("assist_" + region + "_" + tier
      for region in ("Northeast", "Midwest", "South", "West") for tier in ("small", "large")),
)


STATE_BIN_EDGES_V2 = {
    "EDI": (60, 70, 80, 90, 95, 98),
    "currency": (100, 300, 600, 1200, 2400),
    "PM2.5_ug_m3": (5, 9, 15, 35, 70),
    "CO2_ppm": (350, 420, 560, 840, 1680),
    "Nitrate-N_mg_L": (1, 3, 10, 30, 60),
    "Lead_total_mg_kg": (18.1, 44.5, 200, 600, 1200),
    "Lead_mobile_kg": (0.005, 0.02),
    "year": (10, 20, 30),
    "regional_risk": (0.2, 0.4, 0.6, 0.75, 0.9),
    "global_risk": (0.2, 0.4, 0.6, 0.75, 0.9),
    "collapse_countdown": (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 8.5),
    "permanent_damage": (0.5, 1.5, 2.5, 4.5, 7.5),
    "DPI": (20, 40, 60, 80),
    "dominant_sector_index": (0.5, 1.5, 2.5, 3.5),
    "sector_diversity": (0.2, 0.4, 0.6, 0.8),
    "recovery_years_remaining": (0.5, 1.5, 2.5, 3.5),
    "active": (0.5,),
    "peer_active_mask": (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5),
}


def encode_observation_v2(observation, bin_edges=None):
    """Encode the same ordered features for tabular, DQN, and PPO policies."""
    if bin_edges is None:
        bin_edges = STATE_BIN_EDGES_V2
    missing = set(bin_edges) - set(observation)
    if missing:
        raise ValueError("Observation is missing v2 features: " + ", ".join(sorted(missing)))
    return tuple(_value_bin(observation[name], boundaries) for name, boundaries in bin_edges.items())


def normalize_discrete_state(discrete_state, bin_edges=None):
    if bin_edges is None:
        bin_edges = STATE_BIN_EDGES_V2
    if len(discrete_state) != len(bin_edges):
        raise ValueError("Encoded state length does not match v2 feature schema")
    return tuple(value / max(1, len(boundaries))
                 for value, boundaries in zip(discrete_state, bin_edges.values()))


def encode_dqn_observation_v2(observation, bin_edges=None):
    """Return scaled continuous features for IDQN; IQL uses the discretized encoder."""
    if bin_edges is None:
        bin_edges = STATE_BIN_EDGES_V2
    missing = set(bin_edges) - set(observation)
    if missing:
        raise ValueError("Observation is missing v2 features: " + ", ".join(sorted(missing)))
    values = []
    for name, boundaries in bin_edges.items():
        scale = max(1.0, float(boundaries[-1]))
        value = float(observation[name]) / scale
        values.append(min(2.0, max(0.0, value)))
    return tuple(values)


def make_state_encoder_v2(bin_edges=None):
    def state_encoder(observation):
        return encode_observation_v2(observation, bin_edges)
    return state_encoder


def decode_actions_v2(action_indices):
    actions = []
    for index in action_indices:
        if type(index) is not int or not 0 <= index < len(ACTION_NAMES_V2):
            raise ValueError("Action index is outside the Study 3 v2 action space")
        actions.append(ACTION_NAMES_V2[index])
    return actions


def make_reward_function_v2(reward_mode, pollution_weight=1.0, mixed_local_weight=0.7,
                            regional_collapse_penalty=10.0, global_collapse_penalty=20.0):
    """Create a transparent candidate reward; coefficients remain provisional.

    The returned function exposes local, global, and mixed credit assignment.
    The default coefficient values are executable candidates, not selected or
    calibrated reward coefficients.
    """
    if reward_mode not in ("local", "global", "mixed"):
        raise ValueError("Unknown Study 3 v2 reward mode: " + str(reward_mode))
    coefficients = (pollution_weight, mixed_local_weight,
                    regional_collapse_penalty, global_collapse_penalty)
    if any(not isinstance(value, (int, float)) or value < 0 for value in coefficients):
        raise ValueError("Reward weights and collapse penalties must be nonnegative")
    if mixed_local_weight > 1:
        raise ValueError("mixed_local_weight must be in [0, 1]")

    def reward_function(observations, actions, info, next_observations):
        local = []
        newly_collapsed = [
            bool(info["regional_collapse"][index]["collapsed"])
            and bool(observations[index]["active"])
            for index in range(len(observations))
        ]
        for index, (previous, current) in enumerate(zip(observations, next_observations)):
            development = current["EDI"] - previous["EDI"]
            risk_change = current["regional_risk"] - previous["regional_risk"]
            collapse_cost = regional_collapse_penalty if newly_collapsed[index] else 0.0
            local.append(development - pollution_weight * risk_change - collapse_cost)
        global_change = next_observations[0]["global_risk"] - observations[0]["global_risk"]
        if info["global_collapse"]["collapsed"]:
            local = [value - global_collapse_penalty for value in local]
        global_reward = sum(local) / len(local) - pollution_weight * global_change
        if reward_mode == "local":
            return local
        if reward_mode == "global":
            return [global_reward] * len(local)
        return [mixed_local_weight * value + (1 - mixed_local_weight) * global_reward for value in local]

    return reward_function

