"""Controlled IQL learning diagnostics for the frozen Study 3 v2 environment.

Run from repository root:
  python -u -m study_3_pollutant_dynamics.marl_controlled_learning_experiment --stage deterministic
  python -u -m study_3_pollutant_dynamics.marl_controlled_learning_experiment --stage train

The deterministic stage must pass before the training stage is run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from study_3_pollutant_dynamics.agents import TabularQLearner
from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.rl_formulation_v2 import (
    make_reward_function_v2, make_state_encoder_v2,
)
from study_3_pollutant_dynamics.run_training import _make_environment_v2
from study_3_pollutant_dynamics.train import save_q_table

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "marl_controlled_learning_20261128"
SEEDS = (11, 23, 37)
EVAL_SEEDS = tuple(100000 + seed for seed in SEEDS)
EPISODES = 1000
HORIZON = 40
REWARD_MODE = "mixed"  # Current CLI default and cooperation-oriented blend.
COEFFICIENTS = {
    "pollution_weight": 1.0,
    "mixed_local_weight": 0.7,
    "regional_collapse_penalty": 10.0,
    "global_collapse_penalty": 20.0,
}
PERSISTENCE_WEIGHT = 0.10
ACTION_POLICIES = (
    "maintain", "development_only", "prevention_only", "cleanup_only",
    "balanced_mitigation", "threshold_based",
)

CONDITIONS = {
    "control_gamma_095": {"gamma": 0.95, "reward": "original", "epsilon": "standard"},
    "gamma_098": {"gamma": 0.98, "reward": "original", "epsilon": "standard"},
    "gamma_099": {"gamma": 0.99, "reward": "original", "epsilon": "standard"},
    "risk_level_010": {"gamma": 0.95, "reward": "persistent_risk", "epsilon": "standard"},
    "exploration_extended": {"gamma": 0.95, "reward": "original", "epsilon": "extended"},
}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_env(seed: int):
    _, env = _make_environment_v2(
        "reference",
        {"episode_years": HORIZON, "income_retention_fraction": 0.6,
         "local_pollution_scenario": "reference", "co2_external_condition": "adverse"},
    )
    observations = env.reset(seed)
    return env, observations


def baseline_action(policy: str, observation: dict, mask: tuple[bool, ...]) -> str:
    if policy == "maintain":
        action = "maintain"
    elif policy == "development_only":
        action = "develop_Services"
    elif policy == "prevention_only":
        action = "mitigate_prevention"
    elif policy == "cleanup_only":
        action = "mitigate_cleanup"
    elif policy == "balanced_mitigation":
        action = "mitigate_balanced"
    elif policy == "threshold_based":
        action = "mitigate_balanced" if observation["global_risk"] >= 0.60 else "develop_Services"
    else:
        raise ValueError(policy)
    if not mask[ACTION_NAMES_V2.index(action)]:
        return "maintain"
    return action


def mixed_reward_components(observations, info, next_observations, gamma: float,
                            persistent_risk: bool = False, persistence_weight: float = PERSISTENCE_WEIGHT,
                            horizon: int = HORIZON):
    """Return exact mixed reward and per-agent component vectors.

    The persistent-risk candidate assesses next-state risk each year. At global
    termination it carries that terminal level through the unelapsed fixed
    horizon, discounted relative to the terminal transition, preventing early
    collapse from escaping the remaining risk-exposure charges.
    """
    n = len(observations)
    local_components = {
        "edi_change": [float(nxt["EDI"] - old["EDI"]) for old, nxt in zip(observations, next_observations)],
        "regional_risk_change": [-COEFFICIENTS["pollution_weight"] * float(nxt["regional_risk"] - old["regional_risk"])
                                  for old, nxt in zip(observations, next_observations)],
        "regional_collapse_penalty": [
            -COEFFICIENTS["regional_collapse_penalty"]
            if info["regional_collapse"][i]["collapsed"] and observations[i]["active"] else 0.0
            for i in range(n)],
        "global_collapse_penalty": [
            -COEFFICIENTS["global_collapse_penalty"] if info["global_collapse"]["collapsed"] else 0.0
            for _ in range(n)],
    }
    global_change = -COEFFICIENTS["pollution_weight"] * float(
        next_observations[0]["global_risk"] - observations[0]["global_risk"])
    global_components = {
        key: [sum(values) / n] * n for key, values in local_components.items()
    }
    global_components["global_risk_change"] = [global_change] * n
    local_components["global_risk_change"] = [0.0] * n
    mixed_components = {
        key: [COEFFICIENTS["mixed_local_weight"] * local_components[key][i]
              + (1 - COEFFICIENTS["mixed_local_weight"]) * global_components[key][i]
              for i in range(n)]
        for key in global_components
    }
    if persistent_risk:
        remaining = max(0, horizon - int(next_observations[0]["year"]))
        tail_factor = sum(gamma ** step for step in range(1, remaining + 1)) if info["global_collapse"]["collapsed"] else 0.0
        regional_level = [-persistence_weight * float(nxt["regional_risk"]) for nxt in next_observations]
        global_level = [-persistence_weight * float(next_observations[0]["global_risk"])] * n
        regional_tail = [-persistence_weight * float(nxt["regional_risk"]) * tail_factor
                         for nxt in next_observations]
        global_tail = [-persistence_weight * float(next_observations[0]["global_risk"]) * tail_factor] * n
        mixed_level = [COEFFICIENTS["mixed_local_weight"] * regional_level[i]
                       + (1 - COEFFICIENTS["mixed_local_weight"]) * global_level[i] for i in range(n)]
        mixed_tail = [COEFFICIENTS["mixed_local_weight"] * regional_tail[i]
                      + (1 - COEFFICIENTS["mixed_local_weight"]) * global_tail[i] for i in range(n)]
        mixed_components["persistent_risk_level"] = mixed_level
        mixed_components["terminal_risk_tail"] = mixed_tail
    rewards = [sum(values[i] for values in mixed_components.values()) for i in range(n)]
    baseline = make_reward_function_v2("mixed", **COEFFICIENTS)(observations, [], info, next_observations)
    if not persistent_risk:
        assert all(abs(a - b) < 1e-9 for a, b in zip(rewards, baseline))
    return rewards, mixed_components


def deterministic_episode(policy: str, eval_seed: int):
    env, observations = make_env(eval_seed)
    encoder = make_state_encoder_v2(env.state_bin_edges)
    trace = []
    while True:
        masks = env.get_action_masks()
        actions = [baseline_action(policy, observations[i], masks[i]) for i in range(len(observations))]
        states = [tuple(encoder(obs)) for obs in observations]
        next_observations, terminated, truncated, info = env.step(actions)
        trace.append({"observations": observations, "next_observations": next_observations,
                      "actions": actions, "states": states, "masks": masks, "info": info,
                      "terminated": terminated, "truncated": truncated})
        observations = next_observations
        if terminated or truncated:
            return trace


def deterministic_audit():
    rows = []
    traces = {}
    for seed, eval_seed in zip(SEEDS, EVAL_SEEDS):
        for policy in ACTION_POLICIES:
            trace = deterministic_episode(policy, eval_seed)
            traces[(policy, seed)] = trace
            row = {"policy": policy, "training_seed_pair": seed, "evaluation_seed": eval_seed,
                   "years": len(trace), "global_collapsed": trace[-1]["info"]["global_collapse"]["collapsed"]}
            for gamma in (0.95, 0.98, 0.99):
                totals = []
                for t, item in enumerate(trace):
                    rewards, _ = mixed_reward_components(item["observations"], item["info"], item["next_observations"], gamma)
                    totals.append((gamma ** t) * sum(rewards) / len(rewards))
                row[f"original_discounted_return_gamma_{gamma:.2f}"] = sum(totals)
            totals = []
            level_penalties = []
            for t, item in enumerate(trace):
                rewards, parts = mixed_reward_components(item["observations"], item["info"], item["next_observations"],
                    0.95, persistent_risk=True)
                totals.append((0.95 ** t) * sum(rewards) / len(rewards))
                level_penalties.append((0.95 ** t) * sum(parts["persistent_risk_level"])/len(rewards))
                level_penalties.append((0.95 ** t) * sum(parts["terminal_risk_tail"])/len(rewards))
            row["persistent_risk_discounted_return_gamma_0.95"] = sum(totals)
            row["persistent_risk_level_and_tail_component"] = sum(level_penalties)
            row["final_mean_EDI"] = sum(trace[-1]["info"]["regional_economy"][i]["EDI"] for i in range(4))/4
            rows.append(row)
    # Explicit pre-training check: the feasible threshold policy must outscore
    # development-only under every original gamma and under the candidate reward.
    for gamma in (0.95, 0.98, 0.99):
        column = f"original_discounted_return_gamma_{gamma:.2f}"
        dev = statistics.mean(r[column] for r in rows if r["policy"] == "development_only")
        threshold = statistics.mean(r[column] for r in rows if r["policy"] == "threshold_based")
        assert threshold > dev, (gamma, threshold, dev)
    dev_mod = statistics.mean(r["persistent_risk_discounted_return_gamma_0.95"] for r in rows if r["policy"] == "development_only")
    threshold_mod = statistics.mean(r["persistent_risk_discounted_return_gamma_0.95"] for r in rows if r["policy"] == "threshold_based")
    assert threshold_mod > dev_mod, (threshold_mod, dev_mod)
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / "deterministic_reward_alignment.csv", rows)
    with (RESULTS / "deterministic_state_traces.json").open("w", encoding="utf-8") as handle:
        serial = {}
        for (policy, seed), trace in traces.items():
            serial[f"{policy}_seed{seed}"] = [
                {"states": item["states"], "actions": item["actions"],
                 "observations": item["observations"], "masks": item["masks"]} for item in trace]
        json.dump(serial, handle)
    print("DETERMINISTIC REWARD ALIGNMENT - NO TRAINING", flush=True)
    for policy in ACTION_POLICIES:
        group = [r for r in rows if r["policy"] == policy]
        print(policy, "collapse", sum(r["global_collapsed"] for r in group), "/", len(group),
              "years", round(statistics.mean(r["years"] for r in group), 1),
              "original gamma .95/.98/.99", *[round(statistics.mean(r[f"original_discounted_return_gamma_{g:.2f}"] for r in group), 3)
                                               for g in (0.95, 0.98, 0.99)],
              "modified .95", round(statistics.mean(r["persistent_risk_discounted_return_gamma_0.95"] for r in group), 3),
              flush=True)
    print("Saved", RESULTS / "deterministic_reward_alignment.csv", flush=True)
    return rows, traces


def epsilon_for(condition: str, episode: int) -> float:
    minimum, start = 0.05, 1.0
    if condition != "exploration_extended":
        return max(minimum, start * (minimum / start) ** ((episode - 1) / EPISODES))
    # Retain the standard curve until it reaches 0.5 (episode 232), hold 0.5
    # through episode 500, then decay geometrically to the standard 0.05 floor.
    crossing = math.ceil(math.log(0.5) / math.log(0.05) * EPISODES) + 1
    if episode <= crossing:
        return max(0.5, start * (minimum / start) ** ((episode - 1) / EPISODES))
    if episode <= 500:
        return 0.5
    return 0.5 * (minimum / 0.5) ** ((episode - 500) / (EPISODES - 500))


def select_action_logged(agent, state, valid_mask, epsilon: float):
    valid = [index for index, allowed in enumerate(valid_mask) if allowed]
    if not valid:
        raise RuntimeError("No valid action")
    if agent.rng.random() < epsilon:
        return agent.rng.choice(valid), "exploration"
    values = agent.q_values.get(state, [0.0] * agent.action_count)
    best = valid[0]
    for index in valid[1:]:
        if values[index] > values[best]:
            best = index
    return best, "exploitation"


def train_condition(condition: str, seed: int, traces):
    spec = CONDITIONS[condition]
    gamma = spec["gamma"]
    env, _ = make_env(seed)
    encoder = make_state_encoder_v2(env.state_bin_edges)
    agents = [TabularQLearner(len(ACTION_NAMES_V2), seed * 10 + i, 0.2, gamma, 1.0) for i in range(4)]
    episode_rng = random.Random(seed)
    history = []
    action_counts = Counter()
    block_meta = defaultdict(lambda: {"epsilon_sum": 0.0, "episode_count": 0, "step_count": 0})
    started = time.perf_counter()
    reward_function = make_reward_function_v2("mixed", **COEFFICIENTS)
    for episode in range(1, EPISODES + 1):
        epsilon = epsilon_for(condition, episode)
        for agent in agents:
            agent.epsilon = epsilon
        episode_seed = episode_rng.randrange(1_000_000)
        observations = env.reset(episode_seed)
        episode_component_totals = Counter()
        episode_return = [0.0] * len(agents)
        years = 0
        terminated = truncated = False
        block = ((episode - 1) // 100) * 100 + 1
        while not (terminated or truncated):
            masks = env.get_action_masks()
            states = [tuple(encoder(obs)) for obs in observations]
            chosen_indices = []
            sources = []
            for region, agent in enumerate(agents):
                action_index, source = select_action_logged(agent, states[region], masks[region], epsilon)
                chosen_indices.append(action_index)
                sources.append(source)
                action_counts[(block, region, ACTION_NAMES_V2[action_index], source)] += 1
            actions = [ACTION_NAMES_V2[index] for index in chosen_indices]
            next_observations, terminated, truncated, info = env.step(actions)
            persistent = spec["reward"] == "persistent_risk"
            rewards, components = mixed_reward_components(observations, info, next_observations,
                gamma, persistent_risk=persistent)
            # Regression guard: original reward mode is exactly the current mixed implementation.
            if not persistent:
                assert all(abs(a-b) < 1e-9 for a,b in zip(rewards, reward_function(observations, actions, info, next_observations)))
            finished = terminated or truncated
            next_states = [tuple(encoder(obs)) for obs in next_observations]
            if finished:
                next_masks = [None] * len(agents)
            else:
                next_masks = env.get_action_masks()
            for region, agent in enumerate(agents):
                agent.update(states[region], chosen_indices[region], rewards[region], next_states[region], finished, next_masks[region])
                episode_return[region] += rewards[region]
            for name, values in components.items():
                episode_component_totals[name] += sum(values) / len(values)
            observations = next_observations
            years += 1
        block_meta[block]["epsilon_sum"] += epsilon
        block_meta[block]["episode_count"] += 1
        block_meta[block]["step_count"] += years
        history.append({"condition": condition, "algorithm": "iql", "reward_mode": REWARD_MODE,
            "training_seed": seed, "episode": episode, "episode_seed": episode_seed, "epsilon": epsilon,
            "episode_years": years, "global_collapsed": bool(info["global_collapse"]["collapsed"]),
            "mean_cumulative_reward_per_region": sum(episode_return)/len(agents),
            "mean_economic_component": episode_component_totals["edi_change"],
            "mean_regional_risk_change_component": episode_component_totals["regional_risk_change"],
            "mean_global_risk_change_component": episode_component_totals["global_risk_change"],
            "mean_regional_collapse_penalty": episode_component_totals["regional_collapse_penalty"],
            "mean_global_collapse_penalty": episode_component_totals["global_collapse_penalty"],
            "mean_persistent_risk_level_component": episode_component_totals.get("persistent_risk_level", 0.0),
            "mean_terminal_risk_tail_component": episode_component_totals.get("terminal_risk_tail", 0.0),
            "visited_states": sum(len(agent.q_values) for agent in agents),
            "visited_state_action_pairs": sum(len(agent.action_visits) for agent in agents)})
        if episode % 100 == 0:
            print(condition, "seed", seed, "episode", episode, "epsilon", round(epsilon, 3),
                  "mean reward last100", round(statistics.mean(x["mean_cumulative_reward_per_region"] for x in history[-100:]), 3), flush=True)
    elapsed = time.perf_counter() - started
    model_dir = RESULTS / "models" / condition / f"seed_{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    for region, agent in enumerate(agents):
        save_q_table(agent, str(model_dir / f"region_{region}.json"))
    # Compare the instrumented control run against the already-saved 1,000-episode IQL mixed policy.
    control_diff = None
    if condition == "control_gamma_095":
        control_dir = ROOT / "results" / "marl_reward_extended_1000_20261127" / "models"
        diffs=[]
        for region in range(4):
            old=json.load(open(control_dir/f"iql_mixed_seed{seed}_region{region}.json",encoding="utf-8"))
            new=json.load(open(model_dir/f"region_{region}.json",encoding="utf-8"))
            oldmap={tuple(r["state"]):r for r in old}; newmap={tuple(r["state"]):r for r in new}
            assert set(oldmap)==set(newmap), f"Control state table mismatch seed={seed} region={region}"
            diffs.extend(abs(a-b) for s in oldmap for a,b in zip(oldmap[s]["q_values"],newmap[s]["q_values"]))
            assert all(oldmap[s]["action_visits"]==newmap[s]["action_visits"] for s in oldmap)
        control_diff=max(diffs,default=0.0)
        assert control_diff<1e-9, f"Instrumented control diverged from frozen control seed {seed}: {control_diff}"
    # Greedy evaluation on a held-out seed.
    eval_seed = 100000 + seed
    eval_env, observations = make_env(eval_seed)
    eval_rows=[]; eval_components=Counter(); discounted=0.0; cumulative=0.0; action_eval=Counter()
    trajectory=[]
    for year in range(1,HORIZON+1):
        masks=eval_env.get_action_masks()
        states=[tuple(encoder(obs)) for obs in observations]
        indices=[select_action_logged(agent,states[i],masks[i],0.0)[0] for i,agent in enumerate(agents)]
        actions=[ACTION_NAMES_V2[index] for index in indices]
        next_obs,term,trunc,info=eval_env.step(actions)
        rewards,components=mixed_reward_components(observations,info,next_obs,gamma,persistent_risk=spec["reward"]=="persistent_risk")
        step_reward=sum(rewards)/len(rewards)
        cumulative+=step_reward; discounted+=(gamma**(year-1))*step_reward
        for name,values in components.items():eval_components[name]+=sum(values)/len(values)
        for region,action in enumerate(actions):action_eval[(region,action)]+=1
        for region,econ in enumerate(info["regional_economy"]):
            eval_rows.append({"condition":condition,"algorithm":"iql","reward_mode":REWARD_MODE,
                "training_seed":seed,"evaluation_seed":eval_seed,"year":year,"region":econ["region"],
                "action":econ["action"],"selection_source":"exploitation","EDI":econ["EDI"],
                "currency":econ["currency"],"gross_income":econ["gross_income"],
                "development_spending":econ["development_cost"],"mitigation_spending":econ["investment_cost"],
                "PM2.5_ug_m3":info["stocks"]["PM2.5"][region],"CO2_ppm":info["stocks"]["CO2"],
                "nitrate_mg_N_L":1000*info["stocks"]["Nitrate-N"][region]/eval_env.config.nitrate["water_volume_m3"],
                "lead_total_kg":info["stocks"]["Lead"][region],"regional_risk":info["regional_risk"][region],
                "global_risk":info["global_risk"],"regional_collapsed":info["regional_collapse"][region]["collapsed"],
                "global_collapsed":info["global_collapse"]["collapsed"]})
        trajectory.append({"observations":observations,"states":states,"actions":actions,"masks":masks,"info":info})
        observations=next_obs
        if term or trunc:break
    final=trajectory[-1]["info"]
    edi=[r["EDI"] for r in final["regional_economy"]]
    sorted_edi=sorted(edi); n=len(edi); gini=(sum(abs(a-b) for a in edi for b in edi)/(2*n*sum(edi))) if sum(edi)>0 else 0.0
    years=len(trajectory); total_action=years*len(agents)
    mitig=sum(v for (r,a),v in action_eval.items() if a.startswith("mitigate_"))
    dev=sum(v for (r,a),v in action_eval.items() if a.startswith("develop_"))
    summary={"condition":condition,"algorithm":"iql","reward_mode":REWARD_MODE,"training_seed":seed,
        "evaluation_seed":eval_seed,"training_episodes":EPISODES,"gamma":gamma,"epsilon_schedule":spec["epsilon"],
        "training_seconds":elapsed,"years":years,"global_collapsed":bool(final["global_collapse"]["collapsed"]),
        "regional_collapsed_any":any(x["collapsed"] for x in final["regional_collapse"]),
        "final_mean_EDI":statistics.mean(edi),"final_min_EDI":min(edi),"final_EDI_gini":gini,
        "final_CO2_ppm":final["stocks"]["CO2"],"final_mean_PM2.5":statistics.mean(final["stocks"]["PM2.5"]),
        "final_mean_nitrate_mg_N_L":statistics.mean(1000*x/eval_env.config.nitrate["water_volume_m3"] for x in final["stocks"]["Nitrate-N"]),
        "final_mean_lead_kg":statistics.mean(final["stocks"]["Lead"]),
        "peak_global_risk":max(x["info"]["global_risk"] for x in trajectory),
        "mitigation_action_count":mitig,"mitigation_action_fraction":mitig/total_action,
        "development_action_count":dev,"development_action_fraction":dev/total_action,
        "cumulative_return_mean_region":cumulative,"discounted_return_mean_region":discounted,
        "training_state_counts":json.dumps([len(a.q_values) for a in agents]),
        "control_q_max_abs_difference":control_diff,
        **{f"eval_{name}":value for name,value in eval_components.items()}}
    # Exact-state coverage on balanced and threshold deterministic trajectories paired by seed.
    coverage=[]
    for policy in ("balanced_mitigation","threshold_based"):
        path=traces[(policy,seed)]
        for region in range(4):
            state_steps=[(step["states"][region],step["actions"][region]) for step in path]
            q=agents[region]
            seen=sum(state in q.q_values for state,action in state_steps)
            action_seen=sum(q.action_visits.get((state,ACTION_NAMES_V2.index(action)),0)>0 for state,action in state_steps)
            counts=[q.action_visits.get((state,ACTION_NAMES_V2.index(action)),0) for state,action in state_steps]
            coverage.append({"condition":condition,"training_seed":seed,"evaluation_seed":eval_seed,
                "policy_state_source":policy,"region":region,"state_steps":len(state_steps),
                "state_bin_seen_fraction":seen/max(1,len(state_steps)),
                "state_action_seen_fraction":action_seen/max(1,len(state_steps)),
                "mean_visits_to_baseline_action":statistics.mean(counts) if counts else 0.0})
    return history, action_counts, block_meta, elapsed, summary, eval_rows, coverage, control_diff


def run_training():
    if not (RESULTS / "deterministic_reward_alignment.csv").exists():
        raise RuntimeError("Run --stage deterministic and review its output before training.")
    settings={"environment":"Study 3 v2 frozen; local reference, external CO2 adverse, 40-year episodes",
        "algorithm":"IQL only","reward_mode":REWARD_MODE,"episodes_per_run":EPISODES,
        "training_seeds":list(SEEDS),"heldout_evaluation_seeds":list(EVAL_SEEDS),
        "conditions":CONDITIONS,"reward_coefficients":COEFFICIENTS,
        "persistent_risk_weight":PERSISTENCE_WEIGHT,
        "persistent_risk_definition":"Original mixed reward plus -0.10*next regional risk (local component) and -0.10*next global risk (global component); on global collapse, carry terminal risk levels through the unelapsed 40-year horizon using gamma-discounted tail annuity.",
        "extended_exploration_schedule":"Follow standard exponential schedule until epsilon reaches 0.5 around episode 232; hold at 0.5 through episode 500; geometrically decay from 0.5 to 0.05 over episodes 501-1000.",
        "control_reproduction":"Instrumented control Q tables must exactly match the saved 1,000-episode IQL mixed control before proceeding.",
        "action_selection_logging":"Per-action exploration/exploitation counts by 100-episode block, region, action, and source."}
    RESULTS.mkdir(parents=True,exist_ok=True)
    with (RESULTS/"settings.json").open("w",encoding="utf-8") as f:json.dump(settings,f,indent=2)
    all_hist=[]; all_action=[]; all_eval=[]; all_summary=[]; all_coverage=[]; all_block=[]
    for condition in CONDITIONS:
        for seed in SEEDS:
            print("START",condition,"seed",seed,flush=True)
            history,counts,meta,elapsed,summary,eval_rows,coverage,diff=train_condition(condition,seed,DETERMINISTIC_TRACES)
            all_hist.extend(history); all_eval.extend(eval_rows); all_summary.append(summary); all_coverage.extend(coverage)
            for (block,region,action,source),count in counts.items():
                all_action.append({"condition":condition,"algorithm":"iql","reward_mode":REWARD_MODE,
                    "training_seed":seed,"episode_block_start":block,"episode_block_end":block+99,
                    "region":region,"action":action,"selection_source":source,"selection_count":count})
            for block,data in meta.items():
                all_block.append({"condition":condition,"training_seed":seed,"episode_block_start":block,
                    "episode_block_end":block+99,"episode_count":data["episode_count"],
                    "mean_epsilon":data["epsilon_sum"]/max(1,data["episode_count"]),"training_decisions":data["step_count"]*4})
            print("DONE",condition,"seed",seed,"years",summary["years"],"collapse",summary["global_collapsed"],
                  "EDI",round(summary["final_mean_EDI"],2),"mitigation",round(summary["mitigation_action_fraction"],3),
                  "seconds",round(elapsed,2),"control_q_diff",diff,flush=True)
    write_csv(RESULTS/"training_history.csv",all_hist)
    write_csv(RESULTS/"training_action_frequencies_by_block.csv",all_action)
    write_csv(RESULTS/"training_block_summary.csv",all_block)
    write_csv(RESULTS/"evaluation_summary.csv",all_summary)
    write_csv(RESULTS/"evaluation_trajectories.csv",all_eval)
    write_csv(RESULTS/"sustainable_state_coverage.csv",all_coverage)
    print("Saved controlled IQL results to",RESULTS,flush=True)


DETERMINISTIC_TRACES = {}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("deterministic","train"),required=True)
    args=parser.parse_args()
    global DETERMINISTIC_TRACES
    if args.stage=="deterministic":
        rows,DETERMINISTIC_TRACES=deterministic_audit()
    else:
        if not DETERMINISTIC_TRACES:
            _,DETERMINISTIC_TRACES=deterministic_audit()
        run_training()

if __name__=="__main__":main()

