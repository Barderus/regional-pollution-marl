"""Build reproducible post-hoc notebooks from saved Study 3 experiments."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "marl_long_horizon_20261128_180605"
DESTINATION = ROOT / "notebooks" / "marl_experiments"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(keepends=True)}


def notebook(cells: list[dict]) -> dict:
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
            "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def write(name: str, cells: list[dict]) -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    (DESTINATION / name).write_text(json.dumps(notebook(cells), indent=1), encoding="utf-8")


def long_horizon() -> list[dict]:
    return [
        markdown("""# Long-Horizon Sustainability of Saved Policies

## Objective

Test whether survival gains from P95-normalized training persist after the original 40-year training horizon. This is a checkpoint-only evaluation. No agents were trained and no environment parameters were changed.

## Why this audit was run

Previous 40-year evaluations showed better survival for normalized IPPO and MAPPO. Survival at the training horizon does not establish long-term sustainability. We therefore evaluated saved policies at 40, 100, and 200 years and compared them with deterministic policies.

## Environment and evaluation design

- Frozen Study 3 v2 adverse external CO₂ condition and local reference condition.
- Saved IQL, IPPO, IDQN, and MAPPO policies; original, P95-normalized, and P95-normalized plus absolute-risk formulations.
- Training seeds: 11, 23, 37. Held-out evaluation seeds: 100011, 100023, 100037.
- Deterministic baselines: maintain, development-only, prevention-only, cleanup-only, balanced mitigation, and threshold-based mitigation.
- Horizons: 40, 100, and 200 years. Episodes end at global collapse, so the recorded duration can be shorter than the requested horizon.
- The frozen catastrophe process uses 1% episode probability and samples an event year over the requested episode horizon. Thus, event realization/timing is horizon-specific; comparisons across horizons are not guaranteed to share the same event year.

## Definitions and interpretation

- **Survival:** the episode reaches its requested horizon without global collapse.
- **Sustainable state-year:** global risk is below 0.65 and every region is below regional risk 0.75 and not collapsed. A 100% survival result over a finite period does not establish indefinite sustainability.
- **Global risk:** shared noisy-OR aggregation in the frozen environment.
- Action frequencies count active agent decisions. Transfers are reported as observed transfers, not assumed cooperation.
- IQL has a saved discretized Q-table, allowing exact state-support checks. PPO/DQN model files do not record complete training-state support, so novelty beyond the training horizon cannot be established exactly for those methods.

## Main numerical findings

Across the three reward modes, all 9 IPPO P95-normalized evaluation runs survived 40 years; all 9 collapsed in the longer-horizon tests, with mean collapse at about year 42.0–43.3. MAPPO P95-normalized runs also all collapsed in the longer-horizon tests, averaging about year 41.0–42.3. The two surviving MAPPO global-reward 40-year runs were 6 of 9; its local- and mixed-reward groups each survived 9 of 9.

The deterministic baselines also only delayed collapse under the adverse configuration. Balanced mitigation, prevention-only, cleanup-only, and threshold-based policies all survived the 40-year evaluations (3/3 each), then all collapsed at mean years 59, 46, 45, and 43, respectively. Maintain collapsed at mean year 37, and development-only at year 30.

In the evaluated episodes, global collapse came before any region crossed its regional-collapse threshold. This is consistent with the shared global-risk threshold being reached by aggregated risk while each region remains below 0.75; it is not evidence that regional collapse is absent from the model.

## Results table and figures

The next cells load the preserved episode-level and annual trajectories, reproduce group summaries, and plot pollution and action trends. Group means are descriptive summaries across policy seeds and evaluation seeds. Three evaluation seeds provide limited uncertainty estimates.
"""),
        code(f"""from pathlib import Path
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt

RESULTS = Path(r"{RESULTS}")
episodes = pd.read_csv(RESULTS / "episode_summary.csv")
annual = pd.read_csv(RESULTS / "trajectories.csv.gz")
"""),
        code("""learned = episodes[episodes.policy_kind.eq('learned')].copy()
summary = (learned.groupby(['algorithm', 'formulation', 'horizon'], dropna=False)
          .agg(evaluations=('global_collapsed', 'size'),
               global_collapse_rate=('global_collapsed', 'mean'),
               global_collapse_rate_sd=('global_collapsed', 'std'),
               mean_years_observed=('years_observed', 'mean'),
               mean_collapse_year=('global_collapse_year', 'mean'),
               collapse_year_sd=('global_collapse_year', 'std'),
               final_mean_EDI=('final_mean_EDI', 'mean'),
               final_mean_EDI_sd=('final_mean_EDI', 'std'),
               peak_global_risk=('peak_global_risk', 'mean'),
               final_global_risk=('final_global_risk', 'mean'),
               final_global_risk_sd=('final_global_risk', 'std'),
               final_CO2_ppm=('final_CO2_ppm', 'mean'),
               regional_collapse_before_global=('regional_collapse_before_global', 'mean'),
               mitigation_fraction=('mitigation_action_fraction_active', 'mean'),
               development_fraction=('development_action_fraction_active', 'mean'),
               sustainable_state_coverage=('sustainable_state_coverage', 'mean'))
          .reset_index())
summary.round(3)
"""),
        code("""# Separate saved-Q-table novelty from within-evaluation extension states.
learned['extension_state_counts_by_region'] = learned.unique_extension_states_not_seen_in_first40_by_region.map(
    lambda value: sum(json.loads(value)) if isinstance(value, str) else np.nan)
novelty = (learned.groupby(['algorithm','reward_mode','formulation','horizon'])
           .agg(checkpoint_unseen_fraction=('checkpoint_unseen_state_fraction','mean'),
                extension_states_total_across_regions=('extension_state_counts_by_region','mean'),
                regional_precedes_global_rate=('regional_collapse_before_global','mean'))
           .reset_index())
novelty.round(4)
"""),
        code("""baseline = episodes[episodes.policy_kind.eq('baseline')]
baseline_summary = (baseline.groupby(['policy', 'horizon'])
                    .agg(evaluations=('global_collapsed', 'size'),
                         global_collapse_rate=('global_collapsed', 'mean'),
                         global_collapse_rate_sd=('global_collapsed', 'std'),
                         mean_years_observed=('years_observed', 'mean'),
                         mean_collapse_year=('global_collapse_year', 'mean'),
                         collapse_year_sd=('global_collapse_year', 'std'),
                         final_mean_EDI=('final_mean_EDI', 'mean'),
                         final_global_risk=('final_global_risk', 'mean'),
                         final_global_risk_sd=('final_global_risk', 'std'),
                         mitigation_fraction=('mitigation_action_fraction_active', 'mean'))
                    .reset_index())
baseline_summary.round(3)
"""),
        code("""# The 200-year request shows the long-run tail; collapsed episodes stop earlier.
long = annual[(annual.horizon.eq(200)) & (annual.policy_kind.eq('learned'))
              & (annual.formulation.eq('normalized_p95'))]
trend = long.groupby(['algorithm', 'reward_mode', 'year'], as_index=False).agg(
    global_risk=('global_risk', 'mean'), CO2_ppm=('CO2_ppm', 'mean'),
    mitigation_action_rate=('action', lambda x: x.isin(['prevention', 'cleanup']).mean()),
    development_action_rate=('action', lambda x: x.eq('development').mean()))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for (algorithm, reward), group in trend.groupby(['algorithm', 'reward_mode']):
    axes[0].plot(group.year, group.global_risk, label=f'{algorithm}/{reward}')
    axes[1].plot(group.year, group.mitigation_action_rate, label=f'{algorithm}/{reward}')
axes[0].axhline(.65, color='black', linestyle='--', linewidth=1, label='global threshold')
axes[0].set(title='Global risk (surviving policy years)', xlabel='Year', ylabel='Mean global risk')
axes[1].set(title='Mitigation action frequency', xlabel='Year', ylabel='Share of active decisions')
axes[1].set_ylim(0, 1)
axes[1].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
plt.tight_layout()
"""),
        code("""regional_order = ['Northeast', 'Midwest', 'South', 'West']
regional = (annual[(annual.policy_kind.eq('learned')) & annual.formulation.eq('normalized_p95')
                   & annual.horizon.eq(200)]
            .groupby(['algorithm', 'reward_mode', 'region', 'year'], as_index=False)
            .agg(regional_risk=('regional_risk', 'mean'), EDI=('EDI', 'mean')))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for (algorithm, reward, region), group in regional.groupby(['algorithm', 'reward_mode', 'region']):
    axes[0].plot(group.year, group.regional_risk, label=f'{algorithm}/{reward}/{region}')
    axes[1].plot(group.year, group.EDI, label=f'{algorithm}/{reward}/{region}')
axes[0].axhline(.75, color='black', linestyle='--', linewidth=1)
axes[0].set(title='Regional risk', xlabel='Year', ylabel='Mean regional risk')
axes[1].set(title='Regional EDI', xlabel='Year', ylabel='Mean EDI')
axes[1].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7)
plt.tight_layout()
"""),
        markdown("""## Observation novelty and horizon limits

For IQL, `checkpoint_unseen_state_fraction` counts visited discretized states absent from that agent's saved Q-table. Inspect this alongside the yearly `unique_extension_states_not_seen_in_first40_by_region` to identify evaluation states first appearing after year 40. The latter is within-evaluation novelty only; it does not prove that the state was absent during training. PPO and DQN checkpoints lack full training-state logs, so only within-evaluation changes can be reported for them.

Because all learned policies collapse close to year 40 in the long runs, the requested 100- and 200-year horizons mainly reveal how far the original 40-year behavior extends. They do not provide full 100- or 200-year trajectories for collapsed runs.

## Conclusions

1. P95 normalization improved finite-horizon survival but did not produce a stabilizing policy under this adverse condition.
2. In long episodes, normalized IPPO and MAPPO collapsed within roughly 1–3 years after the original 40-year horizon. Their mitigation rates therefore did not prevent the shared risk from crossing the global threshold.
3. Deterministic mitigation baselines lasted longer, particularly balanced mitigation, but also eventually collapsed. Threshold mitigation was not the longest-lived baseline.
4. Across these runs, shared global collapse preceded regional collapse. This points to global noisy-OR aggregation as the operative termination pathway in these trajectories.
5. Results distinguish finite-horizon survival from sustained environmental stability; the policies achieved the former, not the latter.

## Limitations

- Three held-out seeds and three training seeds limit uncertainty assessment.
- Catastrophe timing may differ between horizon lengths because the frozen event sampler selects its year within the requested horizon.
- Model checkpoints do not contain full neural-policy training observation support.
- Policies are evaluated deterministically; stochastic action sampling during deployment is not measured here.
- This notebook reports evaluation, not causal attribution of policy learning.

## Reproducibility

Raw outputs: `study_3_pollutant_dynamics/results/marl_long_horizon_20261128_180605/` (`settings.json`, `episode_summary.csv`, `trajectories.csv.gz`, `financial_transfers.csv`). The evaluation entry point is `study_3_pollutant_dynamics/experiments/long_horizon_evaluation.py`. It loads checkpoints only and does not call training/update functions.
"""),
    ]


def reward_structure() -> list[dict]:
    return [
        markdown("""# Normalized Reward Structures and Regional Outcomes

## Objective

Analyze the saved P95-normalized local, global, and mixed reward policies for regional economic outcomes, pollution, mitigation, spending, inequality, and financial transfers. This analysis reuses checkpoints and the common held-out environment evaluations; it does not retrain agents.

## Reward definitions

Let region `i` have one-step components `ΔEDI_i`, `ΔR_i`, and let `ΔG` be the change in global risk. The P95 scales frozen before training were:

- `s_EDI = 0.8794049085299065`
- `s_regional-risk = 0.0031337985837468496`
- `s_global-risk = 0.007517980690077586`

Normalized local reward: `L_i = ΔEDI_i / s_EDI − ΔR_i / s_regional-risk − 10 I(new regional collapse) − 20 I(global collapse)`.

Normalized global reward: `G = mean_i(L_i) − ΔG / s_global-risk`. The global-collapse penalty is already included in every `L_i`, so it is counted once in `G`, not twice.

Mixed reward: `M_i = 0.7 L_i + 0.3 G`.

The comparison is based on shared economic and environmental outcomes. Raw cumulative returns are on different scales and are not treated as directly comparable.

## Evaluation data

Use normalized P95 policies for IPPO and MAPPO, three independent training seeds and three held-out evaluation seeds, at the 40-year evaluation horizon. Annual detailed outputs were collected in the long-horizon checkpoint-only audit. It logs each region's actions, EDI, currency, development and mitigation expenditures, pollutants, regional risk, transfers, and collapse states.

## High-level results

At 40 years, normalized IPPO local/global/mixed groups had zero global collapses in 9 matched runs each. MAPPO local and mixed groups likewise had zero; MAPPO global had 3 collapses in 9. In the 100- and 200-year requests, all groups collapsed around years 41–43, so the 40-year result is finite-horizon survival rather than long-term sustainability.

Across the 40-year learned runs, mean final EDI was about 90–93. IPPO's local/global/mixed groups had mean final EDI around 92.6/91.3/92.3, while MAPPO had around 92.4/90.1/92.2. IPPO global and mixed policies requested more transfers than local policies (mean transfer outlay about 149 and 9 currency units per episode group, respectively); MAPPO recorded no accepted transfers in these normalized P95 runs. These observations do not establish effective cooperation. We need examine who paid, who received, what need preceded the transfer, and what recipients did afterward.

## Analysis cells
"""),
        code(f"""from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

RESULTS = Path(r"{RESULTS}")
episodes = pd.read_csv(RESULTS / "episode_summary.csv")
annual = pd.read_csv(RESULTS / "trajectories.csv.gz")
transfers = pd.read_csv(RESULTS / "financial_transfers.csv")
"""),
        code("""focus = episodes[(episodes.policy_kind.eq('learned'))
                 & episodes.algorithm.isin(['ippo', 'mappo'])
                 & episodes.formulation.eq('normalized_p95')]
at40 = focus[focus.horizon.eq(40)]
group_summary = (at40.groupby(['algorithm', 'reward_mode'])
                 .agg(runs=('global_collapsed', 'size'),
                      global_collapse_rate=('global_collapsed', 'mean'),
                      global_collapse_rate_sd=('global_collapsed', 'std'),
                      final_EDI=('final_mean_EDI', 'mean'),
                      final_EDI_sd=('final_mean_EDI', 'std'),
                      final_min_EDI=('final_min_EDI', 'mean'),
                      peak_global_risk=('peak_global_risk', 'mean'),
                      final_global_risk=('final_global_risk', 'mean'),
                      final_global_risk_sd=('final_global_risk', 'std'),
                      development_spending=('development_spending_total', 'mean'),
                      mitigation_spending=('mitigation_spending_total', 'mean'),
                      transfer_out=('financial_transfer_spent_total', 'mean'),
                      transfer_in=('financial_transfer_received_total', 'mean'),
                      mitigation_frequency=('mitigation_action_fraction_active', 'mean'),
                      development_frequency=('development_action_fraction_active', 'mean'))
                 .reset_index())
group_summary.round(3)
"""),
        code("""# Regional distribution and inequality (Gini across the four regional mean outcomes).
trace40 = annual[(annual.policy_kind.eq('learned')) & annual.algorithm.isin(['ippo','mappo'])
                 & annual.formulation.eq('normalized_p95') & annual.horizon.eq(40)]
regional_final = (trace40.sort_values('year').groupby(
    ['algorithm','reward_mode','training_seed','evaluation_seed','region'], as_index=False).tail(1))

regional_spending = (trace40.groupby(['algorithm','reward_mode','training_seed','evaluation_seed','region'], as_index=False)
                     .agg(development_spend=('development_spending','sum'),
                          mitigation_spend=('mitigation_spending','sum'),
                          transfers_sent=('financial_transfer_spent','sum'),
                          transfers_received=('received_transfer','sum')))

def gini_nonnegative(values):
    x = np.asarray(values, dtype=float)
    if len(x) == 0 or np.allclose(x.sum(), 0): return np.nan
    x = np.sort(np.maximum(x, 0))
    n = len(x)
    return (2 * np.dot(np.arange(1, n+1), x) / (n * x.sum())) - (n+1)/n

regional_stats = (regional_final.groupby(['algorithm','reward_mode','region'])
                  .agg(mean_EDI=('EDI','mean'), mean_currency=('currency','mean'),
                       mean_risk=('regional_risk','mean'))
                  .reset_index())
spending_means = (regional_spending.groupby(['algorithm','reward_mode','region'])
                  .agg(development_spend=('development_spend','mean'),
                       mitigation_spend=('mitigation_spend','mean'),
                       transfers_sent=('transfers_sent','mean'),
                       transfers_received=('transfers_received','mean')).reset_index())
regional_stats = regional_stats.merge(spending_means, on=['algorithm','reward_mode','region'])
regional_stats.round(3)
"""),
        code("""pollutant_endpoints = (trace40.sort_values('year').groupby(
    ['algorithm','reward_mode','training_seed','evaluation_seed','region'], as_index=False).tail(1)
    .groupby(['algorithm','reward_mode','region'])
    .agg(PM2_5=('PM2.5_ug_m3','mean'), nitrate=('nitrate_mg_N_L','mean'),
         lead=('lead_total_kg','mean'), regional_risk=('regional_risk','mean'))
    .reset_index())
global_pollution = (trace40[trace40.region.eq('Northeast')]
                    .groupby(['algorithm','reward_mode','year'], as_index=False)
                    .agg(global_risk=('global_risk','mean'), CO2_ppm=('CO2_ppm','mean')))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for (algorithm,reward), group in global_pollution.groupby(['algorithm','reward_mode']):
    axes[0].plot(group.year, group.global_risk, label=f'{algorithm}/{reward}')
    axes[1].plot(group.year, group.CO2_ppm, label=f'{algorithm}/{reward}')
axes[0].set(title='Global pollution risk', xlabel='Year', ylabel='Risk')
axes[1].set(title='Atmospheric CO₂', xlabel='Year', ylabel='ppm')
for ax in axes: ax.legend(fontsize=8)
plt.tight_layout()
pollutant_endpoints.round(3)
"""),
        code("""def gini_nonnegative(values):
    x = np.asarray(values, dtype=float)
    if len(x) == 0 or np.allclose(x.sum(), 0): return np.nan
    x = np.sort(np.maximum(x, 0)); n = len(x)
    return (2 * np.dot(np.arange(1, n+1), x) / (n * x.sum())) - (n+1)/n

episode_inequality = (regional_final.groupby(['algorithm','reward_mode','training_seed','evaluation_seed'])
                      .EDI.apply(gini_nonnegative).rename('EDI_Gini').reset_index())
episode_inequality.groupby(['algorithm','reward_mode']).EDI_Gini.agg(['mean','std','min','max']).round(4)
"""),
        code("""# Distribution of action/spending and EDI/risk by region.
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for algorithm, group in regional_stats.groupby('algorithm'):
    for reward, part in group.groupby('reward_mode'):
        axes[0,0].plot(part.region, part.mean_EDI, marker='o', label=f'{algorithm}/{reward}')
        axes[0,1].plot(part.region, part.mitigation_spend, marker='o', label=f'{algorithm}/{reward}')
        axes[1,0].plot(part.region, part.development_spend, marker='o', label=f'{algorithm}/{reward}')
        axes[1,1].plot(part.region, part.mean_risk, marker='o', label=f'{algorithm}/{reward}')
axes[0,0].set_title('Final EDI by region'); axes[0,1].set_title('Mitigation spending by region')
axes[1,0].set_title('Development spending by region'); axes[1,1].set_title('Regional risk by region')
for ax in axes.flat: ax.tick_params(axis='x', rotation=25); ax.legend(fontsize=7)
plt.tight_layout()
"""),
        code("""# Summarize who requests and receives accepted assistance.
t40 = transfers[(transfers.policy_kind.eq('learned')) & transfers.algorithm.isin(['ippo','mappo'])
                & transfers.formulation.eq('normalized_p95') & transfers.horizon.eq(40)
                & transfers.accepted.astype(str).str.lower().eq('true')]
transfer_by_role = pd.concat([
    t40.groupby(['algorithm','reward_mode','donor']).agg(
        transfer_count=('amount','size'), currency_sent=('amount','sum')).reset_index()
        .rename(columns={'donor':'region'}).assign(role='donor'),
    t40.groupby(['algorithm','reward_mode','recipient']).agg(
        transfer_count=('amount','size'), currency_received=('recipient_credit','sum')).reset_index()
        .rename(columns={'recipient':'region'}).assign(role='recipient')
], ignore_index=True, sort=False)
transfer_by_role.fillna(0).round(3)
"""),
        code("""# Link each accepted transfer to recipient conditions before transfer and choices next year.
recipient_rows = t40.merge(trace40, left_on=['algorithm','reward_mode','training_seed','evaluation_seed','horizon','year'],
                           right_on=['algorithm','reward_mode','training_seed','evaluation_seed','horizon','year'],
                           suffixes=('_transfer','_year'), how='left')
recipient_rows = recipient_rows[recipient_rows.region.eq(recipient_rows.recipient)]
next_year = trace40.copy(); next_year['year'] -= 1
recipient_followup = recipient_rows.merge(next_year,
    left_on=['algorithm','reward_mode','training_seed','evaluation_seed','horizon','year','region'],
    right_on=['algorithm','reward_mode','training_seed','evaluation_seed','horizon','year','region'],
    suffixes=('_transfer_year','_after'), how='inner')
recipient_followup[['algorithm','reward_mode','donor','recipient','year',
                    'amount','recipient_credit','EDI_transfer_year','currency_transfer_year',
                    'regional_risk_transfer_year','action_after','development_spending_after',
                    'mitigation_spending_after']].head(20)
"""),
        markdown("""## Interpretation guide

Use regional action and expenditure differences to identify asymmetric contributions. A region that spends more on mitigation may be protecting the shared atmosphere, but mitigation alone is not proof of cooperation. Evidence of a transfer should be connected to conditions before the transfer and recipient choices afterward. A claim of free-riding requires a defined comparison of contribution, exposure, and benefit; outcome asymmetry alone is insufficient.

## Findings and limitations

- All reward modes spend substantial amounts on mitigation and development; differences in final EDI and spending are modest compared with the sharp horizon effect.
- Normalized global rewards generated more observed transfers under IPPO, but MAPPO generated none in this evaluation slice. Frequency does not show whether transfers improved environmental performance.
- Global-reward groups generally had lower mean final EDI than local or mixed groups in these runs, but three training/evaluation seeds are too few for broad claims.
- These checkpoint-only outcomes do not isolate the causal effect of reward mode from the training seed. Matched seeds are preserved so paired analyses can be added.
- The reported project-level action/spending totals include each region-year. An episode ending early has fewer opportunities to spend, so per-episode totals must be interpreted with the observed duration.
- EDI inequality should be calculated at episode level before pooling. The regional table below reports descriptive regional means and should not be mistaken for an inequality statistic.

## Reproducibility

Raw episode, annual, and transfer tables are in `study_3_pollutant_dynamics/results/marl_long_horizon_20261128_180605/`. This is a post-hoc analysis of deterministic checkpoint evaluations. No environment code or reward definitions were changed.
"""),
    ]


def longer_episode_training() -> list[dict]:
    training_results = ROOT / "results" / "marl_ippo_longer_episodes_20261128_181449"
    control_results = RESULTS
    return [
        markdown("""# IPPO Training with Longer Episodes

## Objective

The checkpoint-only long-horizon audit found that normalized IPPO policies trained on 40-year episodes collapsed shortly after year 40. This controlled follow-up tests whether IPPO trained with a 100-year maximum episode can learn behavior that lasts longer.

## What changed

Only the configured episode horizon changed from 40 to 100 years. The environment dynamics, adverse external CO₂ scenario, global reward mode, P95 normalization constants, numerical observations, discrete actions, discount factor, PPO settings, and 1,000 episode count were retained. Existing 40-year IPPO checkpoints are the control; they were not retrained.

Three training seeds (11, 23, 37) were evaluated on the same three held-out seeds (100011, 100023, 100037) at 40, 100, and 200 years. Training episodes can end early if global collapse occurs.

## Results

All 3 longer-horizon training seeds experienced global collapse in every training episode. Their mean episode lengths were 48.2, 49.4, and 50.2 years, with 48,199, 49,431, and 50,197 total environment-year interactions. The original 40-year control used about 39,900 interactions per seed. The 100-year episode condition therefore received about 21–26% more environment interactions at the same episode count.

On held-out evaluation, longer-horizon-trained IPPO survived all nine 40-year episodes, then collapsed in all nine 100- and 200-year runs at mean year 53.0. Saved 40-year-trained IPPO collapsed around year 43.3 under the same longer-horizon evaluation. The longer-horizon policies therefore delayed collapse by about 9.7 years, but did not prevent it.

The trade-off was lower economic development: mean final EDI at year 40 was about 75.0 for the longer-horizon-trained policy versus 91.3 for the original 40-year-trained policy on the global P95 reward. At the 100-year evaluation termination, mean final EDI was 76.7. Mitigation-action frequency was similar (about 19–20%), while development-action frequency fell substantially (about 30% vs. about 76% in the original checkpoint group).

## Analysis and reproducibility
"""),
        code(f"""from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

LONGER = Path(r"{training_results}")
CONTROL = Path(r"{control_results}")
longer = pd.read_csv(LONGER / 'evaluation_summary.csv')
control = pd.read_csv(CONTROL / 'episode_summary.csv')
training = pd.read_csv(LONGER / 'training_summary.csv')
"""),
        code("""# Restrict the control to the matched IPPO/global/P95 group.
control = control[(control.policy_kind.eq('learned')) & control.algorithm.eq('ippo')
                  & control.reward_mode.eq('global')
                  & control.formulation.eq('normalized_p95')]
control = control.rename(columns={'horizon':'evaluation_horizon'})
control = control.rename(columns={
    'mitigation_action_fraction_active':'mitigation_action_fraction',
    'development_action_fraction_active':'development_action_fraction'})
longer['training_horizon_years'] = 100
control['training_horizon_years'] = 40

def summarize(frame):
    return (frame.groupby(['training_horizon_years','evaluation_horizon'])
            .agg(runs=('global_collapsed','size'),
                 global_collapse_rate=('global_collapsed','mean'),
                 mean_collapse_year=('global_collapse_year','mean'),
                 mean_final_EDI=('final_mean_EDI','mean'),
                 mean_final_risk=('final_global_risk','mean'),
                 mean_mitigation_frequency=('mitigation_action_fraction','mean'),
                 mean_development_frequency=('development_action_fraction','mean'),
                 sustainable_state_coverage=('sustainable_state_coverage','mean'))
            .reset_index())

pd.concat([summarize(control), summarize(longer)], ignore_index=True).round(3)
"""),
        code("""training.assign(interactions_per_episode=lambda d: d.environment_year_interactions/d.episodes,
                 interaction_change_vs_40y=lambda d: d.environment_year_interactions/39926 - 1).round(3)
"""),
        code(f"""longer_trace = pd.read_csv(LONGER / 'evaluation_trajectories.csv')
control_trace = pd.read_csv(CONTROL / 'trajectories.csv.gz')
control_trace = control_trace[(control_trace.policy_kind.eq('learned')) & control_trace.algorithm.eq('ippo')
                              & control_trace.reward_mode.eq('global')
                              & control_trace.formulation.eq('normalized_p95')]
control_trace['evaluation_horizon'] = control_trace['horizon']
longer_trace['training_horizon_years'] = 100
control_trace['training_horizon_years'] = 40
combined = pd.concat([control_trace, longer_trace], ignore_index=True, sort=False)
trend = combined[combined.evaluation_horizon.eq(200)]
year_col = 'year'
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for training_horizon, group in trend.groupby('training_horizon_years'):
    yearly = group.groupby(year_col).agg(global_risk=('global_risk','mean'), EDI=('EDI','mean'),
        mitigation=('action', lambda x: x.str.startswith('mitigate').mean()),
        development=('action', lambda x: x.str.startswith('develop').mean()))
    axes[0].plot(yearly.index, yearly.global_risk, label=f'{{training_horizon}}-year training')
    axes[1].plot(yearly.index, yearly.EDI, label=f'{{training_horizon}}-year training')
    axes[2].plot(yearly.index, yearly.mitigation, label=f'{{training_horizon}}-year training')
axes[0].axhline(.65, color='black', linestyle='--', linewidth=1)
axes[0].set(title='Global risk', xlabel='Year', ylabel='Risk')
axes[1].set(title='Mean regional EDI', xlabel='Year', ylabel='EDI')
axes[2].set(title='Mitigation action fraction', xlabel='Year', ylabel='Fraction')
for ax in axes: ax.legend()
plt.tight_layout()
"""),
        markdown("""## Findings

- Longer episodes changed the learned policy's behavior. It sacrificed development and reached a later collapse year than the 40-year checkpoint.
- The longer-trained policy still collapsed in every 100- and 200-year evaluation. It therefore delayed collapse rather than stabilizing the environment.
- The estimated delay is descriptive and based on 3 training by 3 evaluation seeds. The result is not sufficient to establish a general improvement.
- This was a fixed episode-count comparison, not a matched-interaction comparison. The 100-year condition accumulated approximately 21–26% more environment-year interactions. More experience and longer temporal context cannot be separated here.
- All longer-horizon training episodes themselves ended in global collapse. The policy was not learning from sustainable 100-year training trajectories.

## Recommended next step

If this result is pursued, run a matched-interaction follow-up with a prespecified total interaction budget and compare it against the existing 40-year checkpoint. Report the number of completed PPO updates as well, since matching interactions by reducing episode count also reduces update opportunities. Do not interpret the current delay as sustainability or as proof that longer episodes alone caused it.

## Limitations

- P95 scale constants remain those calibrated from the original designated calibration data.
- The 40-year control checkpoints come from previous runs and were evaluated in the same long-horizon audit; the 100-year condition was newly trained.
- Event timing is horizon-dependent under the frozen catastrophe sampler.
- Only global P95 reward was investigated; no other reward mode was added.

## Reproducibility

New results: `study_3_pollutant_dynamics/results/marl_ippo_longer_episodes_20261128_181449/`. Control trajectories: `study_3_pollutant_dynamics/results/marl_long_horizon_20261128_180605/`. Training entry point: `study_3_pollutant_dynamics/experiments/ippo_longer_episodes.py`.
"""),
    ]


def heterogeneous_objectives() -> list[dict]:
    return [
        markdown("""# Heterogeneous Regional Objectives

## Objective

Test whether decentralized IPPO and MAPPO agents behave differently when every region has a different economic, environmental, or financial priority. The homogeneous balanced team is compared with four rotations of four heterogeneous objective profiles.

## Design and equations

All conditions use a fixed 40,000 environment-year interaction budget per seed, training seeds 11/23/37, and held-out evaluation seeds 100011/100023/100037. Runs complete full episodes; therefore final-episode overshoot is at most 39 steps and the exact total is recorded. Environment and evaluation horizon remain at the frozen 40-year adverse CO₂ / local-reference configuration. Deterministic baseline results are shown alongside learned policies.

The original P95 EDI, regional-risk, and global-risk normalization constants are retained. Because financial accumulation is a new reward component, its scale is calibrated once from the P95 of absolute annual currency changes under the six deterministic baselines and designated calibration seeds; the value is frozen before training.

For each region `i`:

`economic_i = ΔEDI_i / s_EDI`

`environment_i = −0.5 ΔregionalRisk_i / s_regional − 0.5 ΔglobalRisk / s_global`

`finance_i = Δcurrency_i / s_currency`

`reward_i = wE economic_i + wEnv environment_i + wF finance_i − 10 I(new regional collapse) − 20 I(global collapse)`

The four heterogeneous profiles are economic development (0.70, 0.20, 0.10), environmental sustainability (0.20, 0.70, 0.10), financial accumulation (0.25, 0.25, 0.50), and balanced (0.45, 0.45, 0.10). Their mean is exactly (0.40, 0.40, 0.20), which is used by every region in the homogeneous control. Each of four rotations places each preference in each region once.

IPPO actors use local numerical observations. MAPPO actors also execute on local observations; only its training critic is centralized. The action space and environment dynamics are unchanged.

## Results

Run the following cells after training finishes. They compare environmental/economic outcomes, region and preference effects, assistance, and deterministic baselines. Raw returns are not compared across different preference weights.
"""),
        code("""from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path.cwd() / 'study_3_pollutant_dynamics'
candidate_dirs = sorted((ROOT / 'results').glob('marl_heterogeneous_objectives_*'), reverse=True)
valid_dirs = [p for p in candidate_dirs
              if json.loads((p / 'settings.json').read_text()).get('valid_for_analysis', True)]
RESULTS = valid_dirs[0]
settings = json.loads((RESULTS / 'settings.json').read_text())
episodes = pd.read_csv(RESULTS / 'evaluation_summary.csv')
annual = pd.read_csv(RESULTS / 'evaluation_trajectories.csv')
transfers = pd.read_csv(RESULTS / 'financial_transfers.csv')
training = pd.read_csv(RESULTS / 'training_summary.csv')
region_map = dict(enumerate(['Northeast','Midwest','South','West']))
transfers['donor'] = transfers['donor'].map(region_map).fillna(transfers['donor'])
transfers['recipient'] = transfers['recipient'].map(region_map).fillna(transfers['recipient'])
print('Using:', RESULTS)
print('Frozen scales:', settings['normalization_scales'])
print('Financial scale:', settings['finance_normalization_p95_absolute_delta_currency'])
"""),
        code("""outcomes = (episodes.groupby(['algorithm','condition'])
            .agg(evaluations=('global_collapsed','size'),
                 global_collapse_rate=('global_collapsed','mean'),
                 global_collapse_rate_sd=('global_collapsed','std'),
                 mean_collapse_year=('global_collapse_year','mean'),
                 collapse_year_sd=('global_collapse_year','std'),
                 final_mean_EDI=('final_mean_EDI','mean'),
                 final_mean_EDI_sd=('final_mean_EDI','std'),
                 final_min_EDI=('final_min_EDI','mean'),
                 regional_EDI_gini=('regional_EDI_gini','mean'),
                 regional_EDI_gini_sd=('regional_EDI_gini','std'),
                 final_global_risk=('final_global_risk','mean'),
                 final_global_risk_sd=('final_global_risk','std'),
                 peak_global_risk=('peak_global_risk','mean'),
                 mitigation_frequency=('mitigation_action_fraction','mean'),
                 development_frequency=('development_action_fraction','mean'),
                 development_spending=('development_spending_total','mean'),
                 mitigation_spending=('mitigation_spending_total','mean'),
                 transfers_sent=('transfer_sent_total','mean'),
                 transfers_received=('transfer_received_total','mean'),
                 sustainable_state_coverage=('sustainable_state_coverage','mean'))
            .reset_index())
outcomes.round(3)
"""),
        code("""training.groupby(['algorithm','condition']).agg(
    episodes=('episodes','mean'), interactions=('environment_year_interactions','mean'),
    budget_overshoot=('interaction_overshoot','mean'),
    training_seconds=('training_seconds','mean')).round(1)
"""),
        code("""# Deterministic baselines share the held-out evaluation seeds and frozen environment.
baseline_path = ROOT / 'results' / 'marl_long_horizon_20261128_180605' / 'episode_summary.csv'
baseline = pd.read_csv(baseline_path)
baseline = baseline[(baseline.policy_kind.eq('baseline')) & baseline.horizon.eq(40)]
baseline.groupby('policy').agg(runs=('global_collapsed','size'),
    global_collapse_rate=('global_collapsed','mean'), collapse_year=('global_collapse_year','mean'),
    final_EDI=('final_mean_EDI','mean'), final_global_risk=('final_global_risk','mean'),
    mitigation_frequency=('mitigation_action_fraction_active','mean')).round(3)
"""),
        code("""# Compare preference and place. Rotation balances each preference across all four regions.
episode_keys = ['algorithm','condition','training_seed','evaluation_seed','reward_profile','region']
regional_final = annual.sort_values('year').groupby(episode_keys, as_index=False).tail(1)
regional_mean_risk = annual.groupby(episode_keys, as_index=False).regional_risk.mean()
regional_costs = annual.groupby(episode_keys, as_index=False).agg(
    mitigation_spending=('mitigation_spending','sum'), development_spending=('development_spending','sum'),
    transfer_sent=('transfer_sent','sum'), transfer_received=('transfer_received','sum'))
regional = regional_final[episode_keys + ['EDI']].rename(columns={'EDI':'final_EDI'})
regional = regional.merge(regional_mean_risk, on=episode_keys).merge(regional_costs, on=episode_keys)
regional.groupby(['algorithm','reward_profile','region']).mean(numeric_only=True).round(3)
"""),
        code("""fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for algorithm, frame in regional.groupby('algorithm'):
    for profile, part in frame.groupby('reward_profile'):
        axes[0].plot(part.region, part.final_EDI, marker='o', label=f'{algorithm}/{profile}')
        axes[1].plot(part.region, part.mitigation_spending, marker='o', label=f'{algorithm}/{profile}')
        axes[2].plot(part.region, part.regional_risk, marker='o', label=f'{algorithm}/{profile}')
axes[0].set(title='Final EDI by region and preference', ylabel='EDI')
axes[1].set(title='Mitigation expenditure', ylabel='Currency')
axes[2].set(title='Mean regional risk', ylabel='Risk')
for ax in axes: ax.tick_params(axis='x', rotation=30); ax.legend(fontsize=6)
plt.tight_layout()
"""),
        code("""# Action mix and transfer destinations are descriptive behavior, not proof of cooperation.
action_mix = (annual.groupby(['algorithm','condition','reward_profile','region','action']).size()
              .rename('decisions').reset_index())
action_mix['fraction'] = action_mix.decisions / action_mix.groupby(
    ['algorithm','condition','reward_profile','region']).decisions.transform('sum')
action_mix.sort_values('fraction',ascending=False).groupby(
    ['algorithm','condition','reward_profile','region']).head(5)
"""),
        code("""transfer_summary = (transfers.groupby(['algorithm','condition','donor','recipient'])
                   .agg(transfer_events=('amount','size'), currency_sent=('amount','sum'),
                        currency_received=('recipient_credit','sum')).reset_index())
transfer_summary
"""),
        code("""# Link transfers to recipient state before and one year after the transfer.
accepted = transfers[transfers.accepted.astype(str).str.lower().eq('true')].copy()
keys = ['algorithm','condition','training_seed','evaluation_seed','year']
before = annual.copy(); before['year'] += 1
before = before.rename(columns={'region':'recipient','EDI':'EDI_before','currency':'currency_before',
    'regional_risk':'risk_before','action':'action_in_transfer_year'})
context = accepted.merge(before[keys + ['recipient','reward_profile','EDI_before','currency_before',
    'risk_before','action_in_transfer_year']], on=keys + ['recipient'], how='left')
after = annual.copy(); after['year'] -= 1
after = after.rename(columns={'region':'recipient','EDI':'EDI_after','currency':'currency_after',
    'regional_risk':'risk_after','action':'action_after','development_spending':'development_spending_after',
    'mitigation_spending':'mitigation_spending_after'})
context = context.merge(after[keys + ['recipient','action_after','development_spending_after',
    'mitigation_spending_after','risk_after']], on=keys + ['recipient'], how='left')
context.groupby(['algorithm','condition','recipient','reward_profile','action_after']).agg(
    transfer_events=('amount','size'), mean_amount=('amount','mean'),
    mean_risk_before=('risk_before','mean'), mean_currency_before=('currency_before','mean'),
    next_year_development=('development_spending_after','mean'),
    next_year_mitigation=('mitigation_spending_after','mean'),
    next_year_risk=('risk_after','mean')).round(3)
"""),
        markdown("""## Interpretation and limits

Compare each heterogeneous rotation against the homogeneous team using shared environmental and economic metrics. The mean of the four preference vectors matches the control, and rotation balances objective assignment with region identity. However, heterogeneous incentives can still affect which agent spends and the state distribution each team reaches; that is part of the treatment rather than a nuisance to remove.

Mitigation, transfers, or high rewards are not by themselves proof of cooperation. Check whether contributions are distributed, whether other regions benefit, and whether collective outcomes improve. Financial transfers are especially context-dependent: report donor/recipient pairs and recipient actions rather than counting transfers as successful assistance.

Three training seeds and three held-out seeds per condition support descriptive comparisons but not strong claims of convergence or statistical significance. Each episode is capped at 40 years or ends at global collapse. Therefore, survival is only finite-horizon. Training interaction counts can differ because early global collapse shortens episodes. MAPPO's centralized critic receives joint observations during training; its deployed actors remain decentralized.

## Conclusions

Use the computed tables to state whether preference assignment changes development, mitigation, inequality, and collapse. Report positive, negative, and inconclusive patterns. Do not infer cooperation unless shared outcomes and contribution/benefit patterns support it.

## Reproducibility

The notebook loads the newest heterogeneous-objective result folder not marked invalid. Raw settings, training logs, policy checkpoints, evaluations, annual trajectories, and transfer events are preserved there. Environment code and dynamics were not modified.
"""),
    ]


if __name__ == "__main__":
    write("08_long_horizon_sustainability.ipynb", long_horizon())
    write("09_reward_structures_regional_behavior.ipynb", reward_structure())
    write("10_ippo_longer_episode_training.ipynb", longer_episode_training())
    write("11_heterogeneous_objectives.ipynb", heterogeneous_objectives())
    print(f"Wrote notebooks under {DESTINATION}")
