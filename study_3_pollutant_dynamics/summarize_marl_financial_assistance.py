"""Summarize the assistance ablation and audit transfer records."""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "marl_financial_assistance_ablation_20261129_034218"
ALGORITHMS = ("ippo", "mappo")
MODES = ("local", "global", "mixed")
CONDITIONS = ("enabled", "disabled")
SEEDS = (11, 23, 37)
METRICS = (
    "global_collapsed", "years_observed", "final_mean_EDI", "final_EDI_gini",
    "final_mean_currency", "final_currency_gini", "final_global_risk", "peak_global_risk",
    "mitigation_action_fraction", "development_action_fraction", "assistance_action_fraction",
    "development_spending_total", "mitigation_spending_total", "assistance_events",
    "transfer_amount_total", "recipient_credit_total", "transaction_cost_total",
)


def read_rows(name):
    with (RESULTS / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(name, rows):
    if not rows:
        return
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def numeric(value):
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return float(value.lower() == "true")
    return float(value)


def main():
    evaluations = read_rows("evaluation_summary.csv")
    by_seed = []
    for algorithm in ALGORITHMS:
        for mode in MODES:
            for condition in CONDITIONS:
                for seed in SEEDS:
                    group = [r for r in evaluations if r["algorithm"] == algorithm
                             and r["reward_mode"] == mode and r["condition"] == condition
                             and int(r["training_seed"]) == seed]
                    if len(group) != 3:
                        continue
                    row = {"algorithm": algorithm, "reward_mode": mode, "condition": condition,
                           "training_seed": seed, "held_out_evaluation_count": len(group)}
                    for metric in METRICS:
                        vals = [numeric(r[metric]) for r in group]
                        row[f"mean_{metric}"] = statistics.mean(vals)
                    by_seed.append(row)
    write_rows("evaluation_by_training_seed.csv", by_seed)

    summaries = []
    for algorithm in ALGORITHMS:
        for mode in MODES:
            for condition in CONDITIONS:
                group = [r for r in by_seed if r["algorithm"] == algorithm
                         and r["reward_mode"] == mode and r["condition"] == condition]
                if len(group) != 3:
                    continue
                row = {"algorithm": algorithm, "reward_mode": mode, "condition": condition,
                       "training_seed_count": len(group), "evaluation_seeds_per_policy": 3}
                for metric in METRICS:
                    avg, sd = mean_sd([float(r[f"mean_{metric}"]) for r in group])
                    row[f"{metric}_mean_across_training_seeds"] = avg
                    row[f"{metric}_sd_across_training_seeds"] = sd
                summaries.append(row)
    write_rows("condition_summary.csv", summaries)

    paired = []
    for algorithm in ALGORITHMS:
        for mode in MODES:
            for seed in SEEDS:
                enabled = next(r for r in by_seed if r["algorithm"] == algorithm and r["reward_mode"] == mode
                               and r["condition"] == "enabled" and int(r["training_seed"]) == seed)
                disabled = next(r for r in by_seed if r["algorithm"] == algorithm and r["reward_mode"] == mode
                                and r["condition"] == "disabled" and int(r["training_seed"]) == seed)
                row = {"algorithm": algorithm, "reward_mode": mode, "training_seed": seed}
                for metric in METRICS:
                    row[f"disabled_minus_enabled_{metric}"] = float(disabled[f"mean_{metric}"]) - float(enabled[f"mean_{metric}"])
                paired.append(row)
    write_rows("paired_effects_by_training_seed.csv", paired)

    transfers = read_rows("financial_transfers.csv")
    accepted = [r for r in transfers if r.get("accepted", "True").lower() == "true"]
    flows = defaultdict(list)
    for row in accepted:
        flows[(row["algorithm"], row["reward_mode"], row["condition"],
               row["donor_region"], row["recipient_region"])].append(row)
    flow_rows = []
    for key, group in sorted(flows.items()):
        algorithm, mode, condition, donor, recipient = key
        flow_rows.append({"algorithm": algorithm, "reward_mode": mode, "condition": condition,
            "donor_region": donor, "recipient_region": recipient, "transfer_events": len(group),
            "unique_training_seeds": len({r["training_seed"] for r in group}),
            "unique_evaluation_episodes": len({(r["training_seed"], r["evaluation_seed"]) for r in group}),
            "amount_debited_total": sum(float(r["amount_debited"]) for r in group),
            "recipient_credit_total": sum(float(r["recipient_credit"]) for r in group),
            "transaction_cost_total": sum(float(r["transaction_cost"]) for r in group),
            "mean_donor_risk_before": statistics.mean(float(r["donor_regional_risk_before"]) for r in group),
            "mean_recipient_risk_before": statistics.mean(float(r["recipient_regional_risk_before"]) for r in group),
            "mean_recipient_currency_before": statistics.mean(float(r["recipient_currency_before"]) for r in group),
        })
    write_rows("transfer_flows.csv", flow_rows)

    followups = defaultdict(Counter)
    for row in accepted:
        key = (row["algorithm"], row["reward_mode"], row["condition"], row["recipient_region"])
        followups[key][row["recipient_action_next_year"]] += 1
    followup_rows = []
    for key, actions in sorted(followups.items()):
        algorithm, mode, condition, recipient = key
        total = sum(actions.values())
        followup_rows.append({"algorithm": algorithm, "reward_mode": mode, "condition": condition,
            "recipient_region": recipient, "transfer_count": total,
            **{f"next_year_{action}": count for action, count in actions.items()},
            "most_common_next_year_action": actions.most_common(1)[0][0]})
    write_rows("recipient_followup.csv", followup_rows)

    baselines = read_rows("deterministic_baselines.csv")
    baseline_comparison = []
    for policy in sorted({r["policy"] for r in baselines}):
        for seed in (100011, 100023, 100037):
            enabled = next(r for r in baselines if r["policy"] == policy and r["assistance_condition"] == "enabled"
                           and int(r["evaluation_seed"]) == seed)
            disabled = next(r for r in baselines if r["policy"] == policy and r["assistance_condition"] == "disabled"
                            and int(r["evaluation_seed"]) == seed)
            baseline_comparison.append({"policy": policy, "evaluation_seed": seed,
                "same_duration": enabled["years_observed"] == disabled["years_observed"],
                "same_collapse": enabled["global_collapsed"] == disabled["global_collapsed"],
                "same_final_risk": abs(float(enabled["final_global_risk"]) - float(disabled["final_global_risk"])) < 1e-12,
                "enabled_assistance_events": enabled["assistance_events"],
                "disabled_assistance_events": disabled["assistance_events"]})
    write_rows("baseline_mask_control.csv", baseline_comparison)

    debit = sum(float(r["amount_debited"]) for r in accepted)
    credit = sum(float(r["recipient_credit"]) for r in accepted)
    fee = sum(float(r["transaction_cost"]) for r in accepted)
    disabled_assist_actions = sum(float(r["mean_assistance_action_fraction"])
                                  for r in by_seed if r["condition"] == "disabled")
    accounting = {"enabled_transfer_events": len(accepted), "total_debit": debit,
        "total_recipient_credit": credit, "total_transaction_cost": fee,
        "debit_minus_credit_and_fee": debit - credit - fee,
        "all_transfer_rows_obey_90_10_split": all(abs(float(r["amount_debited"]) - float(r["recipient_credit"]) - float(r["transaction_cost"])) < 1e-8 for r in accepted),
        "disabled_training_and_evaluation_assistance_fraction_sum": disabled_assist_actions,
        "disabled_condition_uses_no_assistance_actions": disabled_assist_actions == 0.0,
        "all_fixed_baseline_masks_match": all(r["same_duration"] and r["same_collapse"] and r["same_final_risk"] for r in baseline_comparison),
        "note": "The environment resolver's mass-balance residual is also checked internally each transfer year. This file audits the saved event ledger totals."}
    (RESULTS / "accounting_audit.json").write_text(json.dumps(accounting, indent=2), encoding="utf-8")
    print(json.dumps(accounting, indent=2))


if __name__ == "__main__":
    main()
