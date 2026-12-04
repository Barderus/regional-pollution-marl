"""Create auditable per-evaluation metrics from saved annual regional traces."""

import argparse
import csv
import json
import os
from collections import defaultdict


REGION_ORDER = ("Northeast", "Midwest", "South", "West")


def summarize(results_directory):
    trace_path = os.path.join(results_directory, "evaluation_trajectories.csv")
    output_path = os.path.join(results_directory, "evaluation_outcomes_extended.csv")
    if os.path.exists(output_path):
        raise FileExistsError("Extended output exists; refusing to overwrite it")
    groups = defaultdict(list)
    keys = ("policy_type", "algorithm", "reward_mode", "training_seed", "evaluation_seed")
    with open(trace_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for group_key, rows in groups.items():
        rows.sort(key=lambda row: (int(row["year"]), REGION_ORDER.index(row["region"])))
        final_year = max(int(row["year"]) for row in rows)
        final_rows = [row for row in rows if int(row["year"]) == final_year]
        by_region = {row["region"]: row for row in final_rows}
        first = rows[0]
        assistance_actions = sum(row["action"].startswith("assist_") for row in rows)
        transfer_amount = recipient_credit = transfer_fees = 0.0
        accepted_transfers = 0
        seen_years = set()
        for row in rows:
            year = int(row["year"])
            if year in seen_years:
                continue
            # The same annual transfer ledger is repeated once per region in the trace.
            seen_years.add(year)
            for transfer in json.loads(row["assistance_ledger"]):
                if transfer["accepted"]:
                    accepted_transfers += 1
                    transfer_amount += float(transfer["amount"])
                    recipient_credit += float(transfer["recipient_credit"])
                    transfer_fees += float(transfer["transaction_cost"])
        collapsed_years = []
        for region in REGION_ORDER:
            collapsed_years.append(next((int(row["year"]) for row in rows
                                         if row["region"] == region and row["regional_collapsed"] == "True"), None))
        final_risks = [float(by_region[name]["regional_risk"]) for name in REGION_ORDER]
        out = dict(zip(keys, group_key))
        out.update({
            "years_completed": final_year,
            "final_global_risk": float(final_rows[0]["global_risk"]),
            "peak_global_risk": max(float(row["global_risk"]) for row in rows),
            "final_regional_risks": json.dumps(final_risks),
            "final_EDI_by_region": json.dumps([float(by_region[name]["EDI"]) for name in REGION_ORDER]),
            "final_currency_by_region": json.dumps([float(by_region[name]["currency"]) for name in REGION_ORDER]),
            "regional_collapse_years": json.dumps(collapsed_years),
            "global_collapsed": final_rows[0]["global_collapsed"],
            "final_CO2_ppm": float(final_rows[0]["CO2_ppm"]),
            "peak_CO2_ppm": max(float(row["CO2_ppm"]) for row in rows),
            "final_mean_PM2.5_ug_m3": sum(float(by_region[name]["PM2.5_ug_m3"]) for name in REGION_ORDER) / 4,
            "final_mean_nitrate_mg_N_L": sum(float(by_region[name]["nitrate_mg_N_L"]) for name in REGION_ORDER) / 4,
            "final_mean_lead_total_kg": sum(float(by_region[name]["lead_total_kg"]) for name in REGION_ORDER) / 4,
            "cumulative_gross_income": sum(float(row["gross_income"]) for row in rows),
            "development_spending": sum(float(row["development_spending"]) for row in rows),
            "mitigation_spending": sum(float(row["mitigation_spending"]) for row in rows),
            "preparedness_spending": sum(float(row["preparedness_spending"]) for row in rows),
            "assistance_action_count": assistance_actions,
            "accepted_transfer_count": accepted_transfers,
            "transfer_amount": transfer_amount,
            "recipient_credit": recipient_credit,
            "transfer_fees": transfer_fees,
        })
        output.append(out)
    with open(output_path, "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader(); writer.writerows(output)
    print(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_directory")
    args = parser.parse_args()
    summarize(args.results_directory)


if __name__ == "__main__":
    main()
