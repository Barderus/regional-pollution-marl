"""Rebuild the NOAA/NCEI historical geophysical event summary.

Uses the public NOAA HazEL API (no API key). Counts are catalog records under
the database's event-specific selection rules, not exposure-adjusted rates.
Run from the projectless workspace root with Python 3 and requests installed.
"""
from __future__ import annotations

import csv
import requests
from collections import defaultdict
from pathlib import Path

BASE = "https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1"
START, END = 1900, 2025
OUT = Path("outputs/historical_geophysical_counts_1900_2025.csv")

REGIONS = {
    **dict.fromkeys("CT ME MA NH RI VT NY NJ PA".split(), "Northeast"),
    **dict.fromkeys("IN IL IA KS MI MN MO NE ND OH SD WI".split(), "Midwest"),
    **dict.fromkeys("DE MD DC VA WV KY TN NC SC GA FL AL MS AR LA OK TX".split(), "South"),
    **dict.fromkeys("AK AZ CA CO HI ID MT NV NM OR UT WA WY".split(), "West"),
}


def all_items(endpoint: str, params: dict) -> list[dict]:
    session = requests.Session()
    first = session.get(f"{BASE}/{endpoint}", params={**params, "page": 1}, timeout=60)
    first.raise_for_status()
    payload = first.json()
    items = list(payload["items"])
    for page in range(2, payload.get("totalPages", 1) + 1):
        response = session.get(f"{BASE}/{endpoint}", params={**params, "page": page}, timeout=60)
        response.raise_for_status()
        items.extend(response.json()["items"])
    return items


def main() -> None:
    quakes = all_items("earthquakes", {"minYear": START, "maxYear": END, "country": "USA"})
    volcanoes = all_items("volcanoes", {"minYear": START, "maxYear": END, "country": "United States"})
    runups = all_items("tsunamis/runups", {"country": "USA"})

    valid_runups = [
        r for r in runups
        if START <= int(r.get("year") or 0) <= END
        and r.get("publish")
        and str(r.get("doubtful", "")).lower() != "y"
    ]
    impact_events: dict[int, list[dict]] = defaultdict(list)
    region_events: dict[str, set[int]] = defaultdict(set)
    for r in valid_runups:
        if (r.get("deathsAmountOrder") or 0) > 0 or (r.get("damageAmountOrder") or 0) > 0:
            event_id = int(r["tsunamiEventId"])
            impact_events[event_id].append(r)
            region = REGIONS.get(r.get("area"), "Unassigned")
            region_events[region].add(event_id)

    quake_region_counts = defaultdict(int)
    for q in quakes:
        quake_region_counts[REGIONS.get(q.get("area"), "Unassigned")] += 1
    volcano_west = sum(
        1 for v in volcanoes
        if v.get("location") != "Mariana Is-C Pacific"
    )
    volcano_outside = len(volcanoes) - volcano_west

    rows = []
    def add(hazard, geography, count, criteria, note=""):
        source_map = {
            "Earthquake": "https://www.ncei.noaa.gov/products/natural-hazards/tsunamis-earthquakes-volcanoes/earthquakes; https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1/earthquakes",
            "Volcanic eruption": "https://www.ncei.noaa.gov/products/natural-hazards/tsunamis-earthquakes-volcanoes/volcanoes; https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1/volcanoes",
            "Tsunami": "https://www.ncei.noaa.gov/products/natural-hazards/tsunamis-earthquakes-volcanoes/tsunamis/global-historical-data; https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1/tsunamis/runups",
        }
        rows.append({
            "hazard": hazard,
            "geography": geography,
            "time_window": f"{START}-{END}",
            "qualifying_event_count": count,
            "average_records_per_year": f"{count / (END - START + 1):.3f}",
            "selection_criteria": criteria,
            "coverage_note": note,
            "source_url": source_map[hazard],
        })

    qrule = "NOAA NCEI Significant Earthquake Database criteria: death; moderate damage (about USD 1 million or more); magnitude 7.5+; MMI X+; or tsunami generated"
    add("Earthquake", "United States (including states/territories represented by NOAA)", len(quakes), qrule,
        "Archived significant records, not only events with recorded damage; one record had no state assignment")
    for region in ("Northeast", "Midwest", "South", "West"):
        add("Earthquake", f"{region} Census region", quake_region_counts[region], "Same NOAA significant-earthquake selection", "State/area mapped to Census region")

    vrule = "NOAA NCEI Significant Volcanic Eruption Database criteria: fatality; moderate damage (about USD 1 million or more); VEI 6+; tsunami; or major-earthquake association"
    add("Volcanic eruption", "United States (including U.S.-linked territories)", len(volcanoes), vrule,
        "Significant database records, not unique eruption episodes; multiple records/phases can belong to one episode")
    add("Volcanic eruption", "West Census region states (AK CA HI OR WA WY)", volcano_west, vrule,
        f"{volcano_outside} additional record(s) are in Mariana Islands, outside the four Census regions")

    trule = "Distinct NOAA source-event IDs with a published, non-doubtful U.S. runup carrying any nonzero NOAA death or damage ordinal"
    add("Tsunami", "United States runup observations (national distinct source events)", len(impact_events), trule,
        "Any recorded death/damage code; not a dollar-loss threshold; observation-site based")
    for region in ("Northeast", "Midwest", "South", "West"):
        add("Tsunami", f"{region} Census region", len(region_events[region]), trule,
            "Regional counts overlap when one source event affected multiple regions")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Earthquakes={len(quakes)}; volcano records={len(volcanoes)}; tsunami source events with US impact codes={len(impact_events)}")


if __name__ == "__main__":
    main()
