import csv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "work" / "SAGDP.zip"
OUT = ROOT / "outputs" / "regional_gdp_by_industry_2025.csv"

REGIONS = {
    "Northeast": set("CT ME MA NH RI VT NY NJ PA".split()),
    "Midwest": set("IN IL IA KS MI MN MO NE ND OH SD WI".split()),
    "South": set("DE MD DC VA WV KY TN NC SC GA FL AL MS AR LA OK TX".split()),
    "West": set("AK AZ CA CO HI ID MT NV NM OR UT WA WY".split()),
}
FIPS_TO_ABBR = {
    "01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT","10":"DE","11":"DC","12":"FL","13":"GA","15":"HI","16":"ID","17":"IL","18":"IN","19":"IA","20":"KS","21":"KY","22":"LA","23":"ME","24":"MD","25":"MA","26":"MI","27":"MN","28":"MS","29":"MO","30":"MT","31":"NE","32":"NV","33":"NH","34":"NJ","35":"NM","36":"NY","37":"NC","38":"ND","39":"OH","40":"OK","41":"OR","42":"PA","44":"RI","45":"SC","46":"SD","47":"TN","48":"TX","49":"UT","50":"VT","51":"VA","53":"WA","54":"WV","55":"WI","56":"WY"
}
YEARS = ["2020", "2024", "2025"]
INDUSTRIES = {
    1:"All industry total", 2:"Private industries", 3:"Agriculture, forestry, fishing and hunting", 6:"Mining, quarrying, and oil and gas extraction", 10:"Utilities", 11:"Construction", 12:"Manufacturing", 34:"Wholesale trade", 35:"Retail trade", 36:"Transportation and warehousing", 45:"Information", 50:"Finance, insurance, real estate, rental, and leasing", 59:"Professional and business services", 68:"Educational services, health care, and social assistance", 75:"Arts, entertainment, recreation, accommodation, and food services", 82:"Other services, except government", 83:"Government and government enterprises"
}

with zipfile.ZipFile(ZIP) as z:
    member = "SAGDP2__ALL_AREAS_1997_2025.csv"
    with z.open(member) as f:
        rows = csv.DictReader((line.decode("utf-8-sig") for line in f))
        aggregate = {}
        descriptions = {}
        for r in rows:
            geo = r["GeoFIPS"].strip().strip('"')
            # State and DC FIPS codes only, excluding US and territories.
            if len(geo) != 5 or geo[:2] not in FIPS_TO_ABBR:
                continue
            abbr = FIPS_TO_ABBR[geo[:2]]
            region = next((name for name, members in REGIONS.items() if abbr in members), None)
            if region is None:
                continue
            try:
                code = int(float(r["LineCode"]))
            except (ValueError, TypeError):
                continue
            if code not in INDUSTRIES:
                continue
            descriptions[code] = r["Description"].strip()
            for year in YEARS:
                value = r[year].strip()
                if value in {"", "(D)", "(NA)", "(L)"}:
                    continue
                aggregate[(region, code, year)] = aggregate.get((region, code, year), 0.0) + float(value)

with OUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["census_region", "industry_line_code", "industry", "year", "value_added_millions_current_usd", "source", "notes"])
    for region in REGIONS:
        for code, industry in INDUSTRIES.items():
            for year in YEARS:
                val = aggregate.get((region, code, year))
                if val is not None:
                    writer.writerow([region, code, industry, year, round(val, 1), "BEA SAGDP2 state GDP-by-industry table", "Sum of state and DC current-dollar value added; nominal; Census region mapping; GDP is not investment"])
print(OUT)
