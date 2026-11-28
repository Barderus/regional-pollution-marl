import re
import csv
import pandas as pd
import sys
sys.path.insert(0, 'work/pydeps')
import openpyxl

OUT = 'outputs'

def sector(code):
    c = re.sub(r'\D', '', str(code or ''))
    if len(c) < 2 or c[:2] == '92':
        return None
    p = c[:2]
    if p == '11': return 'Agriculture'
    if p in {'31','32','33'}: return 'Manufacturing'
    if p in {'21','22'}: return 'Energy'
    if p == '51': return 'Technology/information'
    if p in {'23','42','43','44','45','46','47','48','49','52','53','54','55','56','61','62','71','72','81'}:
        return 'Services/residual'
    return None

bea = pd.read_csv('work/SAGDP2__ALL_AREAS_1997_2025.csv', dtype={'GeoFIPS':str})
bea['GeoFIPS'] = bea.GeoFIPS.str.strip().str.strip('"')
us = bea[bea.GeoFIPS.str.startswith('00000')].copy()
us['LineCode'] = pd.to_numeric(us.LineCode, errors='coerce')
gdp = {int(r.LineCode): float(r['2017']) for _,r in us.iterrows() if pd.notna(r['2017']) and pd.notna(r.LineCode)}
private = gdp[2]
denom_musd = {
    'Agriculture': gdp[3],
    'Manufacturing': gdp[12],
    'Energy': gdp[6] + gdp[10],
    'Technology/information': gdp[45],
    'Services/residual': private - gdp[3] - gdp[6] - gdp[10] - gdp[12] - gdp[45],
}

records=[]
def add_pollutant(path, flow_name, context, unit_name, method, year=2017):
    d=pd.read_csv(path, dtype={'SectorProducedBy':str}, low_memory=False)
    d=d[(d.Flowable.str.casefold()==flow_name.casefold()) & (d.Context.str.casefold()==context.casefold()) & (pd.to_numeric(d.Year,errors='coerce')==year)].copy()
    for _,r in d.iterrows():
        s=sector(r.SectorProducedBy)
        if s:
            records.append({'sector':s,'pollutant':unit_name,'data_year':year,'emissions_kg_per_year':float(r.FlowAmount),'emissions_unit_scope':method,'source_naics':r.SectorProducedBy})

add_pollutant('work/cap_hap.csv','Particulate matter, ≤ 2.5μm','emission/air','PM2.5','EPA NEI/FLOWSA emissions to air')
add_pollutant('work/tri_dmr_water.csv','Nitrate compounds','emission/water','Nitrate compounds','EPA TRI/DMR reported point-source releases to water')
add_pollutant('work/grdrel.csv','Lead','emission/ground','Lead','EPA TRI reported elemental lead releases to ground; excludes lead compounds')

wb=openpyxl.load_workbook('work/ghg_detail.xlsx',read_only=True,data_only=True)
ws=wb['Main']
for flow,code,year,amount in ws.iter_rows(min_row=2,values_only=True):
    if str(flow).casefold()=='carbon dioxide' and int(year)==2017:
        s=sector(code)
        if s:
            records.append({'sector':s,'pollutant':'CO2','data_year':2017,'emissions_kg_per_year':float(amount),'emissions_unit_scope':'EPA GHG attribution model; direct/scope allocation by NAICS','source_naics':code})
wb.close()

df=pd.DataFrame(records)
agg=df.groupby(['sector','pollutant','data_year','emissions_unit_scope'],as_index=False).emissions_kg_per_year.sum()
polls=['PM2.5','CO2','Nitrate compounds','Lead']
sectors=list(denom_musd)
with open(f'{OUT}/sector_emission_intensity_comparable.csv','w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['sector','pollutant','data_year','emissions_kg_per_year','bea_value_added_million_2017_usd','kg_emissions_per_million_2017_usd_value_added','emission_scope','coverage_note'])
    for s in sectors:
        for p in polls:
            row=agg[(agg.sector==s)&(agg.pollutant==p)]
            if len(row)==0:
                continue
            r=row.iloc[0]; den=denom_musd[s]
            note={'PM2.5':'National EPA NEI 2017 source-attributed emissions to air; wildfire and other sources are assigned to NAICS by FLOWSA.',
                  'CO2':'EPA 2017 greenhouse-gas attribution; fossil/process CO2 only, not CO2e; attribution may include upstream/supply-chain shares as defined by model.',
                  'Nitrate compounds':'EPA 2017 TRI/DMR point-source releases to water only; excludes diffuse farm runoff; chemical-compound mass is not kg N.',
                  'Lead':'EPA 2017 TRI reported elemental lead releases to ground; excludes lead compounds and diffuse deposition; reporting-threshold coverage.'}[p]
            w.writerow([s,p,2017,round(r.emissions_kg_per_year,3),round(den,3),round(r.emissions_kg_per_year/den,8),r.emissions_unit_scope,note])

# Same-year investment / output comparison. ACES is employer-company coverage.
capex={
 'Agriculture':52.74+4.2, # USDA farm capital purchases + Census forestry/fishing/ag services
 'Manufacturing':314.3,
 'Energy':112.5+188.4, # Mining + Utilities
 'Technology/information':253.9,
 'Services/residual':53.7+178.6+164.8+134.9+118.3+109.4+49.3+45.0+40.0+37.7+30.9+26.6+25.4+10.0,
}
gdp22={int(r.LineCode):float(r['2022']) for _,r in us.iterrows() if pd.notna(r['2022']) and pd.notna(r.LineCode)}
private22=gdp22[2]
denom22={
 'Agriculture':gdp22[3],
 'Manufacturing':gdp22[12],
 'Energy':gdp22[6]+gdp22[10],
 'Technology/information':gdp22[45],
 'Services/residual':private22-gdp22[3]-gdp22[6]-gdp22[10]-gdp22[12]-gdp22[45],
}
with open(f'{OUT}/sector_investment_intensity.csv','w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['sector','year','capex_billions_current_usd','bea_value_added_billions_current_usd','capex_as_percent_value_added','source_scope','coverage_note'])
    notes={
      'Agriculture':'USDA 2022 farm capital-purchase categories (machinery, improvements, trucks/autos, miscellaneous capital) plus Census forestry/fishing/ag-services capex; excludes land purchases.',
      'Manufacturing':'Census ACES 2022 capital expenditure, companies with employees.',
      'Energy':'Census ACES 2022 mining + utilities capital expenditure; proxy for NAICS 21+22.',
      'Technology/information':'Census ACES 2022 Information sector capex (NAICS 51).',
      'Services/residual':'Census ACES 2022 capex for construction and residual private service NAICS groups; sum of published sectors, companies with employees.'}
    for s in sectors:
        w.writerow([s,2022,round(capex[s],2),round(denom22[s]/1000,2),round(100*capex[s]/(denom22[s]/1000),3),'Census ACES 2022 / USDA NASS 2022 divided by BEA 2022 value added',notes[s]])

print('Emissions rows:')
print(agg.pivot(index='sector',columns='pollutant',values='emissions_kg_per_year').round(0).to_string())
print('\nDenominators 2017 $M',denom_musd)
print('\nInvestment ratios')
for s in sectors: print(s,capex[s],denom22[s]/1000,100*capex[s]/(denom22[s]/1000))
