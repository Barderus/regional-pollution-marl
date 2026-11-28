import pandas as pd
d = pd.read_csv('work/SAGDP2__ALL_AREAS_1997_2025.csv', dtype={'GeoFIPS': str})
d['GeoFIPS'] = d.GeoFIPS.str.strip().str.strip('"')
u = d[d.GeoFIPS.str.startswith('00000')]
codes = [34,35,36,50,59,68,75,82]
print(u[u.LineCode.isin(codes)][['LineCode','Description','2022']].to_string(index=False))
print('service_gdp_millions',u[u.LineCode.isin(codes)]['2022'].sum())
print('services_capex_billions',sum([178.6,164.8,134.9,118.3,109.4,49.3,45.0,40.0,37.7,30.9,26.6,25.4,10.0]))
print('ag_capex_billions',19.1+7.8+19.0+6.0+0.84)
