import csv, gzip, io, re, urllib.request
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

BASE = 'https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/'
OUT = Path(r'C:\Users\Barderus_Legion\Documents\Codex\2026-11-26\i\outputs')
START, END = 2000, 2024
REGION = {
 'CT':'Northeast','ME':'Northeast','MA':'Northeast','NH':'Northeast','RI':'Northeast','VT':'Northeast','NJ':'Northeast','NY':'Northeast','PA':'Northeast',
 'IL':'Midwest','IN':'Midwest','MI':'Midwest','OH':'Midwest','WI':'Midwest','IA':'Midwest','KS':'Midwest','MN':'Midwest','MO':'Midwest','NE':'Midwest','ND':'Midwest','SD':'Midwest',
 'DE':'South','FL':'South','GA':'South','MD':'South','NC':'South','SC':'South','VA':'South','DC':'South','WV':'South','AL':'South','KY':'South','MS':'South','TN':'South','AR':'South','LA':'South','OK':'South','TX':'South',
 'AZ':'West','CO':'West','ID':'West','MT':'West','NV':'West','NM':'West','UT':'West','WY':'West','AK':'West','CA':'West','HI':'West','OR':'West','WA':'West'
}
STATE_NAME = dict(zip(
 ['Alabama','Alaska','Arizona','Arkansas','California','Colorado','Connecticut','Delaware','District of Columbia','Florida','Georgia','Hawaii','Idaho','Illinois','Indiana','Iowa','Kansas','Kentucky','Louisiana','Maine','Maryland','Massachusetts','Michigan','Minnesota','Mississippi','Missouri','Montana','Nebraska','Nevada','New Hampshire','New Jersey','New Mexico','New York','North Carolina','North Dakota','Ohio','Oklahoma','Oregon','Pennsylvania','Rhode Island','South Carolina','South Dakota','Tennessee','Texas','Utah','Vermont','Virginia','Washington','West Virginia','Wisconsin','Wyoming'],
 ['AL','AK','AZ','AR','CA','CO','CT','DE','DC','FL','GA','HI','ID','IL','IN','IA','KS','KY','LA','ME','MD','MA','MI','MN','MS','MO','MT','NE','NV','NH','NJ','NM','NY','NC','ND','OH','OK','OR','PA','RI','SC','SD','TN','TX','UT','VT','VA','WA','WV','WI','WY']))
TYPES = ['Drought','Flood','Hurricane','Tornado','Wildfire','Winter storm']
def event_type(s):
 s=s.lower()
 if 'drought' in s: return 'Drought'
 if 'flood' in s or 'flash flood' in s: return 'Flood'
 if 'hurricane' in s or 'tropical storm' in s or 'typhoon' in s: return 'Hurricane'
 if 'tornado' in s: return 'Tornado'
 if 'wildfire' in s or 'fire' == s: return 'Wildfire'
 if any(x in s for x in ('winter storm','winter weather','ice storm','blizzard','heavy snow','extreme cold','lake-effect snow','snow')): return 'Winter storm'
 return None
def damage(s):
 s=(s or '').strip().upper()
 m=re.match(r'^([0-9,.]+)\s*([KMB])?$',s)
 if not m: return 0.0
 return float(m.group(1).replace(',','')) * {'K':1e3,'M':1e6,'B':1e9,None:1}.get(m.group(2),1)
class Links(HTMLParser):
 def __init__(self): super().__init__(); self.files=[]
 def handle_starttag(self,tag,attrs):
  if tag=='a':
   d=dict(attrs); h=d.get('href','')
   if h.startswith('StormEvents_details-ftp_v1.0_d') and h.endswith('.csv.gz'): self.files.append(h)
html=urllib.request.urlopen(BASE,timeout=60).read().decode('latin1')
p=Links(); p.feed(html)
byyear=defaultdict(list)
for f in p.files:
 m=re.search(r'_d(\d{4})_c(\d{8})',f)
 if m and START<=int(m.group(1))<=END: byyear[int(m.group(1))].append((m.group(2),f))
chosen={y:max(v)[1] for y,v in byyear.items()}
print('years',sorted(chosen), flush=True)
# Aggregate each episode-region-hazard, so multiple county reports within an episode do not count as separate events.
agg=defaultdict(lambda: [0,0,0.0,set()])
for y in sorted(chosen):
 url=BASE+chosen[y]; print('processing',y,chosen[y],flush=True)
 response=urllib.request.urlopen(url,timeout=120)
 gz=gzip.GzipFile(fileobj=response)
 text=io.TextIOWrapper(gz,encoding='latin1',newline='')
 reader=csv.DictReader(text)
 for row in reader:
  typ=event_type(row.get('EVENT_TYPE',''))
  state=(row.get('STATE') or '').strip().title()
  region=REGION.get(STATE_NAME.get(state,state))
  if not typ or not region: continue
  key=(typ,region,row.get('EPISODE_ID',''),int(row.get('YEAR') or y))
  a=agg[key]
  a[0]+=int(float(row.get('DEATHS_DIRECT') or 0))+int(float(row.get('DEATHS_INDIRECT') or 0))
  a[1]+=int(float(row.get('INJURIES_DIRECT') or 0))+int(float(row.get('INJURIES_INDIRECT') or 0))
  a[2]+=damage(row.get('DAMAGE_PROPERTY'))+damage(row.get('DAMAGE_CROPS'))
  a[3].add(row.get('STATE','').strip().title())
response.close()
eligible=[]
for (typ,region,episode,year),(deaths,injuries,dmg,states) in agg.items():
 if deaths>=1 or injuries>=100 or dmg>=100_000_000:
  eligible.append((typ,region,episode,year,deaths,injuries,dmg,';'.join(sorted(states))))
OUT.mkdir(parents=True,exist_ok=True)
with (OUT/'catastrophe_historical_events.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f); w.writerow(['hazard','region','episode_id','year','deaths','injuries','reported_property_plus_crop_damage_nominal_usd','states'])
 w.writerows(sorted(eligible,key=lambda x:(x[0],x[1],x[3],x[2])))
counts=defaultdict(int)
for row in eligible: counts[(row[0],row[1])]+=1
regions=['Northeast','Midwest','South','West']
with (OUT/'regional_catastrophe_frequencies.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f); w.writerow(['hazard','region','qualifying_episode_region_count_2000_2024','annualized_count_per_year','period_years','event_definition'])
 for t in TYPES:
  for r in regions:
   n=counts[(t,r)]; w.writerow([t,r,n,f'{n/(END-START+1):.6f}',END-START+1,'episode-region with >=1 death OR >=100 injuries OR >=$100M reported nominal combined property/crop loss'])
with (OUT/'regional_catastrophe_probabilities.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f); w.writerow(['hazard','Northeast','Midwest','South','West','basis'])
 for t in TYPES:
  total=sum(counts[(t,r)] for r in regions)
  vals=[counts[(t,r)]/total if total else '' for r in regions]
  w.writerow([t,*[f'{x:.6f}' if x!='' else '' for x in vals],'normalized NOAA severe-weather episode-region counts; conditional among listed regions'])
typeepisodes={t:set(x[2] for x in eligible if x[0]==t) for t in TYPES}
typecounts={t:len(typeepisodes[t]) for t in TYPES}
total=sum(typecounts.values())
with (OUT/'catastrophe_type_probabilities.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f); w.writerow(['hazard','qualifying_episode_region_count','conditional_probability_among_NOAA_weather_types','basis'])
 for t in TYPES: w.writerow([t,typecounts[t],f'{typecounts[t]/total:.6f}' if total else '', 'normalized unique national NOAA episodes by hazard; eligible if any region meets event rule'])
with (OUT/'catastrophe_joint_probabilities.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f); w.writerow(['hazard','region','joint_probability_among_NOAA_weather_types'])
 for t in TYPES:
  regional_total=sum(counts[(t,rr)] for rr in regions)
  p_region=counts[(t,r)]/regional_total if regional_total else 0
  w.writerow([t,r,f'{(typecounts[t]/total)*p_region:.6f}' if total and regional_total else ''])
print('eligible records',len(eligible),'unique episodes',len(set(x[2] for x in eligible)))
for t in TYPES: print(t,typecounts[t],[counts[(t,r)] for r in regions])
