"""Follow-up reward-scale experiments for local/mixed credit and IDQN/MAPPO.

Uses the same frozen Study 3 v2 environment and frozen calibration scales from
marl_reward_scale_learning_20261128_121601/settings.json. New results are saved
in a fresh folder; prior outputs are never replaced.
"""
from __future__ import annotations
import csv,json,random,statistics,time
from datetime import datetime
from pathlib import Path
from collections import Counter
import numpy as np
from study_3_pollutant_dynamics.agents import TabularQLearner
from study_3_pollutant_dynamics.dqn_agent import DQNAgent
from study_3_pollutant_dynamics.ppo_agent import PPOAgent
from study_3_pollutant_dynamics.mappo_agent import MAPPOAgent
from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.rl_formulation_v2 import make_reward_function_v2,make_state_encoder_v2
from study_3_pollutant_dynamics.run_training import _make_environment_v2,PPO_SETTINGS,DQN_SETTINGS
from study_3_pollutant_dynamics.train import save_q_table
from study_3_pollutant_dynamics.marl_controlled_learning_experiment import baseline_action

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT/'results'/'marl_reward_scale_learning_20261128_121601'
OUT=ROOT/'results'/f'marl_reward_scale_followup_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
SEEDS=(11,23,37); EVAL_SEEDS=tuple(100000+x for x in SEEDS); CALIBRATION_SEEDS=(200011,200023,200037)
FORMULATIONS=('original','normalized_p95','normalized_p95_abs025')
POLICIES=('maintain','development_only','prevention_only','cleanup_only','balanced_mitigation','threshold_based')
ENV={'episode_years':40,'income_retention_fraction':.6,'local_pollution_scenario':'reference','co2_external_condition':'adverse'}
GAMMA=.95; EPISODES=1000; MIX=.7

def csvout(path,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with path.open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
def envnew(seed=None):
 _,e=_make_environment_v2('reference',ENV);o=e.reset(seed) if seed is not None else None;return e,o
def terms(o,n,info):
 return {'de':[b['EDI']-a['EDI'] for a,b in zip(o,n)],'dr':[b['regional_risk']-a['regional_risk'] for a,b in zip(o,n)],
  'rr':[b['regional_risk'] for b in n],'dg':n[0]['global_risk']-o[0]['global_risk'],'gr':n[0]['global_risk'],
  'rc':[bool(info['regional_collapse'][i]['collapsed']) and bool(o[i]['active']) for i in range(len(o))],
  'gc':bool(info['global_collapse']['collapsed'])}
def reward_components(o,n,info,mode,form,scales):
 x=terms(o,n,info);nn=len(o); norm=form!='original';ab=form=='normalized_p95_abs025'
 es=scales['edi_change'] if norm else 1.;rs=scales['regional_risk_change'] if norm else 1.;gs=scales['global_risk_change'] if norm else 1.
 local=[];parts=[]
 for i in range(nn):
  c={'economic_edi_change':x['de'][i]/es,'regional_risk_change':-x['dr'][i]/rs,
     'regional_collapse_penalty':-10.*x['rc'][i], 'global_collapse_penalty':-20.*x['gc'],
     'regional_absolute_risk_penalty':-.25*x['rr'][i] if ab else 0.}
  local.append(sum(c.values()));parts.append(c)
 shared_parts={k:statistics.mean(p[k] for p in parts) for k in parts[0]}
 shared_parts['global_risk_change']=-x['dg']/gs
 shared_parts['global_absolute_risk_penalty']=-.25*x['gr'] if ab else 0.
 shared=sum(shared_parts.values())
 if mode=='local':rew=local; weight_local=1.;weight_global=0.
 elif mode=='global':rew=[shared]*nn;weight_local=1.;weight_global=1.
 elif mode=='mixed':rew=[MIX*local[i]+(1-MIX)*shared for i in range(nn)];weight_local=MIX;weight_global=1-MIX
 else:raise ValueError(mode)
 mean_parts={k:weight_local*statistics.mean(p[k] for p in parts) for k in parts[0]}
 for k in ('global_risk_change','global_absolute_risk_penalty'):mean_parts[k]=weight_global*shared_parts[k]
 return rew,mean_parts

def reward_fn(mode,form,scales):
 if form=='original':return make_reward_function_v2(mode,pollution_weight=1.,mixed_local_weight=MIX,regional_collapse_penalty=10.,global_collapse_penalty=20.)
 return lambda o,a,i,n:reward_components(o,n,i,mode,form,scales)[0]
def train(algorithm,mode,form,seed,scales):
 import torch
 torch.set_num_threads(1);rng=random.Random(seed);e,_=envnew();encoder=make_state_encoder_v2(e.state_bin_edges)
 if algorithm=='iql':agents=[TabularQLearner(len(ACTION_NAMES_V2),seed*10+i,.2,GAMMA,1.) for i in range(4)]
 elif algorithm=='idqn':agents=[DQNAgent(len(e.state_bin_edges),len(ACTION_NAMES_V2),seed*10+i,DQN_SETTINGS['learning_rate'],GAMMA,1.,DQN_SETTINGS['replay_buffer_size'],DQN_SETTINGS['batch_size'],DQN_SETTINGS['learning_starts'],DQN_SETTINGS['train_frequency'],DQN_SETTINGS['target_update_frequency'],DQN_SETTINGS['hidden_size']) for i in range(4)]
 elif algorithm=='ippo':
  enc=lambda o:e.encode_agent_observation(o);q=PPO_SETTINGS
  agents=[PPOAgent(len(e.state_bin_edges),len(ACTION_NAMES_V2),seed*10+i,q['learning_rate'],GAMMA,q['gae_lambda'],q['clip_ratio'],q['entropy_coefficient'],q['value_coefficient'],q['update_epochs'],q['minibatch_size'],q['hidden_size'],enc) for i in range(4)]
 elif algorithm=='mappo':
  q=PPO_SETTINGS;agents=[MAPPOAgent(len(e.state_bin_edges),4,len(ACTION_NAMES_V2),seed*10,q['learning_rate'],GAMMA,q['gae_lambda'],q['clip_ratio'],q['entropy_coefficient'],q['value_coefficient'],q['update_epochs'],q['minibatch_size'],q['hidden_size'])]
 start=time.perf_counter();hist=[];decay=.05**(1/EPISODES);rf=reward_fn(mode,form,scales)
 for ep in range(1,EPISODES+1):
  if algorithm in ('iql','idqn'):
   eps=agents[0].epsilon
   for a in agents:a.epsilon=eps
  epseed=rng.randrange(1_000_000);o=e.reset(epseed);done=False;total=[0.]*4;comp=Counter();ac=Counter();steps=0
  while not done:
   masks=e.get_action_masks()
   if algorithm=='mappo':
    numeric=[e.encode_agent_observation(x) for x in o];active=[bool(x['active']) for x in o]
    states,ids,lps,vals,ms=agents[0].act(numeric,masks); acts=[e.action_names[j] for j in ids]
   else:
    if algorithm=='iql':states=[tuple(encoder(x)) for x in o]
    else:states=[tuple(e.encode_agent_observation(x)) for x in o]
    if algorithm=='ippo':decisions=[a.act(o[i],masks[i]) for i,a in enumerate(agents)];ids=[d[1] for d in decisions]
    else:ids=[a.select_action(states[i],valid_actions=masks[i]) for i,a in enumerate(agents)]
    acts=[e.action_names[j] for j in ids]
   n,term,trunc,info=e.step(acts);rs,parts=reward_components(o,n,info,mode,form,scales);done=term or trunc
   for k,v in parts.items():comp[k]+=v
   if algorithm=='mappo':agents[0].remember(states,ids,rs,lps,vals,ms,active,done)
   else:
    nm=[None]*4 if done else e.get_action_masks()
    for i,a in enumerate(agents):
     if algorithm=='iql':a.update(states[i],ids[i],rs[i],tuple(encoder(n[i])),done,nm[i])
     elif algorithm=='idqn':a.update(states[i],ids[i],rs[i],tuple(e.encode_agent_observation(n[i])),done,nm[i])
     elif algorithm=='ippo':
      st,ai,lp,v,mask=decisions[i];a.remember(st,ai,rs[i],lp,v,done,mask)
   for i,a in enumerate(acts):ac[a]+=1;total[i]+=rs[i]
   o=n;steps+=1
  if algorithm in ('iql','idqn'):
   for a in agents:a.decay_epsilon(decay,.05)
  elif algorithm=='ippo':
   for a in agents:a.update()
  else:agents[0].update()
  row={'algorithm':algorithm,'reward_mode':mode,'formulation':form,'training_seed':seed,'episode':ep,'episode_seed':epseed,
    'episode_years':steps,'global_collapsed':bool(info['global_collapse']['collapsed']),
    'mean_cumulative_reward_per_region':statistics.mean(total),
    'mitigation_action_fraction':sum(c for a,c in ac.items() if a.startswith('mitigate_'))/(4*steps),
    'development_action_fraction':sum(c for a,c in ac.items() if a.startswith('develop_'))/(4*steps),
    **{f'reward_component_{k}':v for k,v in comp.items()}}
  hist.append(row)
  if ep%100==0:print(algorithm,mode,form,seed,ep,round(statistics.mean(z['mean_cumulative_reward_per_region'] for z in hist[-100:]),3),flush=True)
 return agents,e,hist,time.perf_counter()-start

def evaluate(algorithm,agents,seed,mode,form,scales,train_seed):
 e,o=envnew(seed);tr=[];comps=Counter();acs=[Counter() for _ in e.regions];sust=0;done=False
 while not done:
  masks=e.get_action_masks()
  if algorithm=='mappo':ids=agents[0].select_actions([e.encode_agent_observation(x) for x in o],masks,True)
  elif algorithm=='ippo':ids=[a.select_action(o[i],True,masks[i]) for i,a in enumerate(agents)]
  else:
   encoder=make_state_encoder_v2(e.state_bin_edges)
   states=[tuple(encoder(x)) if algorithm=='iql' else tuple(e.encode_agent_observation(x)) for x in o]
   ids=[a.select_action(states[i],greedy=True,valid_actions=masks[i]) if algorithm=='iql' else a.select_action(states[i],greedy=True,valid_actions=masks[i]) for i,a in enumerate(agents)]
  acts=[e.action_names[j] for j in ids];n,term,trunc,info=e.step(acts);_,cc=reward_components(o,n,info,mode,form,scales)
  for k,v in cc.items():comps[k]+=v
  for i,a in enumerate(acts):acs[i][a]+=1
  sust+=int(info['global_risk']<.65 and all(x<.75 for x in info['regional_risk']) and not any(z['collapsed'] for z in info['regional_collapse']))
  for i,x in enumerate(info['regional_economy']):tr.append({'algorithm':algorithm,'reward_mode':mode,'formulation':form,'training_seed':train_seed,'evaluation_seed':seed,'year':info['step'],'region':e.regions[i],'action':acts[i],'EDI':x['EDI'],'currency':x['currency'],'PM2.5_ug_m3':info['stocks']['PM2.5'][i],'CO2_ppm':info['stocks']['CO2'],'nitrate_mg_N_L':1000*info['stocks']['Nitrate-N'][i]/e.config.nitrate['water_volume_m3'],'lead_total_kg':info['stocks']['Lead'][i],'regional_risk':info['regional_risk'][i],'global_risk':info['global_risk'],'regional_collapsed':info['regional_collapse'][i]['collapsed'],'global_collapsed':info['global_collapse']['collapsed']})
  o=n;done=term or trunc
 final=info;years=len(set(x['year'] for x in tr));actions=[x['action'] for x in tr];edi=[x['EDI'] for x in tr if x['year']==years]
 summ={'algorithm':algorithm,'reward_mode':mode,'formulation':form,'training_seed':train_seed,'evaluation_seed':seed,'years':years,
  'global_collapsed':bool(final['global_collapse']['collapsed']),'global_collapse_year':next((y for y in range(1,years+1) if any(x['global_collapsed'] for x in tr if x['year']==y)),None),
  'regional_collapse_rate':statistics.mean([bool(x['collapsed']) for x in final['regional_collapse']]),'final_mean_EDI':statistics.mean(edi),
  'peak_global_risk':max(x['global_risk'] for x in tr),'final_global_risk':final['global_risk'],
  'mitigation_action_fraction':sum(a.startswith('mitigate_') for a in actions)/len(actions),'development_action_fraction':sum(a.startswith('develop_') for a in actions)/len(actions),
  'sustainable_state_coverage':sust/years,'reward_component_sums':json.dumps(dict(comps),sort_keys=True),**{f'eval_{k}':v for k,v in comps.items()},
  'action_counts_by_region':json.dumps([dict(x) for x in acs],sort_keys=True)}
 return summ,tr

def main():
 import torch
 torch.set_num_threads(1)
 OUT.mkdir(parents=True,exist_ok=False)
 settings=json.loads((PREVIOUS/'settings.json').read_text());scales=settings['normalization_scales'];
 settings2={'environment':'frozen Study 3 v2 adverse external CO2, local reference, 40y','calibration_scales_frozen_from':str(PREVIOUS/'settings.json'),
 'calibration_seeds':CALIBRATION_SEEDS,'evaluation_seeds':EVAL_SEEDS,'training_seeds':SEEDS,'episodes':EPISODES,'gamma':GAMMA,
 'followup_scope':{'iql_ippo_modes':['local','mixed'],'idqn_mappo_modes':['local','global','mixed']},'formulations':FORMULATIONS,
 'algorithms':['iql','ippo','idqn','mappo'],'environment_modified':False}
 (OUT/'settings.json').write_text(json.dumps(settings2,indent=2),encoding='utf8')
 histories=[];sums=[];trajectories=[];timings=[]
 runs=[]
 for alg in ('iql','ippo'):
  for mode in ('local','mixed'):
   for form in FORMULATIONS:runs.extend((alg,mode,form,s) for s in SEEDS)
 for alg in ('idqn','mappo'):
  for mode in ('local','global','mixed'):
   for form in FORMULATIONS:runs.extend((alg,mode,form,s) for s in SEEDS)
 for alg,mode,form,seed in runs:
  print('START',alg,mode,form,seed,flush=True)
  agents,e,h,elapsed=train(alg,mode,form,seed,scales)
  histories.extend(h);timings.append({'algorithm':alg,'reward_mode':mode,'formulation':form,'training_seed':seed,'episodes':EPISODES,'seconds':elapsed,'episodes_per_second':EPISODES/elapsed})
  ed=EVAL_SEEDS[SEEDS.index(seed)];ss,tr=evaluate(alg,agents,ed,mode,form,scales,seed);ss['training_seconds']=elapsed;sums.append(ss);trajectories.extend(tr)
  md=OUT/'models'/alg/mode/form/f'seed_{seed}';md.mkdir(parents=True,exist_ok=True)
  for i,a in enumerate(agents):
   if alg=='iql':save_q_table(a,str(md/f'region_{i}.json'))
   else:a.save(str(md/f'region_{i}.pt'))
  print('DONE',alg,mode,form,seed,round(elapsed,1),'s collapse=',ss['global_collapsed'],'EDI=',round(ss['final_mean_EDI'],2),flush=True)
  # Incremental persistence makes interruptions recoverable.
  csvout(OUT/'evaluation_summary.csv',sums);csvout(OUT/'training_times.csv',timings)
  csvout(OUT/'training_history.csv',histories);csvout(OUT/'evaluation_trajectories.csv',trajectories)
 print('SAVED',OUT,flush=True)
if __name__=='__main__':main()
