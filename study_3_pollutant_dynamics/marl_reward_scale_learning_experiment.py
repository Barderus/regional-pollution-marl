"""Controlled IQL/IPPO comparison of reward scales on frozen Study 3 v2.

Runs only the global-reward comparison and writes to a fresh output directory.
Calibration is deterministic and uses seeds disjoint from training/evaluation.
"""
from __future__ import annotations
import csv, json, math, random, statistics, time
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np

from study_3_pollutant_dynamics.agents import TabularQLearner
from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.marl_controlled_learning_experiment import baseline_action
from study_3_pollutant_dynamics.ppo_agent import PPOAgent
from study_3_pollutant_dynamics.rl_formulation_v2 import make_reward_function_v2, make_state_encoder_v2
from study_3_pollutant_dynamics.run_training import _make_environment_v2, PPO_SETTINGS
from study_3_pollutant_dynamics.train import save_q_table, train_episode

ROOT=Path(__file__).resolve().parent
STAMP=datetime.now().strftime('%Y%m%d_%H%M%S')
OUT=ROOT/'results'/f'marl_reward_scale_learning_{STAMP}'
SEEDS=(11,23,37)
EVAL_SEEDS=tuple(100000+s for s in SEEDS)
CALIBRATION_SEEDS=tuple(200000+s for s in SEEDS)
POLICIES=('maintain','development_only','prevention_only','cleanup_only','balanced_mitigation','threshold_based')
FORMULATIONS=('original','normalized_p95','normalized_p95_abs025')
HORIZON=40
GAMMA=0.95
EPISODES=1000
COEFFICIENTS={'pollution_weight':1.0,'mixed_local_weight':0.7,'regional_collapse_penalty':10.0,'global_collapse_penalty':20.0}
ENV_SETTINGS={'episode_years':HORIZON,'income_retention_fraction':0.6,'local_pollution_scenario':'reference','co2_external_condition':'adverse'}

def write_csv(path, rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def env_reset(seed):
    _,env=_make_environment_v2('reference',ENV_SETTINGS)
    return env,env.reset(seed)

def transition_terms(obs,nxt,info):
    return {'edi':[float(b['EDI']-a['EDI']) for a,b in zip(obs,nxt)],
      'rrisk':[float(b['regional_risk']-a['regional_risk']) for a,b in zip(obs,nxt)],
      'rnext':[float(b['regional_risk']) for b in nxt],
      'grisk':float(nxt[0]['global_risk']-obs[0]['global_risk']),
      'gnext':float(nxt[0]['global_risk']),
      'rcollapse':[bool(info['regional_collapse'][i]['collapsed']) and bool(obs[i]['active']) for i in range(len(obs))],
      'gcollapse':bool(info['global_collapse']['collapsed'])}

def calibration_scales():
    edi=[]; reg=[]; glob=[]
    for policy in POLICIES:
      for seed in CALIBRATION_SEEDS:
        env,obs=env_reset(seed)
        while True:
          masks=env.get_action_masks()
          acts=[baseline_action(policy,obs[i],masks[i]) for i in range(len(obs))]
          nxt,term,trunc,info=env.step(acts); x=transition_terms(obs,nxt,info)
          edi.extend(abs(v) for v in x['edi']); reg.extend(abs(v) for v in x['rrisk']); glob.append(abs(x['grisk']))
          obs=nxt
          if term or trunc: break
    return {'edi_change':float(np.quantile(edi,.95)), 'regional_risk_change':float(np.quantile(reg,.95)),
            'global_risk_change':float(np.quantile(glob,.95)),
            'method':'p95 absolute per-step changes pooled across six deterministic policies and three calibration seeds; disjoint from train/evaluation seeds'}

def reward_components(obs,nxt,info,formulation,scales):
    x=transition_terms(obs,nxt,info); n=len(obs)
    if formulation=='original':
      rewards=make_reward_function_v2('global',**COEFFICIENTS)(obs,[],info,nxt)
      # Exact term decomposition matching production global reward.
      eco=statistics.mean(x['edi']); regchange=-statistics.mean(x['rrisk']); globchange=-x['grisk']
      regcollapse=-COEFFICIENTS['regional_collapse_penalty']*sum(x['rcollapse'])/n
      globcollapse=-COEFFICIENTS['global_collapse_penalty']*int(x['gcollapse'])
      return rewards,{'economic_edi_change':eco,'regional_risk_change':regchange,'global_risk_change':globchange,
        'regional_collapse_penalty':regcollapse,'global_collapse_penalty':globcollapse,
        'regional_absolute_risk_penalty':0.0,'global_absolute_risk_penalty':0.0}
    eco=statistics.mean(x['edi'])/scales['edi_change']
    regchange=-statistics.mean(x['rrisk'])/scales['regional_risk_change']
    globchange=-x['grisk']/scales['global_risk_change']
    regcollapse=-COEFFICIENTS['regional_collapse_penalty']*sum(x['rcollapse'])/n
    globcollapse=-COEFFICIENTS['global_collapse_penalty']*int(x['gcollapse'])
    regabs=-.25*statistics.mean(x['rnext']) if formulation=='normalized_p95_abs025' else 0.0
    globabs=-.25*x['gnext'] if formulation=='normalized_p95_abs025' else 0.0
    components={'economic_edi_change':eco,'regional_risk_change':regchange,'global_risk_change':globchange,
      'regional_collapse_penalty':regcollapse,'global_collapse_penalty':globcollapse,
      'regional_absolute_risk_penalty':regabs,'global_absolute_risk_penalty':globabs}
    return [sum(components.values())]*n,components

def make_reward(formulation,scales):
    if formulation=='original': return make_reward_function_v2('global',**COEFFICIENTS)
    def f(obs,actions,info,nxt): return reward_components(obs,nxt,info,formulation,scales)[0]
    return f

def evaluate(algorithm,agents,seed,formulation,scales,training_seed):
    env,obs=env_reset(seed)
    traj=[]; trajectory_rows=[]; action_counts=[Counter() for _ in env.regions]; comp=Counter(); sustainable=0
    done=False
    while not done:
      masks=env.get_action_masks()
      if algorithm=='iql':
        states=[tuple(make_state_encoder_v2(env.state_bin_edges)(o)) for o in obs]
        indices=[a.select_action(s,greedy=True,valid_actions=masks[i]) for i,(a,s) in enumerate(zip(agents,states))]
      else:
        indices=[a.select_action(obs[i],deterministic=True,valid_actions=masks[i]) for i,a in enumerate(agents)]
      actions=[ACTION_NAMES_V2[j] for j in indices]
      nxt,term,trunc,info=env.step(actions)
      if formulation=='original':
        _,parts=reward_components(obs,nxt,info,formulation,scales)
      else:
        _,parts=reward_components(obs,nxt,info,formulation,scales)
      for k,v in parts.items(): comp[k]+=v
      for i,a in enumerate(actions): action_counts[i][a]+=1
      sustainable += int(info['global_risk'] < .65 and all(r < .75 for r in info['regional_risk']) and not any(x['collapsed'] for x in info['regional_collapse']))
      for i,econ in enumerate(info['regional_economy']):
        trajectory_rows.append({'algorithm':algorithm,'formulation':formulation,'training_seed':training_seed,
          'evaluation_seed':seed,'year':info['step'],'region':env.regions[i],'action':actions[i],
          'EDI':econ['EDI'],'currency':econ['currency'],'gross_income':econ['gross_income'],
          'PM2.5_ug_m3':info['stocks']['PM2.5'][i],
          'CO2_ppm':info['stocks']['CO2'],
          'nitrate_mg_N_L':1000*info['stocks']['Nitrate-N'][i]/env.config.nitrate['water_volume_m3'],
          'lead_total_kg':info['stocks']['Lead'][i], 'regional_risk':info['regional_risk'][i],
          'global_risk':info['global_risk'],'regional_collapsed':info['regional_collapse'][i]['collapsed'],
          'global_collapsed':info['global_collapse']['collapsed']})
      traj.append(info); obs=nxt; done=term or trunc
    years=len(traj); final=traj[-1]
    collapse_year=next((j for j,x in enumerate(traj,1) if x['global_collapse']['collapsed']),None)
    total=years*len(env.regions); flat=[(i,a,c) for i,row in enumerate(action_counts) for a,c in row.items()]
    mitigation=sum(c for _,a,c in flat if a.startswith('mitigate_'))
    development=sum(c for _,a,c in flat if a.startswith('develop_'))
    edis=[e['EDI'] for e in final['regional_economy']]
    result={'algorithm':algorithm,'formulation':formulation,'training_seed':training_seed,'evaluation_seed':seed,
      'years':years,'global_collapsed':bool(final['global_collapse']['collapsed']),'global_collapse_year':collapse_year,
      'regional_collapse_count':sum(bool(x['collapsed']) for x in final['regional_collapse']),
      'regional_collapse_rate':sum(bool(x['collapsed']) for x in final['regional_collapse'])/len(env.regions),
      'regional_collapse_by_region':json.dumps([bool(x['collapsed']) for x in final['regional_collapse']]),
      'regional_collapse_year_by_region':json.dumps([next((j for j,x in enumerate(traj,1) if x['regional_collapse'][i]['collapsed']),None) for i in range(len(env.regions))]),
      'final_mean_EDI':statistics.mean(edis),'final_min_EDI':min(edis),
      'peak_global_risk':max(x['global_risk'] for x in traj),'final_global_risk':final['global_risk'],
      'peak_mean_regional_risk':max(statistics.mean(x['regional_risk']) for x in traj),
      'final_mean_regional_risk':statistics.mean(final['regional_risk']),
      'mitigation_action_fraction':mitigation/total,'development_action_fraction':development/total,
      'sustainable_state_coverage':sustainable/years,
      'action_counts_by_region':json.dumps([dict(c) for c in action_counts],sort_keys=True),
      'reward_component_sums':json.dumps(dict(comp),sort_keys=True),
      **{f'eval_{k}':v for k,v in comp.items()}}
    return result,trajectory_rows

def train_iql(seed,formulation,scales):
    env,_=env_reset(seed); encoder=make_state_encoder_v2(env.state_bin_edges)
    agents=[TabularQLearner(len(ACTION_NAMES_V2),seed*10+i,.2,GAMMA,1.) for i in range(4)]
    rng=random.Random(seed); reward=make_reward(formulation,scales)
    history=[]; action_rows=[]; started=time.perf_counter()
    decay=.05**(1/EPISODES)
    for ep in range(1,EPISODES+1):
      eps=agents[0].epsilon
      for a in agents: a.epsilon=eps
      ep_seed=rng.randrange(1_000_000); obs=env.reset(ep_seed); done=False; returns=[0.]*4; actions_ct=Counter(); ep_components=Counter(); years=0
      while not done:
        masks=env.get_action_masks(); states=[tuple(encoder(o)) for o in obs]
        inds=[a.select_action(states[i],valid_actions=masks[i]) for i,a in enumerate(agents)]
        acts=[ACTION_NAMES_V2[j] for j in inds]; nxt,term,trunc,info=env.step(acts); r,parts=reward_components(obs,nxt,info,formulation,scales); done=term or trunc
        for k,v in parts.items(): ep_components[k]+=v
        nm=[None]*4 if done else env.get_action_masks()
        for i,a in enumerate(agents):
          a.update(states[i],inds[i],r[i],tuple(encoder(nxt[i])),done,nm[i]); returns[i]+=r[i]
          actions_ct[(i,acts[i])]+=1
        obs=nxt; years+=1
      for a in agents:a.decay_epsilon(decay,.05)
      history.append({'algorithm':'iql','formulation':formulation,'training_seed':seed,'episode':ep,'episode_seed':ep_seed,
        'episode_years':years,'epsilon':eps,'mean_cumulative_reward_per_region':statistics.mean(returns),
        'global_collapsed':bool(info['global_collapse']['collapsed']),'visited_states':sum(len(a.q_values) for a in agents),
        'visited_state_action_pairs':sum(len(a.action_visits) for a in agents),
        'mitigation_action_fraction':sum(c for (i,a),c in actions_ct.items() if a.startswith('mitigate_'))/(years*4),
        'development_action_fraction':sum(c for (i,a),c in actions_ct.items() if a.startswith('develop_'))/(years*4),
        **{f'reward_component_{k}':v for k,v in ep_components.items()}})
      if ep%100==0: print('IQL',formulation,seed,ep,round(statistics.mean(r['mean_cumulative_reward_per_region'] for r in history[-100:]),3),flush=True)
    return agents,history,time.perf_counter()-started

def train_ippo(seed,formulation,scales):
    import torch
    torch.set_num_threads(1)
    env,_=env_reset(seed); encoder=lambda o: __import__('study_3_pollutant_dynamics.dqn_agent',fromlist=['encode_dqn_observation']).encode_dqn_observation(o,env.state_bin_edges)
    opts=PPO_SETTINGS
    agents=[PPOAgent(len(env.state_bin_edges),len(ACTION_NAMES_V2),seed*10+i,opts['learning_rate'],GAMMA,
      opts['gae_lambda'],opts['clip_ratio'],opts['entropy_coefficient'],opts['value_coefficient'],opts['update_epochs'],
      opts['minibatch_size'],opts['hidden_size'],encoder) for i in range(4)]
    rng=random.Random(seed); reward=make_reward(formulation,scales); history=[]; started=time.perf_counter()
    for ep in range(1,EPISODES+1):
      ep_seed=rng.randrange(1_000_000); obs=env.reset(ep_seed); done=False; totals=[0.]*4; years=0; action_ct=Counter(); ep_components=Counter()
      while not done:
        masks=env.get_action_masks(); decisions=[a.act(obs[i],masks[i]) for i,a in enumerate(agents)]
        acts=[ACTION_NAMES_V2[d[1]] for d in decisions]; nxt,term,trunc,info=env.step(acts); rs,parts=reward_components(obs,nxt,info,formulation,scales); done=term or trunc
        for k,v in parts.items(): ep_components[k]+=v
        for i,(a,d) in enumerate(zip(agents,decisions)):
          s,act,lp,val,mask=d; a.remember(s,act,rs[i],lp,val,done,mask); totals[i]+=rs[i]; action_ct[(i,acts[i])]+=1
        obs=nxt; years+=1
      for a in agents:a.update()
      total=years*4
      history.append({'algorithm':'ippo','formulation':formulation,'training_seed':seed,'episode':ep,'episode_seed':ep_seed,
        'episode_years':years,'mean_cumulative_reward_per_region':statistics.mean(totals),
        'global_collapsed':bool(info['global_collapse']['collapsed']),'visited_states':sum(a.training_state_count for a in agents),
        'mitigation_action_fraction':sum(c for (i,a),c in action_ct.items() if a.startswith('mitigate_'))/total,
        'development_action_fraction':sum(c for (i,a),c in action_ct.items() if a.startswith('develop_'))/total,
        **{f'reward_component_{k}':v for k,v in ep_components.items()}})
      if ep%100==0: print('IPPO',formulation,seed,ep,round(statistics.mean(r['mean_cumulative_reward_per_region'] for r in history[-100:]),3),flush=True)
    return agents,history,time.perf_counter()-started

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    scales=calibration_scales()
    settings={'environment':'Frozen Study 3 v2; local reference, adverse external CO2; 40 years',
      'training_episodes_per_run':EPISODES,'seeds':list(SEEDS),'evaluation_seeds':list(EVAL_SEEDS),
      'calibration_seeds_disjoint':list(CALIBRATION_SEEDS),'normalization_scales':scales,'gamma':GAMMA,
      'algorithms':['IQL','IPPO'],'reward_mode':'global','formulations':list(FORMULATIONS),
      'iql':{'learning_rate':.2,'epsilon_start':1.,'epsilon_minimum':.05,'epsilon_decay':.05**(1/EPISODES)},
      'ippo':dict(PPO_SETTINGS),'dynamics_modified':False,'observations_modified':False,'action_space_modified':False}
    (OUT/'settings.json').write_text(json.dumps(settings,indent=2),encoding='utf8')
    history=[]; summaries=[]; trajectories=[]; coverage=[]; timings=[]
    for algorithm, trainer in [('iql',train_iql),('ippo',train_ippo)]:
      for formulation in FORMULATIONS:
        for seed in SEEDS:
          print('START',algorithm,formulation,'seed',seed,flush=True)
          agents,hist,elapsed=trainer(seed,formulation,scales); history.extend(hist)
          timings.append({'algorithm':algorithm,'formulation':formulation,'training_seed':seed,
                          'episodes':EPISODES,'training_seconds':elapsed,'episodes_per_second':EPISODES/elapsed})
          for seed_row in hist:
            # keep full per-episode action frequency with training summary rows
            seed_row['training_seconds_cumulative']=elapsed*seed_row['episode']/EPISODES
          eval_seed=EVAL_SEEDS[SEEDS.index(seed)]
          result,eval_trajectory=evaluate(algorithm,agents,eval_seed,formulation,scales,seed)
          result['training_seconds']=elapsed; summaries.append(result); trajectories.extend(eval_trajectory)
          model_dir=OUT/'models'/algorithm/formulation/f'seed_{seed}'; model_dir.mkdir(parents=True,exist_ok=True)
          for i,a in enumerate(agents):
            if algorithm=='iql': save_q_table(a,str(model_dir/f'region_{i}.json'))
            else: a.save(str(model_dir/f'region_{i}.pt'))
          # Deterministic threshold baseline state/action coverage against fitted policy experience.
          benv,bobs=env_reset(eval_seed); benc=make_state_encoder_v2(benv.state_bin_edges)
          baseline_pairs=[[] for _ in range(4)]
          while True:
            bm=benv.get_action_masks(); bacts=[baseline_action('threshold_based',bobs[i],bm[i]) for i in range(4)]
            for i in range(4): baseline_pairs[i].append((tuple(benc(bobs[i])),bacts[i]))
            bnext,bt,btr,bi=benv.step(bacts); bobs=bnext
            if bt or btr: break
          for i,pairs in enumerate(baseline_pairs):
            if algorithm=='iql':
              ss=sum(s in agents[i].q_values for s,a in pairs); sa=sum(agents[i].action_visits.get((s,ACTION_NAMES_V2.index(a)),0)>0 for s,a in pairs)
            else:
              ss=sum(s in agents[i].training_states for s,a in pairs); sa=None
            coverage.append({'algorithm':algorithm,'formulation':formulation,'training_seed':seed,'region':benv.regions[i],
              'threshold_policy_steps':len(pairs),'state_coverage_fraction':ss/max(1,len(pairs)),
              'threshold_action_coverage_fraction':sa/max(1,len(pairs)) if sa is not None else None})
          print('DONE',algorithm,formulation,seed,'seconds',round(elapsed,1),'collapse',result['global_collapsed'],
                'EDI',round(result['final_mean_EDI'],2),'mitigation',round(result['mitigation_action_fraction'],3),flush=True)
    write_csv(OUT/'training_history.csv',history); write_csv(OUT/'evaluation_summary.csv',summaries)
    write_csv(OUT/'evaluation_trajectories.csv',trajectories)
    write_csv(OUT/'training_times.csv',timings); write_csv(OUT/'sustainable_state_coverage.csv',coverage)
    # Evaluation trajectory export is reconstructed separately in the final notebook from its summary; retain summary now.
    print('RESULTS',OUT,flush=True)
if __name__=='__main__': main()
