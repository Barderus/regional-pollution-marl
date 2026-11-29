# Regional Pollution Coordination with Multi-Agent RL

## Motivation

One region's emissions can affect its neighbors, so a decision that benefits one region may create costs for the group. Study 1 asks how independent agents change their mitigation choices when they receive different reward signals.

## Method

The simulation has four regions arranged in a square network. Each region chooses low, medium, or high mitigation based on its own demand category and pollution bin. Pollution persists over time and spills over to neighboring regions.

Independent tabular Q-learning agents are trained with local, global, or mixed rewards. Each region has its own Q-table and acts from its own demand category and pollution bin. During training, agents sometimes explore by choosing a random action; otherwise, they choose the action with the best current Q-value. During evaluation, agents choose the best-valued action without exploration.

Local reward scores a region's own pollution and mitigation cost. Global reward is the average of the four local rewards, shared by all agents. Mixed reward gives each agent 70% of its local reward and 30% of the global average. The learned agents are compared with random actions, fixed-medium mitigation, and simple threshold rules. These comparison policies are hand-written, not trained.

The results use 20 training seeds and evaluate policies on the same 20 demand sequences. Pollution and mitigation cost are reported separately. Cost is a penalty in the simulation, not money.

## Results

With neighbor spillover set to 0.2, global-reward agents averaged **24.97** regional pollution and **757** mitigation cost per episode. Local-reward agents averaged **26.18** pollution and **527** cost. Global reward reduced pollution in 18 of 20 paired runs, but cost more in all 20.

Fixed-medium mitigation had the lowest average pollution in this sample (**23.88**) at a cost of **800**. At similar costs, combinations of simple threshold rules matched or improved on the learned policies' pollution results. The reward choice changed the balance between pollution and cost, and learning did not consistently outperform the simpler rules.

Removing spillover did not clearly change the pollution gap between global and local rewards. Adding a reward term for reducing harm to neighbors sometimes reduced pollution, usually at higher mitigation cost. Results varied substantially between runs.

## Limitations

The study uses arbitrary units, fixed assumptions, one four-region square network, three mitigation actions, and 50-step episodes. Agents see only their own demand category and a coarse pollution bin; they do not see neighbors' states or actions. The results cover the tested seeds and settings. They do not establish performance on other network layouts, parameter values, algorithms, or real pollution systems, and they do not support policy decisions.
