# Economic Development and Environmental Sustainability

## Motivation

Study 2 asks how independent regions balance economic development with pollution prevention and cleanup when pollution persists and can move between neighbors. It adds limited regional resources and development goals to the coordination problem explored in Study 1.

This is a synthetic model, not a forecast of real economic or environmental outcomes.

## Method

The source environment has four regions arranged in a square. Each region has currency, an Economic Development Index (EDI), and separate air, water, soil, and noise pollution stocks. At each step, each region chooses among 14 actions: maintain or develop, combined with no investment, low, medium, or high prevention, or low, medium, or high cleanup.

Prevention reduces new emissions; it does not remove existing pollution. Cleanup acts on existing pollution stock, with efficiency that differs by pollutant. Development and mitigation costs are paid from the region's balance before that step's income is credited. Income is `20 + 0.5 * EDI`, development costs 100, and development gains are 10, 5, or 2 EDI points below EDI 40, 70, or 100. An episode ends after 200 steps or when any pollutant in any region reaches its synthetic limit of 100.

| Pollutant | Baseline emissions | Added per EDI | Transport share | Natural recovery | GPI weight |
|---|---:|---:|---:|---:|---:|
| Air | 3.0 | 0.08 | 30% | 60% | 35% |
| Water | 1.0 | 0.04 | 40% | 12% | 30% |
| Soil | 0.5 | 0.02 | 10% | 2% | 25% |
| Noise | 2.0 | 0.03 | 20% | 90% | 10% |

Each pollutant has a reference limit of 100. Prevention removes 0%, 25%, 50%, or 75% of new emissions at costs of 0, 10, 25, or 50. Cleanup costs 0, 15, 40, or 80 and has a nominal capacity of 0, 2, 5, or 10 units per pollutant. Transport redistributes remaining emissions and recovered stock between neighboring regions without duplicating the transported amount.

The candidate reward gives value to development gain, attained EDI, and income growth. It penalizes pollution damage, high pollutant pressure, development and mitigation costs, regional failure, and invalid actions. The candidate pollution-damage weight is 2.0; an earlier reward formula is retained for comparison. Local reward uses each region's score, global reward shares the mean score across regions, and mixed reward combines 70% local with 30% global reward.

The source environment uses EDI observation boundaries `(34, 67)`. The refined-observation policies use `(34, 67, 70, 80, 90, 100)`. Agents have separate Q-tables and choose actions independently. Reward comparisons use multiple training seeds and held-out evaluation seeds.

## Results

### Fixed-policy and reward checks

The learned policies had lower mean GPI and higher final EDI than one decentralized threshold baseline, but they spent more on mitigation. This comparison does not isolate coordination as the cause. An earlier pooled target-EDI-60 success rate was 49.1% at an emissions multiplier of 3.12, but rates for individual policies ranged from 0% to 100%; the pooled rate was not a robust balance point.

A fixed, non-learning lookahead controller reached EDI 100 and survived all 20 validation seeds with both pollution-damage weights tested (1.5 and 2.0). Weight 2.0 had slightly lower mean GPI (16.949 versus 17.196) and peak pressure (0.293 versus 0.295), at about 44 more currency spent on mitigation per episode. This supports the candidate weight for further testing; it does not establish how learned agents will respond.

### Learned policies under standard emissions

The refined-observation evaluation used 100 episodes per reward mode, from five training seeds and 20 evaluation seeds. All episodes survived. The table reports means across those evaluations.

| Reward mode | Final mean EDI | Mean GPI | Mitigation spending | All regions at EDI 100 |
|---|---:|---:|---:|---:|
| Local | 99.71 | 14.85 | 18,426 | 97% |
| Global | 98.61 | 9.02 | 28,065 | 72% |
| Mixed | 100.00 | 12.23 | 19,904 | 99% |

Global reward kept pollution lower on average but used the most mitigation and reached all-region EDI 100 less often. Mixed reward reached EDI 100 most consistently. These are differences among the saved learned policies; they do not show that reward mode alone caused every outcome.

### Emissions stress test

The saved policies were replayed with baseline and EDI-linked emissions increased by 20%. Failure rates were **71%** for local reward, **37%** for global reward, and **73%** for mixed reward. Every failure involved soil pollution. Mean final EDI was 85.59, 92.77, and 86.48, respectively. Global reward was more resilient in this test and also used more mitigation. Failed episodes ended early, so total spending must be considered together with episode length.

## Limitations

The model uses invented costs, rates, weights, thresholds, and broad pollutant categories. A step is provisionally treated as a year, but this time scale is not calibrated. Noise is represented as a persistent transported stock for convenience. The simulation omits pollutant species, weather, directional transport, watersheds, chemical transformations, and measured economic activity.

Fixed-policy screens, one-step reward checks, and five-seed learned-policy comparisons each answer narrower questions. None identifies a universally optimal policy or supports conclusions about real regional outcomes.
