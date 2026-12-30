# Neurochemical Personality Simulation

This project tests the hypothesis that personality emerges as an adaptive construct from the brain organizing biochemical reactions to maintain homeostasis, accumulate experience, and ensure reproduction.

We test whether proto-personality can EMERGE from components: neurochemistry, homeostasis, reinforcement learning, Theory of Mind, and meta-learning.

---

## 1. The Core Idea: Why This Project Exists

Standard reinforcement-learning agents maximize an external scalar score. Standard "personality" simulations hardcode fixed traits (Big Five vectors, temperament sliders, or scripted roles) and then watch agents play out what was written into them in advance. Neither approach asks the real biological question: **how does stable individuality emerge from nothing in a system that simply tries to stay balanced, learn, and survive?**

This project is built around four strict design principles:

1. **Zero Hardcoded Traits:** Every agent starts with the exact same architecture, the exact same modules, and zero predefined personality parameters, roles, or archetypes.
2. **Strict Cognitive Independence (No Merged Batching):** Agents are **never** pooled into a shared policy or merged into a single batched neural network on the GPU. Each agent is a completely independent organism with its own weights, its own neurochemical and receptor state, its own homeostatic drives, its own episodic memory, and its own models of other agents. Merging agents would destroy the very premise of emergent individuality.
3. **Unified Full-Brain Agents:** Every agent carries the full cognitive stack (neurochemistry, homeostasis, prefrontal symbolic planning, Theory of Mind, hierarchical RL, meta-learning, actor-critic, and a learned world model), working together inside a single mind rather than testing isolated partial algorithms.
4. **Clean Module Boundaries & Honest Synchronous Physics:** Each biological and cognitive subsystem is strictly responsible for its own job without hidden shortcuts. All living agents act in a **synchronous parallel tick**: every agent observes step `t` and computes its action in parallel, then the world resolves all movements, threats, and social encounters consistently before advancing to step `t + 1`.

---

## 2. Architecture of a Unified Agent

Each agent processes a **13-dimensional local state vector** (`STATE_DIM = 13`):
- `2` coordinates (current spatial position),
- `5` neuromodulator concentrations,
- `3` homeostatic drive states,
- `3` local hot/cold signals toward its hidden personal goal.

From this local perception, six tightly coupled subsystems run on every step:

### 2.1 Five-System Neurochemistry with Receptor Dynamics
An agent's internal biochemistry is governed by five interacting neuromodulator systems:
- **Dopamine (DA):** temporal-difference prediction error, reward signaling, and learning-rate modulation (including feedback from Theory-of-Mind prediction misses).
- **Serotonin (5-HT):** affective stability, social reward integration, and stress buffering.
- **Norepinephrine (NE):** arousal, vigilance, and sensitivity to sudden environmental changes.
- **Cortisol:** threat and stress hormone that rises when environmental danger crosses a threshold and modulates both action gating and social cognition.
- **Acetylcholine (ACh):** attention and working-memory modulation.

Each system models temporal decay, reversible receptor-density regulation, desensitization under sustained stimulation, and cross-system interactions. Neurochemistry is not passive telemetry: it actively changes learning rates, emotional valence, planning caution, and mentalizing capacity.

### 2.2 Homeostatic Intrinsic Motivation
Three internal physiological and psychological variables (**safety**, **social connection**, and **curiosity**) continuously drift under environmental pressure. Restoring equilibrium generates positive intrinsic motivation; losing equilibrium generates internal distress. Behavior is driven from the inside out.

### 2.3 Prefrontal Cortex: Native Supersphere `Evolution` GOAP Planner
Deliberative, multi-step planning is implemented through a native Rust port of the **Supersphere `Evolution` symbolic GOAP planner** operating directly on **`u64` bitmasks**.
- Searches multi-step goal-directed action sequences at high speed without heavyweight symbolic overhead.
- Caches active multi-step plans across simulation ticks and invalidates them immediately when a sudden environmental threat appears.
- Applies stress-sensitive action gating so biochemical state directly constrains which planned actions are permitted under danger.

### 2.4 Theory of Mind & Social Status
When living agents encounter one another, each builds and updates individual models of its peers:
- Predicts nearby peers' next moves from observed movement patterns.
- Tracks per-peer **social orientation** and **model confidence**, updating both from reciprocal or unreciprocated cooperation and decaying stale models over time when peers are not observed.
- Couples **mentalizing capacity** to neurochemical state: under elevated stress, an agent's capacity to model others degrades, naturally linking internal biochemistry to social behavior.
- Evaluates interaction quality symmetrically using both agents' social status.

### 2.5 Multi-Paradigm Reinforcement Learning & World Model
Backed by per-agent **episodic memory**, every agent combines four complementary neural learning systems:
- **Hierarchical RL (HRL):** a meta-controller that selects among **8 learnable sub-policy skills**, allowing behavioral specialization or flexible switching to emerge organically.
- **Meta-Learning (RL²):** a GRU-based recurrent network supporting cross-episode adaptation from the agent's own history.
- **Actor-Critic (A2C):** policy and value estimation for continuous online updates.
- **Learned World Model:** a variational autoencoder (VAE) encoder and decoder paired with a GRU dynamics predictor.

---

## 3. The `1,000 × 1,000` Survival World & Experimental Mechanics

For proto-personality to emerge, the environment must impose sustained, non-trivial pressure across space and time. The current simulation runs on a **`1,000 × 1,000` grid** (`1,000,000` cells) designed for long-horizon spatial divergence and survival trade-offs:

### 3.1 Three Concurrent Threat Regimes
To prevent trivial static memorization and create genuine biological uncertainty, three distinct hazard layers operate simultaneously:
- **Sudden Point Threats (`1 × 1`, 10% of the map):** transient hazards that live for 100 steps and refresh every 100 steps.
- **Moving Threat Clusters (`5 × 5`, 5% of the map):** mobile danger zones that shift by 1 cell every 50 steps.
- **Static Hazard Zones (`10 × 10`, 10% of the map):** persistent dangerous regions whose harm intensity changes every 1,000 steps.

### 3.2 Social Infrastructure (`2 × 2`, 15% of the map)
Static `2 × 2` social zones distributed across 15% of the map provide positive social events when at least two agents occupy the same tile. These events replenish social homeostasis and elevate serotonin, creating a spatial trade-off between seeking social stability and avoiding nearby hazards.

### 3.3 Hidden Personal Goals (Hot / Cold Sensing)
Each agent is assigned **one unique personal goal** once at a random step and random coordinate, yielding `+10` reward per step while standing on it. Crucially, agents are never given the goal's coordinates: they sense it only through a local **hot / cold gradient**, forcing genuine exploration rather than scripted pathfinding.

### 3.4 Non-Terminal World Boundaries
The outer edges of the current world delimit movement without causing death:
- Agents can move to any neighboring cell inside the grid and cannot step outside it.
- There are no lethal walls or terminal cells, so all agents continue to accumulate experience throughout the run.
- A personal goal remains in place after it appears and continues to provide its reward while the agent stands on it.

---

## 4. Engineering Stack & Extreme-Scale Target

- **Core Implementation:** Native Rust (`personality-rl`) + `tch` (LibTorch bindings), `mimalloc`, `rand`, `eyre`.
- **Hardware Architecture:** Built specifically for multi-core CPUs (`std::thread::scope` synchronous parallel tick) and **AMD Radeon GPUs via ROCm / HIP** (zero CUDA dependency).
- **Scaling Horizon:** Engineered for long-horizon experiments ranging from 50,000-step validation runs to **50M to 1B steps** and **100 to 500 fully independent agents** with periodic checkpointing.

---

## 5. Empirical Findings (50,000 Steps, 20 Unified Agents)

A nearly 1-hour run (`50,000` steps, `20` unified agents, `1,000 × 1,000` world, `51` full population snapshots = `1,020` agent-snapshots) completed from December 29, 2026, 11:47 PM PT to December 30, 2026, 12:46 AM PT. All `20` agents remained present through the final step, and the log contains no warnings or errors.

| Metric | Observed Value |
|---|---|
| **Run Scale** | `50,000` steps · `20` independent agents · `1,000 × 1,000` world |
| **Runtime & Throughput** | `3,576.0 s` (59.6 min) · `13.98 steps/s` · `0` errors |
| **Dopamine (DA)** | Population mean `1.066 ± 0.312`: start `0.417`, step `25,000` `1.074`, end `1.413`; `9` agents at `2.00` at the end |
| **Serotonin (5-HT)** | Population mean `1.524 ± 0.347` (peak `1.925` at step `43,000`; end `1.535`); at `2.00` in `65.7%` of agent-snapshots |
| **Cortisol** | Population mean `0.425 ± 0.093` (peak `0.791` at step `2,000`; end `0.421`) |
| **Homeostasis (Safety / Social)** | Safety minimum `0.437` and social minimum `0.100`, both at step `1,000`; final values `0.842` and `0.764` |
| **Peer Social Contacts** | `483,481` cumulative contact events; persistent neighboring pairs are counted again at every step |
| **Skill Specialization** | All `8` skills used; `12` specialists (dominant skill in at least `50%` of snapshots), `3` moderate, `5` flexible (below `30%`) |
| **Action Distribution** | ApproachSocial `69.9%` · Withdraw `15.1%` · Explore `10.5%` · Aggressive (goal seeking) `4.5%` |
| **Final Cumulative Reward** | Mean `1,022.37 ± 246.40`; range `315.31` to `1,387.46` |
| **Cortisol and Serotonin Coupling** | Descriptive `Pearson r = -0.656` |
| **Spatial Distribution** | `18` of `20` agents finished in four `200 × 200` corner regions, which cover `16%` of the map |
| **Personal Goals** | Final mean distance `735.93` cells; no sampled snapshot showed an agent on its personal goal |

Agents sharing the same architecture diverged in neurochemistry and skill use after recovering from an early shock. At the same time, the run exposed limitations: repeated social contact accompanied strong corner clustering, serotonin frequently reached its upper cap, and sampled trajectories rarely approached personal goals. This single run does not establish stable personality traits.

### Comparison with the Earlier 53,000-Step Baseline

| Metric | Earlier baseline | Current run |
|---|---|---|
| **Steps / World** | `53,000` / `10,000 × 10,000` | `50,000` / `1,000 × 1,000` |
| **Throughput** | `14.11 steps/s` | `13.98 steps/s` |
| **Dopamine (mean ± SD)** | `0.401 ± 0.007` | `1.066 ± 0.312` |
| **Serotonin (mean ± SD)** | `1.443 ± 0.207` | `1.524 ± 0.347` |
| **Cortisol (mean ± SD)** | `0.338 ± 0.036` | `0.425 ± 0.093` |
| **Safety / Social (means)** | `0.973` / `0.938` | `0.845` / `0.759` |
| **Social Contact Events** | `22` | `483,481` |

The runs differ in world size and implementation, so this comparison is historical rather than a controlled experiment.

### Visual Analysis of the 50,000-Step Run

![Figure 1. Population dynamics.](static/images/fig1_population_dynamics.png)

**Figure 1. Population dynamics.** Neurochemistry, homeostasis, saturation, social contact events, cumulative reward, and actions across 20 agents over 50,000 steps.

![Figure 2. Hierarchical skill heatmap.](static/images/fig2_skill_heatmap.png)

**Figure 2. Hierarchical skill usage across 20 agents.** Distribution of the eight skills for each agent and the recorded skill at every snapshot.

![Figure 3. Specialists vs. flexible agents.](static/images/fig3_specialists_vs_flexible.png)

**Figure 3. Specialists vs. flexible agents.** Twelve agents used one dominant skill in at least 50% of snapshots, three were moderately specialized, and five were flexible. The five flexible agents had the highest mean final reward (`1,185.70`).

![Figure 4. Stress and serotonin dynamics.](static/images/fig4_stress_serotonin.png)

**Figure 4. Stress and serotonin coupling.** Higher cortisol co-occurs with lower serotonin (`r = -0.656`); individual heatmaps show prolonged serotonin saturation and episodes of elevated cortisol.

![Figure 5. Spatial trajectories in the 1,000 x 1,000 world.](static/images/fig5_spatial_map_10k.png)

**Figure 5. Spatial distribution in the `1,000 × 1,000` world.** Agent trajectories, reconstructed threat zones, and personal goals at the midpoint and end of the run, showing concentration near edges and corners.

![Figure 6. Personal goals and behavioral comparisons.](static/images/fig6_goals_and_comparison.png)

**Figure 6. Personal goals and behavioral comparisons.** Distances to hidden personal goals, final reward by agent, dopamine divergence, and a historical comparison with the earlier 53,000-step run.

---

## 6. Technical Report & Citation

The full 13-page quantitative report of the 50,000-step run is available in [Current Report (PDF)](static/pdfs/report_20261230.pdf).

```bibtex
@software{supersfera2026neurochemical,
  author       = {{Super Sfera LLC}},
  title        = {Neurochemical Personality Simulation: Emergent Proto-Personality from Biochemical Regulation, Homeostasis, and Multi-Agent Learning},
  organization = {Super Sfera LLC},
  year         = {2026},
  url          = {https://github.com/supersfera-online/neurochemical-personality-sim}
}
```

---

## Documentation

- [Architecture](ARCHITECTURE.md)
- [Accessibility](ACCESSIBILITY.md)
- [Contributing](CONTRIBUTING.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Security Policy](SECURITY.md)

---

## Ownership & License

**Copyright (c) 2026 Super Sfera LLC.**

Licensed under **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (`CC BY-NC-ND 4.0`)**. You may view, use, and share this work for non-commercial purposes with attribution to **Super Sfera LLC**. Commercial use, integration into closed/proprietary systems, and distribution of modified or derivative works are strictly prohibited without prior written permission. See [`LICENSE`](./LICENSE) for full terms.
