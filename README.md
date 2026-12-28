# Neurochemical Personality Simulation

This project tests the hypothesis that personality emerges as an adaptive construct from the brain organizing biochemical reactions to maintain homeostasis, accumulate experience, and ensure reproduction.

We test whether proto-personality can EMERGE from components: neurochemistry, homeostasis, reinforcement learning, Theory of Mind, and meta-learning.

---

## 1. The Core Idea: Why This Project Exists

Standard reinforcement-learning agents maximize an external scalar score. Standard "personality" simulations hardcode fixed traits—Big Five vectors, temperament sliders, or scripted roles—and then watch agents play out what was written into them in advance. Neither approach asks the real biological question: **how does stable individuality emerge from nothing in a system that simply tries to stay balanced, learn, and survive?**

This project is built around four strict design principles:

1. **Zero Hardcoded Traits:** Every agent starts with the exact same architecture, the exact same modules, and zero predefined personality parameters, roles, or archetypes.
2. **Strict Cognitive Independence (No Merged Batching):** Agents are **never** pooled into a shared policy or merged into a single batched neural network on the GPU. Each agent is a completely independent organism with its own weights, its own neurochemical and receptor state, its own homeostatic drives, its own episodic memory, and its own models of other agents. Merging agents would destroy the very premise of emergent individuality.
3. **Unified Full-Brain Agents:** Every agent carries the full cognitive stack—neurochemistry, homeostasis, prefrontal symbolic planning, Theory of Mind, hierarchical RL, meta-learning, actor-critic, and a learned world model—working together inside a single mind rather than testing isolated partial algorithms.
4. **Clean Module Boundaries & Honest Synchronous Physics:** Each biological and cognitive subsystem is strictly responsible for its own job without hidden shortcuts. All living agents act in a **synchronous parallel tick**: every agent observes step `t` and computes its action in parallel, then the world resolves all movements, threats, social encounters, and mortality consistently before advancing to step `t + 1`.

---

## 2. Architecture of a Unified Agent

Each agent processes a **17-dimensional local state vector** (`STATE_DIM = 17`):
- `2` coordinates (current spatial position),
- `5` neuromodulator concentrations,
- `3` homeostatic drive states,
- `3` local hot/cold signals toward its hidden personal goal,
- `4` directional wall-proximity sensors detecting the outer boundaries of the world.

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
Three internal physiological and psychological variables—**safety**, **social connection**, and **curiosity**—continuously drift under environmental pressure. Restoring equilibrium generates positive intrinsic motivation; losing equilibrium generates internal distress. Behavior is driven from the inside out.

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
- **Hierarchical RL (HRL):** a meta-controller that selects among **32 learnable sub-policy skills**, allowing behavioral specialization or flexible switching to emerge organically.
- **Meta-Learning (RL²):** a GRU-based recurrent network supporting cross-episode adaptation from the agent's own history.
- **Actor-Critic (A2C):** policy and value estimation for continuous online updates.
- **Learned World Model:** a variational autoencoder (VAE) encoder–decoder paired with a GRU dynamics predictor.

---

## 3. The `10,000 × 10,000` Survival World & Experimental Mechanics

For proto-personality to emerge, the environment must impose sustained, non-trivial pressure across space and time. The simulation runs on a **`10,000 × 10,000` grid** (`100,000,000` cells) designed specifically for long-horizon spatial divergence and survival trade-offs:

### 3.1 Three Concurrent Threat Regimes
To prevent trivial static memorization and create genuine biological uncertainty, three distinct hazard layers operate simultaneously:
- **Sudden Point Threats (`1 × 1`, 10% of the map):** transient hazards that live for 100 steps and refresh every 100 steps.
- **Moving Threat Clusters (`5 × 5`, 5% of the map):** mobile danger zones that shift by 1 cell every 50 steps.
- **Static Hazard Zones (`10 × 10`, 10% of the map):** persistent dangerous regions whose harm intensity changes every 1,000 steps.

### 3.2 Social Infrastructure (`2 × 2`, 15% of the map)
Static `2 × 2` social zones distributed across 15% of the map provide positive social events that replenish social homeostasis and elevate serotonin, creating a spatial trade-off between seeking social stability and avoiding nearby hazards.

### 3.3 Hidden Personal Goals (Hot / Cold Sensing)
Each agent is assigned **one unique personal goal** once at a random step and random coordinate, yielding `+10` reward per step while standing on it. Crucially, agents are never given the goal's coordinates—they sense it only through a local **hot / cold gradient**, forcing genuine exploration rather than scripted pathfinding.

### 3.4 Irreversible Mortality: The Lethal-Wall Experiment
To test how real, irreversible existential consequences reshape population strategy and individual caution, the outer borders of the world act as **lethal walls**:
- Stepping out of bounds triggers a **`-100.0` terminal penalty**.
- All neurochemistry and homeostatic drives are **instantly zeroed**, and the agent is permanently frozen (`alive = false`, recording its `death_step`).
- Dead agents are permanently excluded from all Theory-of-Mind peer models and social interactions.
- Every surviving agent in the population receives a **`-5.0` (5%) peer-death shock** on the step a death occurs, propagating the consequence of mortality across the entire living group.

---

## 4. Engineering Stack & Extreme-Scale Target

- **Core Implementation:** Native Rust (`personality-rl`) + `tch` (LibTorch bindings), `mimalloc`, `rand`, `eyre`.
- **Hardware Architecture:** Built specifically for multi-core CPUs (`std::thread::scope` synchronous parallel tick) and **AMD Radeon GPUs via ROCm / HIP** (zero CUDA dependency).
- **Scaling Horizon:** Engineered for long-horizon experiments ranging from 50,000-step validation runs to **50M–1B steps** and **100–500 fully independent agents** with periodic checkpointing.

---

## 5. Baseline Empirical Findings (53,000 Steps, 20 Unified Agents)

A 1-hour validation run (`53,000` steps, `20` identically initialized unified agents, `10,000 × 10,000` world, `54` full population snapshots = `1,080` agent-snapshots) ran on AMD Ryzen 9 9950X + AMD Radeon AI PRO R9700 (ROCm) with zero runtime errors. *(Note: this baseline run preceded the lethal-wall mortality experiment, which was integrated afterwards.)*

| Metric | Observed Value |
|---|---|
| **Run Scale** | `53,000` steps · `20` independent agents · `10,000 × 10,000` world |
| **Runtime & Throughput** | `3,757.1 s` (~62.6 min) · `14.11 steps/s` · `0` errors |
| **Peak Resident Memory (RSS)** | `4.15 GiB` (`4,245.9 MiB`) |
| **Dopamine (DA)** | Population mean `0.401 ± 0.007` (range `0.382–0.422`; individuals `0.16–0.68`; zero saturation) |
| **Serotonin (5-HT)** | Population mean `1.443 ± 0.207` (peak `1.843` at step `15,000`; individuals `0.00–2.00`) |
| **Cortisol** | Population mean `0.338 ± 0.036` (individuals `0.30–2.00`; above baseline in `20.5%` of agent-snapshots) |
| **Homeostasis (Safety / Social)** | Safety `0.973 ± 0.029` · Social `0.938 ± 0.057` |
| **Emergent Skill Specialization** | `4` strict specialists (`85–91%` of snapshots in one skill) vs. `14` flexible switchers |
| **Skill Entropy vs. Skill Switches** | `Spearman ρ = 0.759` (`p = 1.06 × 10⁻⁴`) |
| **Cortisol–Serotonin Coupling** | `Pearson r = −0.112` (`p = 2.22 × 10⁻⁴`) |
| **Skill Entropy vs. Boundary Trapping** | `Spearman ρ = −0.461` (`p = 0.041`) |
| **Peer Social Encounters** | `22` cumulative encounters (first encounters between steps `25,000` and `26,000`) |

### Visual Analysis of the 53K-Step Run
*(Figure labels in the attached PNGs are in Russian, matching the full technical report.)*

![Figure 1. Population dynamics.](static/images/fig1_population_dynamics.png)

**Figure 1. Population dynamics.** Means across the 20 agents over 53,000 steps: (A) dopamine remains regulated near its `0.40` baseline without saturation; (B) serotonin rises above its `0.60` baseline and peaks at `1.843` at step `15,000`; (C) cortisol spikes above `0.30` in inverse phase with homeostatic safety; (D) social connection and cumulative peer encounters (`22` total).

![Figure 2. Hierarchical skill heatmap.](static/images/fig2_skill_heatmap.png)

**Figure 2. Hierarchical skill usage across 20 agents.** Despite identical initial weights and architecture, individual agents spontaneously lock onto distinct subsets of the 32 hierarchical skills over time.

![Figure 3. Specialists vs. flexible agents.](static/images/fig3_specialists_vs_flexible.png)

**Figure 3. Emergent behavioral divergence: specialists vs. flexible agents.** Four agents became strict specialists keeping a single dominant skill in `85–91%` of snapshots, while fourteen remained flexible switchers; behavioral entropy correlated strongly with switching frequency (`ρ = 0.759`).

![Figure 4. Stress and serotonin dynamics.](static/images/fig4_stress_serotonin.png)

**Figure 4. Stress–serotonin coupling.** Individual cortisol spikes up to `2.00` coincide with sharp serotonin drops down to `0.00`, producing a statistically significant inverse correlation across all `1,080` agent-snapshots (`r = −0.112, p = 2.22 × 10⁻⁴`).

![Figure 5. Spatial trajectories in the 10,000 x 10,000 world.](static/images/fig5_spatial_map_10k.png)

**Figure 5. Spatial divergence in the `10,000 × 10,000` world.** Agents disperse across the map while some drift toward the outer borders—with higher behavioral entropy significantly predicting less boundary trapping (`ρ = −0.461, p = 0.041`).

![Figure 6. Personal goals and behavioral comparisons.](static/images/fig6_goals_and_comparison.png)

**Figure 6. Personal goal tracking and group comparisons.** Distance trajectories to hidden hot/cold personal goals across the 20 agents and statistical comparisons across behavioral groups.

---

## 6. Technical Report & Citation

The full 12-page quantitative report of the 53,000-step baseline run is available in [Report (PDF)](static/pdfs/report_53k.pdf).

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

## Ownership & License

**Copyright (c) 2026 Super Sfera LLC.**

Licensed under **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (`CC BY-NC-ND 4.0`)**. You may view, use, and share this work for non-commercial purposes with attribution to **Super Sfera LLC**. Commercial use, integration into closed/proprietary systems, and distribution of modified or derivative works are strictly prohibited without prior written permission. See [`LICENSE`](./LICENSE) for full terms.
