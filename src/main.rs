// ======================================================================
// ЭТАПЫ 1-7: Полная интеграция (без стен и сторон света)
// Все модули работают ВМЕСТЕ, ничего не потеряно
//
//   neurochemistry.rs  — богатая нейрохимия (регионы, рецепторы)
//   homeostasis.rs     — гомеостаз (setpoints, drives)
//   memory.rs          — эпизодическая память
//   pfc_planner.rs     — GOAP на реальной нейрохимии
//   world.rs           — GridWorld (без стен, семантический Action)
//   theory_of_mind.rs  — ToM из CognitiveModulation
//   actor_critic.rs    — нейросетевой RL (tch)
//   hrl.rs             — MetaController + Skills
//   meta_learner.rs    — GRU RL²
//   world_model.rs     — VAE world model
//   agent.rs           — PersonalityAgent (единый полноценный мозг)
// ======================================================================

use mimalloc::MiMalloc;
#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

mod actor_critic;    // Этап 4
mod agent;           // Этап 7
mod homeostasis;     // Этап 1
mod hrl;             // Этап 5
mod memory;          // Этап 1
mod meta_learner;    // Этап 5
mod neurochemistry;  // Этап 1
mod pfc_planner;     // Этап 2
mod theory_of_mind;  // Этап 3
mod world;           // Этап 3
mod world_model;     // Этап 6

use std::time::Instant;

use eyre::Result;
use rand::Rng;
use tch::Device;
use tracing::{error, info, warn};

use agent::{AgentConfig, PersonalityAgent};
use world::{Action, GridWorld, Position};

// --- Конфигурация тренировки ---

const NUM_AGENTS: usize = 20;
const NUM_STEPS: usize = 50_000;
const LOG_INTERVAL: usize = 1_000;
const SAVE_INTERVAL: usize = 10_000;
const WORLD_W: i32 = 1_000;
const WORLD_H: i32 = 1_000;
const TOM_VISION_RADIUS: i32 = 15;

// Стартовые позиции: 20 агентов сеткой 5x4 на карте 1000 x 1000, далеко от краёв.
const START_POSITIONS: [(i32, i32); NUM_AGENTS] = [
    (150, 180),
    (325,180),
    (500, 180),
    (675, 180),
    (850, 180),
    (150, 390),
    (325,390),
    (500, 390),
    (675, 390),
    (850, 390),
    (150, 610),
    (325,610),
    (500, 610),
    (675, 610),
    (850, 610),
    (150, 820),
    (325,820),
    (500, 820),
    (675, 820),
    (850, 820),
];

/// Отдельный лог зон угроз: `/tmp/personality-rl-zones-<ГГГГММДД-ЧЧММСС>.log`.
/// Ошибка записи не останавливает симуляцию, лог зон просто отключается.
struct ZonesLog {
    out: Option<std::io::BufWriter<std::fs::File>>,
    last_static_period: Option<usize>,
}

impl ZonesLog {
    fn open(grid: &GridWorld) -> Self {
        let mut log = Self {
            out: None,
            last_static_period: None,
        };
        match Self::create(grid) {
            Ok((path, out)) => {
                info!(path = %path, "Writing threat zones log");
                log.out = Some(out);
                log.write(grid);
            }
            Err(e) => warn!(error = %e, "Failed to open threat zones log"),
        }
        log
    }

    fn create(grid: &GridWorld) -> std::io::Result<(String, std::io::BufWriter<std::fs::File>)> {
        // В std нет местного времени, поэтому метку берём у системной утилиты date.
        let output = std::process::Command::new("date")
        .arg("+%Y%m%d-%H%M%S")
        .output()?;
        let stamp = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        if !output.status.success() || stamp.is_empty() {
            return Err(std::io::Error::other("date did not return a timestamp"));
        }
        let path = format!("/tmp/personality-rl-zones-{stamp}.log");
        let file = std::fs::File::create_new(&path)?;
        let mut out = std::io::BufWriter::with_capacity(1 << 20, file);
        grid.write_zones_header(&mut out)?;
        Ok((path, out))
    }

    fn tick(&mut self, grid: &GridWorld) {
        if grid.zones_due(LOG_INTERVAL) {
            self.write(grid);
        }
    }

    fn write(&mut self, grid: &GridWorld) {
        if let Some(out) = self.out.as_mut() {
            match grid.write_zones(out, self.last_static_period) {
                Ok(period) => self.last_static_period = Some(period),
                Err(e) => {
                    warn!(error = %e, "Failed to write threat zones log, disabling it");
                    self.out = None;
                }
            }
        }
    }
}

/// Трасса планировщика в JSONL: `/tmp/personality-rl-trace-<ГГГГММДД-ЧЧММСС>.jsonl`.
/// Ошибка записи не останавливает симуляцию, трасса просто отключается.
struct TraceLog {
    out: Option<std::io::BufWriter<std::fs::File>>,
}

impl TraceLog {
    fn open() -> Self {
        let mut log = Self { out: None };
        match Self::create() {
            Ok((path, out)) => {
                info!(path = %path, "Writing trace JSONL log");
                log.out = Some(out);
            }
            Err(e) => warn!(error = %e, "Failed to open trace JSONL log"),
        }
        log
    }

    fn create() -> std::io::Result<(String, std::io::BufWriter<std::fs::File>)> {
        // В std нет местного времени, поэтому метку берём у системной утилиты date.
        let output = std::process::Command::new("date")
        .arg("+%Y%m%d-%H%M%S")
        .output()?;
        let stamp = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        if !output.status.success() || stamp.is_empty() {
            return Err(std::io::Error::other("date did not return a timestamp"));
        }
        let path = format!("/tmp/personality-rl-trace-{stamp}.jsonl");
        let file = std::fs::File::create_new(&path)?;
        let out = std::io::BufWriter::with_capacity(1 << 20, file);
        Ok((path, out))
    }

    fn write_step(&mut self, step: usize, agents: &[PersonalityAgent], actions: &[Action]) {
        use std::io::Write;

        let Some(out) = self.out.as_mut() else {
            return;
        };
        for agent in agents {
            let skill = agent
            .current_skill_id()
            .map_or_else(|| "N".to_owned(), |s| s.to_string());
            let goal = agent.goal.map_or_else(
                || "null".to_owned(),
                |g| format!("[{}, {}]", g.x, g.y),
            );
            let plan = agent
            .pfc_planner
            .cached_plan()
            .iter()
            .map(|name| format!("\"{name}\""))
            .collect::<Vec<_>>()
            .join(", ");
            let result = writeln!(
                out,
                concat!(
                    "{{\"step\":{},\"agent_id\":{},\"strategy\":\"{}\",",
                    "\"action\":\"{:?}\",\"skill\":\"{}\",\"x\":{},\"y\":{},",
                    "\"goal\":{},\"da\":{},\"serotonin\":{},\"cortisol\":{},",
                    "\"ne\":{},\"ach\":{},\"safety\":{},\"social\":{},",
                    "\"curiosity\":{},\"pfc_goal\":\"{}\",\"pfc_step\":\"{}\",",
                    "\"pfc_plan\":[{}],\"pfc_ttl\":{},\"step_reward\":{},",
                    "\"total_reward\":{}}}"
                ),
                step,
                agent.id,
                agent.decision_type_name(),
                actions[agent.id],
                skill,
                agent.position.x,
                agent.position.y,
                goal,
                agent.neurochemistry.dopamine_level(),
                agent.neurochemistry.serotonin_level(),
                agent.neurochemistry.cortisol_level(),
                agent.neurochemistry.norepinephrine_level(),
                agent.neurochemistry.acetylcholine_level(),
                agent.homeostasis.safety,
                agent.homeostasis.social_connection,
                agent.homeostasis.curiosity,
                agent.pfc_planner.cached_goal().unwrap_or("none"),
                agent.last_plan_step.unwrap_or("none"),
                plan,
                agent.pfc_planner.plan_ttl(),
                agent.last_reward,
                agent.total_reward,
            );
            if let Err(e) = result {
                warn!(error = %e, "Failed to write trace JSONL log, disabling it");
                self.out = None;
                return;
            }
        }
    }

    fn flush(&mut self) {
        use std::io::Write;

        if let Some(out) = self.out.as_mut() {
            if let Err(e) = out.flush() {
                warn!(error = %e, "Failed to flush trace JSONL log, disabling it");
                self.out = None;
            }
        }
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt::init();

    let num_steps: usize = std::env::var("SIM_STEPS")
    .ok()
    .and_then(|v| v.parse().ok())
    .filter(|&n| n > 0)
    .unwrap_or(NUM_STEPS);

    // GPU auto-detect
    let device = Device::cuda_if_available();
    info!(
        ?device,
        num_agents = NUM_AGENTS,
        num_steps,
        world_w = WORLD_W,
        world_h = WORLD_H,
        "Starting Neurochemical Personality Simulation"
    );

    std::fs::create_dir_all("checkpoints")?;

    let config = AgentConfig::default();
    let mut grid = GridWorld::new(WORLD_W, WORLD_H);
    let mut zones_log = ZonesLog::open(&grid);
    let mut trace_log = TraceLog::open();

    // Создаём 20 единых полноценных агентов (RL² GRU контекст -> HRL скиллы + PFC + ToM + WorldModel)
    let mut agents: Vec<PersonalityAgent> = (0..NUM_AGENTS)
    .map(|i| PersonalityAgent::new(i, device, &config))
    .collect();

    let mut rng = rand::thread_rng();
    for (agent, &(x, y)) in agents.iter_mut().zip(START_POSITIONS.iter()) {
        let start = Position { x, y };
        assert!(
            grid.is_valid(start),
                "invalid start position ({x}, {y}) for agent {}",
                agent.id
        );
        agent.position = start;
        agent.prev_position = start;
    }

    // У каждого агента одна личная цель, появляется один раз в свой случайный ход
    let goal_spawn_steps: Vec<usize> = (0..NUM_AGENTS)
    .map(|_| rng.gen_range(0..num_steps))
    .collect();
    let mut assigned_goals: Vec<Position> = Vec::with_capacity(NUM_AGENTS);

    // Загрузка чекпоинтов
    if std::env::var("LOAD_CHECKPOINT").is_ok() {
        info!("Loading checkpoints...");
        for agent in &mut agents {
            let path = format!("checkpoints/agent_{}_final.pt", agent.id);
            if std::path::Path::new(&path).exists() {
                agent.vs.load(&path)?;
                info!(agent_id = agent.id, path = %path, "Loaded checkpoint");
            }
        }
    }

    for agent in &agents {
        let tom = if agent.use_tom { "+ToM" } else { "" };
        info!(
            agent_id = agent.id,
            strategy = agent.decision_type_name(),
              tom,
              start_x = agent.position.x,
              start_y = agent.position.y,
              goal_spawn_step = goal_spawn_steps[agent.id],
              "Initialized agent"
        );
    }

    let start_time = Instant::now();
    let mut total_social_events: usize = 0;

    let mut actions: Vec<Action> = vec![Action::Explore; NUM_AGENTS];
    let mut positions: Vec<Position> = agents.iter().map(|a| a.position).collect();

    // --- Тренировочный цикл ---
    for step in 0..num_steps {
        // 0. Появление личной цели (один раз у каждого агента, в свой случайный ход и точку)
        for (i, agent) in agents.iter_mut().enumerate() {
            if agent.goal.is_none() && step == goal_spawn_steps[i] {
                let mut exclude = assigned_goals.clone();
                exclude.push(positions[i]);
                let personal_goal = grid.random_goal(&mut rng, &exclude);
                agent.goal = Some(personal_goal);
                assigned_goals.push(personal_goal);
                info!(
                    step,
                    agent_id = agent.id,
                    goal_x = personal_goal.x,
                    goal_y = personal_goal.y,
                    "Assigned personal goal"
                );
            }
        }

        // Обновляем таймеры и положение зон угроз
        grid.step_threats(&mut rng);
        zones_log.tick(&grid);

        // 1. Все агенты одновременно выбирают поведенческую стратегию (0..=3).
        // Позиции до хода: планировщик оценивает соседей и соцзоны по текущему снимку.
        let seen_agents: Vec<(usize, Position)> = agents
        .iter()
        .zip(positions.iter())
        .map(|(agent, &pos)| (agent.id, pos))
        .collect();
        let seen_agents_ref = seen_agents.as_slice();
        std::thread::scope(|scope| {
            for (agent, slot) in agents.iter_mut().zip(actions.iter_mut()) {
                let grid_ref = &grid;
                scope.spawn(move || {
                    *slot = agent.choose_action(grid_ref, seen_agents_ref);
                });
            }
        });

        // 2. Переводим выбранные стратегии в целевые клетки и одновременно делаем шаг.
        let next_positions: Vec<Position> = agents
        .iter()
        .zip(actions.iter())
        .map(|(agent, &action)| {
            agent.resolve_next_position(&grid, action, seen_agents_ref)
        })
        .collect();

        // Позиции всех агентов после этого хода: социальная зона работает,
        // только если в той же плитке 2x2 находится другой агент.
        let step_agents: Vec<(usize, Position)> = agents
        .iter()
        .zip(next_positions.iter())
        .map(|(agent, &next_pos)| (agent.id, next_pos))
        .collect();
        let step_agents_ref = step_agents.as_slice();

        std::thread::scope(|scope| {
            for (((agent, &action), &next_pos), pos) in agents
                .iter_mut()
                .zip(actions.iter())
                .zip(next_positions.iter())
                .zip(positions.iter_mut())
                {
                    let grid_ref = &grid;
                    scope.spawn(move || {
                        agent.process_step(grid_ref, action, next_pos, step_agents_ref);
                        *pos = next_pos;
                    });
                }
        });

        for agent in &mut agents {
            agent.theory_of_mind.decay_models();
        }

        // 3. ToM: наблюдение и предсказание только в радиусе видимости (без утечки через всю карту)
        for i in 0..NUM_AGENTS {
            for j in 0..NUM_AGENTS {
                if i != j && positions[i].manhattan_distance(positions[j]) <= TOM_VISION_RADIUS {
                    if agents[i].use_tom && agents[i].theory_of_mind.mentalizing_capacity > 0.3 {
                        if let Some(predicted) = agents[i].theory_of_mind.predict_other_action(j) {
                            let error = if predicted == actions[j] { 0.15 } else { -0.12 };
                            agents[i].neurochemistry.process_prediction_error(error);
                        }
                    }
                    if agents[i].theory_of_mind.mentalizing_capacity > 0.3 {
                        agents[i].theory_of_mind.observe_other_agent(
                            j,
                            positions[j],
                            actions[j],
                        );
                    }
                }
            }
        }

        // 4. Социальные взаимодействия (встречи на одной или соседней клетке)
        for i in 0..NUM_AGENTS {
            for j in (i + 1)..NUM_AGENTS {
                if positions[i].manhattan_distance(positions[j]) <= 1 {
                    let i_coop = agents[i].use_tom && agents[i].theory_of_mind.should_cooperate(j);
                    let j_coop = agents[j].use_tom && agents[j].theory_of_mind.should_cooperate(i);
                    let coop_bonus = match (i_coop, j_coop) {
                        (true, true) => 0.15,
                        (true, false) | (false, true) => 0.05,
                        (false, false) => 0.0,
                    };
                    let mean_status =
                    f32::midpoint(agents[i].social_status, agents[j].social_status);
                    let quality = 0.2 + mean_status * 0.1 + coop_bonus;
                    let (id_i, id_j) = (agents[i].id, agents[j].id);
                    agents[i].process_social_contact(id_j, quality);
                    agents[j].process_social_contact(id_i, quality);
                    if let Some(m) = agents[i].theory_of_mind.other_agent_models.get_mut(&j) {
                        m.estimated_social_orientation =
                        (m.estimated_social_orientation + 0.05).min(1.0);
                    }
                    if let Some(m) = agents[j].theory_of_mind.other_agent_models.get_mut(&i) {
                        m.estimated_social_orientation =
                        (m.estimated_social_orientation + 0.05).min(1.0);
                    }
                    if i_coop && !j_coop {
                        if let Some(m) = agents[i].theory_of_mind.other_agent_models.get_mut(&j) {
                            m.estimated_social_orientation =
                            (m.estimated_social_orientation - 0.04).clamp(0.0, 1.0);
                        }
                    }
                    if j_coop && !i_coop {
                        if let Some(m) = agents[j].theory_of_mind.other_agent_models.get_mut(&i) {
                            m.estimated_social_orientation =
                            (m.estimated_social_orientation - 0.04).clamp(0.0, 1.0);
                        }
                    }
                    total_social_events += 1;
                }
            }
        }

        // 5. Награда и обучение за этот же шаг, уже с учётом контактов
        std::thread::scope(|scope| {
            for agent in &mut agents {
                let grid_ref = &grid;
                scope.spawn(move || agent.finish_step(grid_ref));
            }
        });

        // --- Логирование ---
        if step % LOG_INTERVAL == 0 || step == num_steps - 1 {
            let elapsed = start_time.elapsed().as_secs_f64();
            let speed = f64::from(u32::try_from(step + 1)?) / elapsed;
            let eta = f64::from(u32::try_from(num_steps - step)?) / speed / 3600.0;
            // Прогресс в десятых долях процента: целые числа, без потери точности
            let progress_tenths = (step * 1000 + num_steps / 2) / num_steps;

            info!(
                step,
                num_steps,
                progress_pct = format_args!("{}.{}", progress_tenths / 10, progress_tenths % 10),
                  steps_per_sec = format_args!("{:.0}", speed),
                  eta_hours = format_args!("{:.1}", eta),
                  "Simulation progress"
            );

            let n = f64::from(u32::try_from(agents.len().max(1))?);
            let avg_da: f64 = agents
            .iter()
            .map(|a| f64::from(a.neurochemistry.dopamine_level()))
            .sum::<f64>()
            / n;
            let avg_5ht: f64 = agents
            .iter()
            .map(|a| f64::from(a.neurochemistry.serotonin_level()))
            .sum::<f64>()
            / n;
            let avg_cort: f64 = agents
            .iter()
            .map(|a| f64::from(a.neurochemistry.cortisol_level()))
            .sum::<f64>()
            / n;
            let avg_safety: f64 = agents
            .iter()
            .map(|a| f64::from(a.homeostasis.safety))
            .sum::<f64>()
            / n;
            let avg_social: f64 = agents
            .iter()
            .map(|a| f64::from(a.homeostasis.social_connection))
            .sum::<f64>()
            / n;

            info!(
                num_agents = agents.len(),
                  avg_da = format_args!("{:.3}", avg_da),
                  avg_5ht = format_args!("{:.3}", avg_5ht),
                  avg_cort = format_args!("{:.3}", avg_cort),
                  avg_safety = format_args!("{:.3}", avg_safety),
                  avg_social = format_args!("{:.3}", avg_social),
                  total_social_events,
                  "Population averages"
            );

            for agent in &agents {
                let skill = agent
                .current_skill_id()
                .map_or("N".into(), |s| s.to_string());
                info!(
                    agent_id = agent.id,
                    strategy = agent.decision_type_name(),
                      action = ?actions[agent.id],
                      x = agent.position.x,
                      y = agent.position.y,
                      da = format_args!("{:.2}", agent.neurochemistry.dopamine_level()),
                      serotonin = format_args!("{:.2}", agent.neurochemistry.serotonin_level()),
                      cortisol = format_args!("{:.2}", agent.neurochemistry.cortisol_level()),
                      skill = %skill,
                      total_reward = format_args!("{:.2}", agent.total_reward),
                      safety = format_args!("{:.2}", agent.homeostasis.safety),
                      social = format_args!("{:.2}", agent.homeostasis.social_connection),
                      curiosity = format_args!("{:.2}", agent.homeostasis.curiosity),
                      ne = format_args!("{:.2}", agent.neurochemistry.norepinephrine_level()),
                      ach = format_args!("{:.2}", agent.neurochemistry.acetylcholine_level()),
                      pfc_goal = agent.pfc_planner.cached_goal().unwrap_or("none"),
                      pfc_step = agent.last_plan_step.unwrap_or("none"),
                      pfc_ttl = agent.pfc_planner.plan_ttl(),
                      "Agent state"
                );
            }

            trace_log.write_step(step, &agents, &actions);
        }

        // --- Чекпоинтинг ---
        if step % SAVE_INTERVAL == 0 && step > 0 {
            info!(step, "Saving checkpoints");
            for agent in &agents {
                let path = format!("checkpoints/agent_{}_step_{}.pt", agent.id, step);
                agent.vs.save(&path).unwrap_or_else(|e| {
                    error!(agent_id = agent.id, path = %path, error = %e, "Failed to save checkpoint");
                });
            }
        }
    }

    // --- Финал ---
    let total_time = start_time.elapsed().as_secs_f64();
    info!(
        num_steps,
        total_time_s = format_args!("{:.1}", total_time),
          num_agents = agents.len(),
          total_social_events,
          "Training complete"
    );

    for agent in &agents {
        let path = format!("checkpoints/agent_{}_final.pt", agent.id);
        agent.vs.save(&path)?;
        info!(agent_id = agent.id, path = %path, "Saved final checkpoint");
    }

    trace_log.flush();

    Ok(())
}
