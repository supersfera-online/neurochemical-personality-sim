// ======================================================================
// ЭТАПЫ 1-7: Полная интеграция
// Все модули работают ВМЕСТЕ, ничего не потеряно
//
//   neurochemistry.rs  — богатая нейрохимия (регионы, рецепторы)
//   homeostasis.rs     — гомеостаз (setpoints, drives)
//   memory.rs          — эпизодическая память
//   pfc_planner.rs     — GOAP на реальной нейрохимии
//   world.rs           — GridWorld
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

use rand::Rng;

use eyre::Result;
use tch::Device;
use tracing::{error, info, warn};

use agent::{AgentConfig, PersonalityAgent};
use world::{Action, GridWorld, Position};

// --- Конфигурация тренировки ---

const NUM_AGENTS: usize = 20;
const NUM_STEPS: usize = 50_000;
const LOG_INTERVAL: usize = 1_000;
const SAVE_INTERVAL: usize = 10_000;
const WORLD_W: i32 = 10_000;
const WORLD_H: i32 = 10_000;
const TOM_VISION_RADIUS: i32 = 15;

fn main() -> Result<()> {
    tracing_subscriber::fmt::init();

    let num_steps: usize = std::env::var("SIM_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(NUM_STEPS);

    // GPU auto-detect (не хардкод R9700 — железо поменялось)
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

    // Создаём 20 единых полноценных агентов (RL² GRU контекст -> HRL скиллы + PFC + ToM + WorldModel)
    let mut agents: Vec<PersonalityAgent> = (0..NUM_AGENTS)
        .map(|i| PersonalityAgent::new(i, device, &config))
        .collect();

    // Стартовые позиции: 20 агентов сеткой 5x4 внутри 1500..8500 на карте 10 000 x 10 000,
    // далеко от краёв. Ни одна не совпадает с препятствиями (5000, 4999)/(5000, 5001).
    const START_POSITIONS: [(i32, i32); NUM_AGENTS] = [
        (1500, 1800),
        (3250, 1800),
        (5000, 1800),
        (6750, 1800),
        (8500, 1800),
        (1500, 3900),
        (3250, 3900),
        (5000, 3900),
        (6750, 3900),
        (8500, 3900),
        (1500, 6100),
        (3250, 6100),
        (5000, 6100),
        (6750, 6100),
        (8500, 6100),
        (1500, 8200),
        (3250, 8200),
        (5000, 8200),
        (6750, 8200),
        (8500, 8200),
    ];
    let mut rng = rand::thread_rng();
    for (agent, &(x, y)) in agents.iter_mut().zip(START_POSITIONS.iter()) {
        let start = Position { x, y };
        assert!(
            grid.is_valid(start),
            "invalid start position ({x}, {y}) for agent {}",
            agent.id
        );
        agent.position = start;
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

    let mut actions: Vec<Action> = vec![Action::Up; NUM_AGENTS];
    let mut positions: Vec<Position> = agents.iter().map(|a| a.position).collect();

    // --- Тренировочный цикл ---
    for step in 0..num_steps {
        // 0. Появление личной цели (один раз у каждого агента, в свой случайный ход и точку)
        for (i, agent) in agents.iter_mut().enumerate() {
            if agent.alive && agent.goal.is_none() && step == goal_spawn_steps[i] {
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

        // Обновляем таймеры угроз: истёкшие исчезают и появляются в любой случайной клетке
        grid.step_threats(&mut rng);

        // 1. Все агенты одновременно выбирают действия
        std::thread::scope(|scope| {
            for (agent, slot) in agents.iter_mut().zip(actions.iter_mut()) {
                let grid_ref = &grid;
                scope.spawn(move || {
                    // Погибшие агенты больше не выбирают действий
                    if agent.alive {
                        *slot = agent.choose_action(grid_ref);
                    }
                });
            }
        });

        // 2. Все живые агенты одновременно делают ход и учатся.
        // Шаг в стену (за границу карты или в препятствие) смертелен.
        let mut died_flags = [false; NUM_AGENTS];
        std::thread::scope(|scope| {
            for (((agent, &action), pos), died) in agents
                .iter_mut()
                .zip(actions.iter())
                .zip(positions.iter_mut())
                .zip(died_flags.iter_mut())
            {
                let grid_ref = &grid;
                scope.spawn(move || {
                    if !agent.alive {
                        return;
                    }
                    let next_pos = pos.apply(action);
                    if grid_ref.is_valid(next_pos) {
                        agent.process_step(grid_ref, action, next_pos);
                        *pos = next_pos;
                    } else {
                        agent.process_wall_death(grid_ref, action, step);
                        *died = true;
                    }
                });
            }
        });

        let dead_this_step: Vec<usize> = died_flags
            .iter()
            .enumerate()
            .filter_map(|(i, &died)| died.then_some(agents[i].id))
            .collect();
        for &i in &dead_this_step {
            warn!(
                step,
                agent_id = agents[i].id,
                x = positions[i].x,
                y = positions[i].y,
                action = ?actions[i],
                penalty = -100.0,
                "Agent died stepping into the wall"
            );
        }

        // Штраф 5% (-5.0 за каждую гибель на этом шаге) всем остальным живым агентам
        if !dead_this_step.is_empty() {
            let mut peer_penalty = 0.0_f32;
            for _ in &dead_this_step {
                peer_penalty -= 5.0;
            }
            let mut penalized: usize = 0;
            for agent in &mut agents {
                for &dead_id in &dead_this_step {
                    agent.theory_of_mind.other_agent_models.remove(&dead_id);
                }
                if agent.alive {
                    agent.apply_peer_death_penalty(peer_penalty);
                    penalized += 1;
                }
            }
            warn!(
                step,
                deaths = dead_this_step.len(),
                dead_agents = ?dead_this_step,
                peer_penalty,
                penalized_agents = penalized,
                "Peer-death penalty applied to living agents"
            );
        }

        for agent in &mut agents {
            if agent.alive {
                agent.theory_of_mind.decay_models();
            }
        }

        // 3. ToM: наблюдение и предсказание только в радиусе видимости (без утечки через всю карту)
        for i in 0..NUM_AGENTS {
            for j in 0..NUM_AGENTS {
                if i != j
                    && agents[i].alive
                    && agents[j].alive
                    && positions[i].manhattan_distance(positions[j]) <= TOM_VISION_RADIUS
                {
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

        // 4. Социальные взаимодействия (встречи)
        for i in 0..NUM_AGENTS {
            for j in (i + 1)..NUM_AGENTS {
                if agents[i].alive
                    && agents[j].alive
                    && (positions[i] == positions[j]
                        || positions[i].manhattan_distance(positions[j]) <= 1)
                {
                    let i_coop = agents[i].use_tom && agents[i].theory_of_mind.should_cooperate(j);
                    let j_coop = agents[j].use_tom && agents[j].theory_of_mind.should_cooperate(i);
                    let coop_bonus = match (i_coop, j_coop) {
                        (true, true) => 0.15,
                        (true, false) | (false, true) => 0.05,
                        (false, false) => 0.0,
                    };
                    let quality = 0.2 + 0.5 * (agents[i].social_status + agents[j].social_status) * 0.1 + coop_bonus;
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

        // --- Логирование ---
        if step % LOG_INTERVAL == 0 || step == num_steps - 1 {
            let elapsed = start_time.elapsed().as_secs_f32();
            let speed = (step + 1) as f32 / elapsed;
            let eta = (num_steps - step) as f32 / speed / 3600.0;

            info!(
                step,
                num_steps,
                progress_pct = format_args!("{:.1}", step as f32 / num_steps as f32 * 100.0),
                steps_per_sec = format_args!("{:.0}", speed),
                eta_hours = format_args!("{:.1}", eta),
                "Simulation progress"
            );

            // Средние по живым агентам (у погибших все показатели обнулены)
            let alive_count = agents.iter().filter(|a| a.alive).count();
            let n = alive_count.max(1) as f32;
            let avg_da: f32 = agents.iter().filter(|a| a.alive).map(|a| a.neurochemistry.dopamine_level()).sum::<f32>() / n;
            let avg_5ht: f32 = agents.iter().filter(|a| a.alive).map(|a| a.neurochemistry.serotonin_level()).sum::<f32>() / n;
            let avg_cort: f32 = agents.iter().filter(|a| a.alive).map(|a| a.neurochemistry.cortisol_level()).sum::<f32>() / n;
            let avg_safety: f32 = agents.iter().filter(|a| a.alive).map(|a| a.homeostasis.safety).sum::<f32>() / n;
            let avg_social: f32 = agents.iter().filter(|a| a.alive).map(|a| a.homeostasis.social_connection).sum::<f32>() / n;

            info!(
                alive_count,
                dead_count = agents.len() - alive_count,
                avg_da = format_args!("{:.3}", avg_da),
                avg_5ht = format_args!("{:.3}", avg_5ht),
                avg_cort = format_args!("{:.3}", avg_cort),
                avg_safety = format_args!("{:.3}", avg_safety),
                avg_social = format_args!("{:.3}", avg_social),
                total_social_events,
                "Population averages (alive agents)"
            );

            for agent in &agents {
                let skill = agent
                    .current_skill_id()
                    .map_or("N".into(), |s| s.to_string());
                info!(
                    agent_id = agent.id,
                    strategy = agent.decision_type_name(),
                    x = agent.position.x,
                    y = agent.position.y,
                    da = format_args!("{:.2}", agent.neurochemistry.dopamine_level()),
                    serotonin = format_args!("{:.2}", agent.neurochemistry.serotonin_level()),
                    cortisol = format_args!("{:.2}", agent.neurochemistry.cortisol_level()),
                    skill = %skill,
                    alive = agent.alive,
                    death_step = ?agent.death_step,
                    total_reward = format_args!("{:.2}", agent.total_reward),
                    "Agent state"
                );
            }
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
    let total_time = start_time.elapsed().as_secs_f32();
    let alive_count = agents.iter().filter(|a| a.alive).count();
    info!(
        num_steps,
        total_time_s = format_args!("{:.1}", total_time),
        alive_count,
        dead_count = agents.len() - alive_count,
        "Training complete"
    );

    for agent in &agents {
        let path = format!("checkpoints/agent_{}_final.pt", agent.id);
        agent.vs.save(&path)?;
        info!(agent_id = agent.id, path = %path, "Saved final checkpoint");
    }

    Ok(())
}
