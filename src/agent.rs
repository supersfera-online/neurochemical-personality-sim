// ======================================================================
// ЭТАП 7: PersonalityAgent — ВСЕ модули ВМЕСТЕ (без стен и сторон света)
// Ничего не потеряно:
//   Этап 1: neurochemistry (регионы, рецепторы, десенсибилизация)
//   Этап 1: homeostasis (setpoints, intrinsic motivation)
//   Этап 1: memory (эпизодическая, кольцевой буфер)
//   Этап 2: pfc_planner (GOAP на реальной нейрохимии + action_social_costs)
//   Этап 3: theory_of_mind (из CognitiveModulation)
//   Этап 3: world (GridWorld без стен, Position, семантический Action)
//   Этап 4: actor_critic (3-слойная сеть, TD-update)
//   Этап 5: единый мозг — meta_learner (GRU RL²) -> hrl (MetaController + Skills)
//   Этап 6: world_model (VAE + GRU)
// ======================================================================

use std::cmp::Ordering;
use std::collections::HashMap;

use tch::{nn, nn::OptimizerConfig, nn::VarStore, Device, Kind, Tensor};

use crate::actor_critic::ActorCritic;
use crate::homeostasis::HomeostaticState;
use crate::hrl::HierarchicalRL;
use crate::memory::{Episode, EpisodicMemory};
use crate::meta_learner::MetaLearner;
use crate::neurochemistry::NeurochemicalState;
use crate::pfc_planner::{PfcPlanner, StepOption};
use crate::theory_of_mind::TheoryOfMind;
use crate::world::{Action, GridWorld, Position};
use crate::world_model::WorldModel;

// --- Конфигурация ---

pub const STATE_DIM: i64 = 13; // pos(2) + neuro(5) + homeo(3) + goal_sense(3)
pub const ACTION_DIM: i64 = 4; // 0: Explore, 1: ApproachSocial, 2: Withdraw, 3: Aggressive
pub const DEFAULT_HIDDEN_DIM: i64 = 128;
pub const DEFAULT_NUM_SKILLS: usize = 8;
pub const DEFAULT_MEMORY_SIZE: usize = 100_000;
pub const DEFAULT_LR: f64 = 1e-4;

// --- Конфигурация агента ---

pub struct AgentConfig {
    pub hidden_dim: i64,
    pub num_skills: usize,
    pub memory_size: usize,
    pub use_tom: bool,
    pub lr: f64,
}

impl Default for AgentConfig {
    fn default() -> Self {
        AgentConfig {
            hidden_dim: DEFAULT_HIDDEN_DIM,
            num_skills: DEFAULT_NUM_SKILLS,
            memory_size: DEFAULT_MEMORY_SIZE,
            use_tom: true,
            lr: DEFAULT_LR,
        }
    }
}

// --- Агент ---

pub struct PersonalityAgent {
    pub id: usize,
    pub vs: VarStore,
    pub optimizer: nn::Optimizer,
    pub base_lr: f64,

    // Этап 1: фундамент (БОГАТАЯ нейрохимия, не заглушки)
    pub neurochemistry: NeurochemicalState,
    pub homeostasis: HomeostaticState,
    pub memory: EpisodicMemory,

    // Этап 2: PFC + прямые социальные веса поведенческих действий (0..=3)
    pub pfc_planner: PfcPlanner,
    pub action_social_costs: HashMap<i64, f32>,
    pub prev_position: Position,

    // Этап 3: мир + ToM
    pub position: Position,
    pub goal: Option<Position>,
    /// Ощущение «тепло / холодно» на последнем шаге: +1 ближе к цели, -1 дальше, 0 без изменений/нет цели
    pub last_goal_warmth: f32,
    pub theory_of_mind: TheoryOfMind,
    pub use_tom: bool,

    // Этап 4: Actor-Critic (согласованный критик для TD-ошибки + обучение из памяти)
    pub actor_critic: ActorCritic,

    // Этап 5: единый мозг (RL² GRU контекст питает иерархические скиллы HRL)
    pub meta_learner: MetaLearner,
    pub hrl: HierarchicalRL,
    last_context: Vec<f32>,

    // Этап 6: World Model
    pub world_model: WorldModel,

    // Состояние агента
    pub last_action: i64,
    pub last_reward: f32,
    pub social_status: f32,

    /// Привыкание к каждому партнёру: `partner_id` -> habituation в `[0.0, 1.0]`
    pub social_habituation: HashMap<usize, f32>,

    /// Накопленная награда агента за всю жизнь
    pub total_reward: f32,
    /// Ход сделан, но награда и обучение ждут социальных контактов этого же шага
    pending_step: Option<PendingStep>,
}

/// Данные хода, нужные для подсчёта награды и обучения после контактов
struct PendingStep {
    prev_state: Vec<f32>,
    action: Action,
    extrinsic_reward: f32,
    state_novelty: f32,
}

impl PersonalityAgent {
    pub fn new(id: usize, device: Device, config: &AgentConfig) -> Self {
        let vs = VarStore::new(device);
        let root = vs.root();

        let actor_critic =
        ActorCritic::new(&(&root / "ac"), STATE_DIM, ACTION_DIM, config.hidden_dim);
        let world_model =
        WorldModel::new(&(&root / "wm"), STATE_DIM, ACTION_DIM, config.hidden_dim);
        let meta_learner = MetaLearner::new(&root, STATE_DIM, ACTION_DIM, config.hidden_dim);
        let hrl_state_dim = STATE_DIM + config.hidden_dim; // 13 + 128 = 141
        let hrl = HierarchicalRL::new(
            &root,
            hrl_state_dim,
            ACTION_DIM,
            config.hidden_dim,
            config.num_skills,
        );

        // Optimizer для ВСЕХ параметров агента (единый VarStore)
        let optimizer = nn::Adam::default().build(&vs, config.lr).unwrap();

        PersonalityAgent {
            id,
            vs,
            optimizer,
            base_lr: config.lr,

            // Этап 1: БОГАТАЯ нейрохимия
            neurochemistry: NeurochemicalState::new(),
            homeostasis: HomeostaticState::new(),
            memory: EpisodicMemory::new(config.memory_size),

            // Этап 2: PFC + социальная цена каждого поведенческого действия
            pfc_planner: PfcPlanner::default_personality(),
            action_social_costs: {
                let mut m = HashMap::new();
                // action 0: move/explore -> neutral
                m.insert(0, 0.0_f32);
                // action 1: approach social -> positive
                m.insert(1, 0.3_f32);
                // action 2: withdraw -> mildly negative social
                m.insert(2, -0.1_f32);
                // action 3: aggressive/risky -> high social cost
                m.insert(3, -0.6_f32);
                m
            },
            prev_position: Position { x: 0, y: 0 },

            // Этап 3: позиция + ToM
            position: Position { x: 0, y: 0 },
            goal: None,
            last_goal_warmth: 0.0,
            theory_of_mind: TheoryOfMind::new(),
            use_tom: config.use_tom,

            // Этап 4-6: нейросети
            actor_critic,
            meta_learner,
            hrl,
            last_context: vec![0.0_f32; config.hidden_dim as usize],
            world_model,

            // Состояние
            last_action: 0,
            last_reward: 0.0,
            social_status: 0.0,
            social_habituation: HashMap::new(),
            total_reward: 0.0,
            pending_step: None,
        }
    }

    /// Собирает 13-мерный вектор состояния из РЕАЛЬНОЙ нейрохимии + гомеостаза + позиции (без стен)
    pub fn build_state_vector(&self, world: &GridWorld) -> Vec<f32> {
        let mut state = self.position.to_state_vec(world.width, world.height);
        let (has_goal, goal_proximity, goal_warmth) = match self.goal {
            Some(goal) => {
                let max_dist = (world.width + world.height).max(1) as f32;
                let dist = self.position.manhattan_distance(goal) as f32;
                let proximity = (1.0 - dist / max_dist).clamp(0.0, 1.0);
                (1.0, proximity, self.last_goal_warmth)
            }
            None => (0.0, 0.0, 0.0),
        };
        state.extend_from_slice(&[
            self.neurochemistry.dopamine_level(),
                                self.neurochemistry.serotonin_level(),
                                self.neurochemistry.cortisol_level(),
                                self.neurochemistry.norepinephrine_level(),
                                self.neurochemistry.acetylcholine_level(),
                                self.homeostasis.safety,
                                self.homeostasis.social_connection,
                                self.homeostasis.curiosity,
                                has_goal,
                                goal_proximity,
                                goal_warmth,
        ]);
        state
    }

    /// Выбор поведенческого действия (0..=3): все модули работают ВМЕСТЕ
    pub fn choose_action(
        &mut self,
        world: &GridWorld,
        step_agents: &[(usize, Position)],
    ) -> Action {
        // Этап 1: когнитивная модуляция из БОГАТОЙ нейрохимии
        let cog = self.neurochemistry.compute_cognitive_modulation();

        // Этап 3: ToM обновляется из нейрохимии
        self.theory_of_mind.update_from_neurochemistry(&cog);

        // Собираем state tensor и выбираем действие без autograd-графа
        let state_vec = self.build_state_vector(world);
        let device = self.vs.device();
        let (raw_action, context_vec) = tch::no_grad(|| {
            let state_tensor = Tensor::from_slice(&state_vec)
            .unsqueeze(0)
            .to_device(device);

            // Этап 5a: RL² GRU обновляет рабочий контекст по (state, last_action, last_reward)
            let context =
            self.meta_learner
            .step_context(&state_tensor, self.last_action, self.last_reward);

            // Этап 5b: HRL выбирает скилл и поведенческое действие по состоянию [state, context]
            let hrl_state = Tensor::cat(&[state_tensor, context.shallow_clone()], 1);
            let action = self.hrl.choose_action(&hrl_state, &cog);
            (action, MetaLearner::tensor_to_vec(&context))
        });
        self.last_context = context_vec;

        // Этап 2: PFC планирование (GOAP) и гейтинг по 4 поведенческим стратегиям
        let options = self.build_step_options(world, step_agents);
        let plan_step = self
        .pfc_planner
        .plan_cached(&self.neurochemistry, &self.homeostasis);
        let planned_action = PfcPlanner::apply_plan_step(plan_step, raw_action, &options);
        let gated = self.pfc_planner.gate_action(
            planned_action,
            &options,
            &self.neurochemistry,
            &self.homeostasis,
        );

        self.last_action = gated;
        Action::from_index(gated)
    }

    /// Переводит выбранное поведенческое действие `Action` в следующую позицию мира без стен
    pub fn resolve_next_position(
        &self,
        world: &GridWorld,
        action: Action,
        step_agents: &[(usize, Position)],
    ) -> Position {
        self.resolve_action_position(action.to_index(), world, step_agents)
    }

    /// Оценивает последствия всех 4 поведенческих стратегий (`0..=3`) для `PfcPlanner`
    fn build_step_options(
        &self,
        world: &GridWorld,
        step_agents: &[(usize, Position)],
    ) -> [StepOption; 4] {
        std::array::from_fn(|idx| {
            let action_idx = idx as i64;
            let next_pos = self.resolve_action_position(action_idx, world, step_agents);

            let mut social = if self.companion_in_zone(next_pos, step_agents) {
                world.get_social_value(next_pos)
            } else {
                0.0
            };

            if self.use_tom {
                let mut tom_social = 0.0_f32;
                for model in self.theory_of_mind.other_agent_models.values() {
                    let cur_dist = self.position.manhattan_distance(model.current_position);
                    let new_dist = next_pos.manhattan_distance(model.current_position);
                    if cur_dist > 0 && cur_dist <= 15 && new_dist < cur_dist {
                        let weight = model.confidence * model.estimated_social_orientation * 0.4;
                        if weight > tom_social {
                            tom_social = weight;
                        }
                    }
                }
                social += tom_social;
            }

            // Прямой социальный вес выбранной поведенческой стратегии
            social += self
            .action_social_costs
            .get(&action_idx)
            .copied()
            .unwrap_or(0.0);

            StepOption {
                action: action_idx,
                blocked: false,
                threat: world.get_threat(next_pos),
                            social,
                            unvisited: next_pos != self.prev_position && next_pos != self.position,
            }
        })
    }

    /// Соседние клетки в пределах мира (без стен и препятствий)
    fn reachable_neighbors(&self, world: &GridWorld) -> Vec<Position> {
        let mut neighbors = Vec::with_capacity(4);
        if self.position.y > 0 {
            neighbors.push(Position {
                x: self.position.x,
                y: self.position.y - 1,
            });
        }
        if self.position.y + 1 < world.height {
            neighbors.push(Position {
                x: self.position.x,
                y: self.position.y + 1,
            });
        }
        if self.position.x > 0 {
            neighbors.push(Position {
                x: self.position.x - 1,
                y: self.position.y,
            });
        }
        if self.position.x + 1 < world.width {
            neighbors.push(Position {
                x: self.position.x + 1,
                y: self.position.y,
            });
        }
        neighbors
    }

    /// Детерминированный тай-брейкер без осевого перекоса (постоянен внутри одного шага)
    fn symmetry_tie_break(&self, pos: Position, action_idx: i64) -> f32 {
        let mut h = (self.id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= self.neurochemistry.current_timestep_ms.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (pos.x as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= (pos.y as u64).rotate_left(21) ^ (action_idx as u64).rotate_left(43);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 31;
        ((h & 0xFFFF) as f32 / 65535.0) * 0.04
    }

    /// Геометрическая реализация 4 семантических стратегий:
    /// `0` — Explore, `1` — ApproachSocial, `2` — Withdraw, `3` — Aggressive
    fn resolve_action_position(
        &self,
        action_idx: i64,
        world: &GridWorld,
        step_agents: &[(usize, Position)],
    ) -> Position {
        let mut candidates = self.reachable_neighbors(world);
        if candidates.is_empty() {
            return self.position;
        }
        // При отходе (Withdraw) агент может остаться на месте, если текущая точка безопаснее
        if action_idx == 2 {
            candidates.push(self.position);
        }

        candidates
        .into_iter()
        .max_by(|&a, &b| {
            let sa = self.score_candidate_position(action_idx, a, world, step_agents);
            let sb = self.score_candidate_position(action_idx, b, world, step_agents);
            sa.total_cmp(&sb)
        })
        .unwrap_or(self.position)
    }

    fn score_candidate_position(
        &self,
        action_idx: i64,
        pos: Position,
        world: &GridWorld,
        step_agents: &[(usize, Position)],
    ) -> f32 {
        let threat = world.get_threat(pos);
        let not_backtrack = if pos != self.prev_position && pos != self.position {
            1.0
        } else {
            0.0
        };
        let tie = self.symmetry_tie_break(pos, action_idx);

        match action_idx {
            // 0: move/explore — уход с прошлой точки и обход угроз
            0 => not_backtrack - threat * 2.0 + tie,

            // 1: approach social — к партнёрам, моделям ToM и социальным зонам
            1 => {
                let mut score = world.get_social_value(pos) * 0.5 - threat * 0.5 + tie;
                if self.companion_in_zone(pos, step_agents) {
                    score += 1.0 + world.get_social_value(pos);
                }
                for &(other_id, other_pos) in step_agents {
                    if other_id != self.id {
                        let cur_d = self.position.manhattan_distance(other_pos) as f32;
                        let new_d = pos.manhattan_distance(other_pos) as f32;
                        if new_d < cur_d {
                            score += 0.6 / (new_d + 1.0);
                        }
                    }
                }
                if self.use_tom {
                    for model in self.theory_of_mind.other_agent_models.values() {
                        let cur_d =
                        self.position.manhattan_distance(model.current_position) as f32;
                        let new_d = pos.manhattan_distance(model.current_position) as f32;
                        if cur_d <= 15.0 && new_d < cur_d {
                            score += model.confidence * model.estimated_social_orientation * 0.5;
                        }
                    }
                }
                score + not_backtrack * 0.05
            }

            // 2: withdraw — минимум угрозы и увеличение дистанции от остальных агентов
            2 => {
                let mut score = -threat * 3.0 + tie;
                if !self.companion_in_zone(pos, step_agents) {
                    score += 0.4;
                }
                for &(other_id, other_pos) in step_agents {
                    if other_id != self.id {
                        let cur_d = self.position.manhattan_distance(other_pos) as f32;
                        let new_d = pos.manhattan_distance(other_pos) as f32;
                        score += (new_d - cur_d) * 0.3;
                    }
                }
                score + not_backtrack * 0.02
            }

            // 3: aggressive/risky — напор к личной цели и внешней награде без оглядки на риск
            _ => {
                let mut score = world.get_extrinsic_reward(pos, self.goal) * 2.0
                + not_backtrack * 0.25
                + threat * 0.15
                + tie;
                if let Some(goal) = self.goal {
                    let cur_d = self.position.manhattan_distance(goal) as f32;
                    let new_d = pos.manhattan_distance(goal) as f32;
                    score += (cur_d - new_d) * 1.2;
                }
                score
            }
        }
    }

    /// Есть ли другой агент в той же плитке 2x2, что и клетка `next_pos`
    fn companion_in_zone(&self, next_pos: Position, step_agents: &[(usize, Position)]) -> bool {
        step_agents.iter().any(|&(id, pos)| {
            id != self.id && pos.x / 2 == next_pos.x / 2 && pos.y / 2 == next_pos.y / 2
        })
    }

    /// Обработка шага среды: обновление нейрохимии и гомеостаза.
    /// Награду, память и обучение завершает `finish_step` после контактов.
    pub fn process_step(
        &mut self,
        world: &GridWorld,
        action: Action,
        next_pos: Position,
        step_agents: &[(usize, Position)],
    ) {
        let prev_state = self.build_state_vector(world);
        let prev_pos = self.position;
        self.homeostasis.begin_step();

        // Этап 3: реакция на среду (чувствительность к риску из нейрохимии)
        let cog_pre = self.neurochemistry.compute_cognitive_modulation();
        let threat = world.get_threat(next_pos);
        if threat > 0.0 {
            let risk_scale = (1.0 - cog_pre.risk_sensitivity * 0.25).clamp(0.5, 1.5);
            let effective_threat = threat * risk_scale;
            self.neurochemistry.process_threat(effective_threat);
            self.homeostasis.experience_threat(effective_threat);
        }

        let social = world.get_social_value(next_pos);
        if social > 0.0 && self.companion_in_zone(next_pos, step_agents) {
            self.process_social_event(social);
        }

        let extrinsic_reward = world.get_extrinsic_reward(next_pos, self.goal);

        // Привыкание к партнёрам медленно спадает: разлука возвращает свежесть контакта
        self.social_habituation.retain(|_, habituation| {
            *habituation = (*habituation - 0.01).max(0.0);
            *habituation > 0.0
        });

        // Этап 1: шаг нейрохимической динамики
        self.neurochemistry.step(100);
        self.homeostasis.update(0.1);

        if next_pos != self.position && threat == 0.0 {
            self.homeostasis.explore_success();
        }

        let place_novelty = self
        .homeostasis
        .observe_place((prev_pos.x, prev_pos.y), (next_pos.x, next_pos.y));

        // Ощущение «тепло / холодно» относительно личной цели (если она уже появилась)
        self.last_goal_warmth = match self.goal {
            Some(goal) => {
                let prev_dist = prev_pos.manhattan_distance(goal);
                let next_dist = next_pos.manhattan_distance(goal);
                match next_dist.cmp(&prev_dist) {
                    Ordering::Less => 1.0,
                    Ordering::Greater => -1.0,
                    Ordering::Equal => 0.0,
                }
            }
            None => 0.0,
        };

        // Обновляем позицию
        self.prev_position = prev_pos;
        self.position = next_pos;

        // Этап 1: строим следующее состояние и считаем новизну по ошибке предсказания World Model
        let next_state = self.build_state_vector(world);
        let novelty = tch::no_grad(|| {
            let device = self.vs.device();
            let prev_t = Tensor::from_slice(&prev_state).unsqueeze(0).to_device(device);
            let next_t = Tensor::from_slice(&next_state).unsqueeze(0).to_device(device);
            let action_t = Tensor::from_slice(&[action.to_index()]).to_device(device);
            let pred_next = self.world_model.predict_next_state(&prev_t, &action_t);
            let err = (&pred_next - &next_t).pow_tensor_scalar(2).mean(Kind::Float);
            (err.double_value(&[]) as f32).clamp(0.0, 2.0)
        });

        // Этап 1: новизна состояния = новизна места x ошибка предсказания World Model.
        // Стояние на месте даёт 0, даже если внутреннее состояние чуть меняется.
        let state_novelty = (place_novelty * novelty * cog_pre.attention_focus).clamp(0.0, 2.0);

        self.pending_step = Some(PendingStep {
            prev_state,
            action,
            extrinsic_reward,
            state_novelty,
        });
    }

    /// Завершение шага после социальных контактов: награда, память, обучение
    pub fn finish_step(&mut self, world: &GridWorld) {
        let Some(PendingStep {
            prev_state,
            action,
            extrinsic_reward,
            state_novelty,
        }) = self.pending_step.take()
        else {
            return;
        };
        let next_pos = self.position;
        let next_state = self.build_state_vector(world);

        // Внутренняя награда считается внутри гомеостаза (плюс учёт социальной цены стратегии)
        let intrinsic = self.homeostasis.finish_step(state_novelty);
        let social_action_bias = self
        .action_social_costs
        .get(&action.to_index())
        .copied()
        .unwrap_or(0.0)
        * 0.1;
        let total_reward = extrinsic_reward + intrinsic * 0.3 + social_action_bias;
        self.last_reward = total_reward;
        self.total_reward += total_reward;

        let done = world.is_terminal(next_pos);
        let cog_step = self.neurochemistry.compute_cognitive_modulation();

        // Согласованный критик: и v_curr, и v_next считаются одной сетью actor_critic
        let td_error = tch::no_grad(|| {
            let device = self.vs.device();
            let prev_t = Tensor::from_slice(&prev_state).unsqueeze(0).to_device(device);
            let next_t = Tensor::from_slice(&next_state).unsqueeze(0).to_device(device);
            let v_curr = self.actor_critic.get_value(&prev_t);
            let v_next = if done {
                0.0
            } else {
                self.actor_critic.get_value(&next_t)
            };
            total_reward + cog_step.temporal_discount * v_next - v_curr
        });
        let td_err = td_error.clamp(-10.0, 10.0);
        self.neurochemistry.process_prediction_error(td_err);

        // Этап 5: онлайн-обучение единой связки (HRL со 141-мерным контекстом + RL² MetaLearner)
        let step_lr =
        (self.base_lr * f64::from(cog_step.learning_rate_multiplier)).clamp(1e-6, 1e-2);
        self.optimizer.set_lr(step_lr);

        let next_context = if done {
            vec![0.0_f32; self.last_context.len()]
        } else {
            let next_t = Tensor::from_slice(&next_state)
            .unsqueeze(0)
            .to_device(self.vs.device());
            self.meta_learner
            .preview_context(&next_t, action.to_index(), total_reward)
        };

        let mut hrl_prev_state = Vec::with_capacity(prev_state.len() + self.last_context.len());
        hrl_prev_state.extend_from_slice(&prev_state);
        hrl_prev_state.extend_from_slice(&self.last_context);

        let mut hrl_next_state = Vec::with_capacity(next_state.len() + next_context.len());
        hrl_next_state.extend_from_slice(&next_state);
        hrl_next_state.extend_from_slice(&next_context);

        self.hrl.record_and_update(
            &mut self.optimizer,
            &hrl_prev_state,
            action.to_index(),
                                   &hrl_next_state,
                                   td_err,
                                   done,
                                   self.vs.device(),
        );
        self.meta_learner.record_and_update(
            &mut self.optimizer,
            (&prev_state, &next_state),
                                            action.to_index(),
                                            total_reward,
                                            done,
                                            cog_step.temporal_discount,
        );

        // Этап 1: сохраняем в эпизодическую память
        self.memory.store(Episode {
            state: prev_state,
            action: action.to_index(),
                          reward: total_reward,
                          next_state,
                          done,
                          emotional_valence: self
                          .neurochemistry
                          .compute_cognitive_modulation()
                          .emotional_valence,
                          homeostatic_significance: self.homeostasis.last_drive_reduction().abs(),
                          timestamp: self.neurochemistry.current_timestep_ms,
        });

        // Сброс рекуррентного состояния RL² при завершении эпизода
        if done {
            self.meta_learner.reset_hidden_state();
            self.last_context.fill(0.0);
        }

        // Этап 4 + 6: обучение Actor-Critic и World Model из памяти
        self.learn(world);
    }

    /// Обучение: использует `CognitiveModulation` для learning rate и discount
    fn learn(&mut self, world: &GridWorld) {
        let batch_size = 32;
        if self.memory.len() < batch_size {
            return;
        }

        let cog = self.neurochemistry.compute_cognitive_modulation();
        let batch = self.memory.sample_batch(batch_size);
        let device = self.vs.device();

        let states_flat: Vec<f32> = batch.iter().flat_map(|e| e.state.iter().copied()).collect();
        let next_flat: Vec<f32> = batch
        .iter()
        .flat_map(|e| e.next_state.iter().copied())
        .collect();
        let actions: Vec<i64> = batch.iter().map(|e| e.action).collect();
        let rewards: Vec<f32> = batch.iter().map(|e| e.reward).collect();
        let dones: Vec<f32> = batch
        .iter()
        .map(|e| if e.done { 1.0 } else { 0.0 })
        .collect();

        let bs = batch.len() as i64;
        let states_t = Tensor::from_slice(&states_flat)
        .to_device(device)
        .view([bs, STATE_DIM]);
        let next_t = Tensor::from_slice(&next_flat)
        .to_device(device)
        .view([bs, STATE_DIM]);
        let actions_t = Tensor::from_slice(&actions)
        .to_device(device)
        .unsqueeze(1);
        let rewards_t = Tensor::from_slice(&rewards)
        .to_device(device)
        .unsqueeze(1);
        let dones_t = Tensor::from_slice(&dones)
        .to_device(device)
        .unsqueeze(1);

        let modulated_lr =
        (self.base_lr * f64::from(cog.learning_rate_multiplier)).clamp(1e-6, 1e-2);
        self.optimizer.set_lr(modulated_lr);
        self.actor_critic.batch_update(
            &mut self.optimizer,
            &states_t,
            &actions_t,
            &rewards_t,
            &next_t,
            &dones_t,
            cog.temporal_discount,
        );

        // Этап 6: обучение World Model (реконструкция + предсказание следующего состояния)
        let recon = self.world_model.decode(&self.world_model.encode(&states_t));
        let recon_loss = (&recon - &states_t).pow_tensor_scalar(2).mean(Kind::Float);
        let pred_next = self.world_model.predict_next_state(&states_t, &actions_t);
        let pred_loss = (&pred_next - &next_t).pow_tensor_scalar(2).mean(Kind::Float);
        let wm_loss = (&recon_loss + &pred_loss) * 0.5;
        self.optimizer.zero_grad();
        wm_loss.backward();
        self.optimizer.clip_grad_norm(1.0);
        self.optimizer.step();

        // Оцениваем ошибку реконструкции текущего состояния среды и обновляем ACh (новизна)
        let current_state = self.build_state_vector(world);
        let current_err = tch::no_grad(|| {
            let curr_t = Tensor::from_slice(&current_state)
            .unsqueeze(0)
            .to_device(device);
            let curr_recon = self.world_model.decode(&self.world_model.encode(&curr_t));
            (&curr_recon - &curr_t)
            .pow_tensor_scalar(2)
            .mean(Kind::Float)
            .double_value(&[]) as f32
        });
        let threat_boost = if world.get_threat(self.position) > 0.0 {
            0.1
        } else {
            0.0
        };
        let ach_signal = (current_err * 0.2 + threat_boost).clamp(0.0, 0.5);
        if ach_signal > 0.02 {
            self.neurochemistry
            .phasic_release(4, "hippocampus", ach_signal);
        }
    }

    /// Социальное событие без конкретного партнёра (социальная зона мира)
    pub fn process_social_event(&mut self, quality: f32) {
        self.apply_social_event(quality, 1.0);
    }

    /// Контакт с конкретным партнёром: повторные встречи с тем же агентом
    /// дают всё меньший выброс серотонина (до 15% от свежего контакта).
    pub fn process_social_contact(&mut self, partner_id: usize, quality: f32) {
        let habituation = self
        .social_habituation
        .get(&partner_id)
        .copied()
        .unwrap_or(0.0);
        let serotonin_scale = 1.0 - 0.85 * habituation;
        self.apply_social_event(quality, serotonin_scale);
        self.social_habituation
        .insert(partner_id, (habituation + 0.12).min(1.0));
    }

    fn apply_social_event(&mut self, quality: f32, serotonin_scale: f32) {
        self.homeostasis.social_interaction(quality);
        // Серотонин в PFC (реальная нейрохимия, не заглушка)
        self.neurochemistry
        .phasic_release(1, "prefrontal_cortex", quality * 0.2 * serotonin_scale);
        // Дофамин от социального вознаграждения
        self.neurochemistry
        .phasic_release(0, "nucleus_accumbens", quality * 0.1);
        self.social_status = (self.social_status + quality * 0.1).min(1.0);
    }

    pub fn decision_type_name(&self) -> &'static str {
        "Unified"
    }

    pub fn current_skill_id(&self) -> Option<usize> {
        self.hrl.current_skill
    }
}
