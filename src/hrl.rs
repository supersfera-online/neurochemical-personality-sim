// ======================================================================
// ЭТАП 5: Hierarchical RL — MetaController + Skills (Option-Critic)
// Источник: FINAL_INTEGRATION_with_pfc.rs
// Ключевые улучшения:
//   - стохастический выбор скилла и действия с temperature из CognitiveModulation
//   - онлайн Option-Critic обучение батчами по 16 шагов:
//     * policy активного скилла (policy gradient + entropy bonus)
//     * termination_fn (учится завершать скилл при отрицательном advantage)
//     * meta_controller (учится выбирать скиллы с более высоким advantage)
// ======================================================================

use tch::{nn, nn::Module, Kind, Tensor};

use crate::neurochemistry::CognitiveModulation;

const HRL_ROLLOUT_LEN: usize = 16;
const HRL_ENTROPY_COEF: f64 = 0.01;
const HRL_TERM_COEF: f64 = 0.25;
const HRL_DELIBERATION_COST: f64 = 0.01;
const HRL_MAX_GRAD_NORM: f64 = 1.0;

struct HrlStep {
    state: Vec<f32>,
    next_state: Vec<f32>,
    skill_id: usize,
    action: i64,
    td_error: f32,
}

pub struct MetaController {
    pub network: nn::Sequential,
    pub num_skills: usize,
}

impl MetaController {
    pub fn new(vs: &nn::Path, state_dim: i64, hidden_dim: i64, num_skills: usize) -> Self {
        let network = nn::seq()
            .add(nn::linear(
                vs / "mc_fc1",
                state_dim,
                hidden_dim,
                nn::LinearConfig::default(),
            ))
            .add_fn(Tensor::relu)
            .add(nn::linear(
                vs / "mc_fc2",
                hidden_dim,
                i64::try_from(num_skills).expect("number of skills must fit in i64"),
                nn::LinearConfig::default(),
            ));

        MetaController {
            network,
            num_skills,
        }
    }

    /// Стохастический выбор скилла по softmax с temperature из `CognitiveModulation`
    pub fn select_skill(&self, state_tensor: &Tensor, temperature: f32) -> usize {
        let safe_temp = f64::from(temperature.max(0.05));
        let logits = self.network.forward(state_tensor) / safe_temp;
        let probs = logits.softmax(-1, Kind::Float);
        let picked = usize::try_from(probs.multinomial(1, true).int64_value(&[0, 0])).expect("sampled skill index must fit in usize");
        picked.min(self.num_skills.saturating_sub(1))
    }
}

pub struct Skill {
    pub id: usize,
    pub policy: nn::Sequential,
    pub termination_fn: nn::Sequential,
}

impl Skill {
    pub fn new(
        vs: &nn::Path,
        id: usize,
        state_dim: i64,
        action_dim: i64,
        hidden_dim: i64,
    ) -> Self {
        let skill_path = vs / format!("skill_{id}");

        let policy = nn::seq()
            .add(nn::linear(
                &skill_path / "pol_fc1",
                state_dim,
                hidden_dim,
                nn::LinearConfig::default(),
            ))
            .add_fn(Tensor::relu)
            .add(nn::linear(
                &skill_path / "pol_fc2",
                hidden_dim,
                action_dim,
                nn::LinearConfig::default(),
            ));

        let termination_fn = nn::seq()
            .add(nn::linear(
                &skill_path / "term_fc1",
                state_dim,
                64,
                nn::LinearConfig::default(),
            ))
            .add_fn(Tensor::relu)
            .add(nn::linear(
                &skill_path / "term_fc2",
                64,
                1,
                nn::LinearConfig::default(),
            ));

        Skill {
            id,
            policy,
            termination_fn,
        }
    }

    /// Стохастический выбор действия по softmax с temperature
    pub fn select_action(&self, state_tensor: &Tensor, temperature: f32) -> i64 {
        let safe_temp = f64::from(temperature.max(0.05));
        let logits = self.policy.forward(state_tensor) / safe_temp;
        let probs = logits.softmax(-1, Kind::Float);
        probs.multinomial(1, true).int64_value(&[0, 0])
    }

    /// Терминация скилла. `impulse_control` из `CognitiveModulation`
    pub fn should_terminate(&self, state_tensor: &Tensor, impulse_control: f32) -> bool {
        let logit = self.termination_fn.forward(state_tensor).squeeze();
        let prob_terminate = logit.sigmoid().double_value(&[]);
        let threshold = f64::from((1.0 - impulse_control).clamp(0.15, 0.85));
        prob_terminate > threshold
    }
}

/// Иерархический RL: мета-контроллер выбирает скилл, скилл выбирает действие
pub struct HierarchicalRL {
    pub meta_controller: MetaController,
    pub skills: Vec<Skill>,
    pub current_skill: Option<usize>,
    state_dim: i64,
    rollout: Vec<HrlStep>,
}

impl HierarchicalRL {
    pub fn new(
        vs: &nn::Path,
        state_dim: i64,
        action_dim: i64,
        hidden_dim: i64,
        num_skills: usize,
    ) -> Self {
        let hrl_path = vs / "hrl";

        let meta_controller =
            MetaController::new(&(&hrl_path / "meta"), state_dim, hidden_dim, num_skills);

        let skills: Vec<Skill> = (0..num_skills)
            .map(|i| Skill::new(&hrl_path, i, state_dim, action_dim, hidden_dim))
            .collect();

        HierarchicalRL {
            meta_controller,
            skills,
            current_skill: None,
            state_dim,
            rollout: Vec::with_capacity(HRL_ROLLOUT_LEN),
        }
    }

    /// Выбор действия через HRL. Использует `CognitiveModulation` из РЕАЛЬНОЙ нейрохимии
    pub fn choose_action(&mut self, state_tensor: &Tensor, cog: &CognitiveModulation) -> i64 {
        let temperature = cog.exploration_temperature;
        let impulse_control = cog.impulse_control;

        // Проверка терминации текущего скилла
        if let Some(skill_id) = self.current_skill {
            if self.skills[skill_id].should_terminate(state_tensor, impulse_control) {
                self.current_skill = None;
            }
        }

        // Выбор нового скилла если нужно
        if self.current_skill.is_none() {
            let new_skill = self.meta_controller.select_skill(state_tensor, temperature);
            self.current_skill = Some(self.skills[new_skill].id);
        }

        let active_skill = &self.skills[self.current_skill.unwrap()];
        active_skill.select_action(state_tensor, temperature)
    }

    /// Сохраняет шаг и при накоплении окна (или завершении эпизода) обучает
    /// `meta_controller`, policy и `termination_fn` использованных скиллов.
    pub fn record_and_update(
        &mut self,
        optimizer: &mut nn::Optimizer,
        state: &[f32],
        action: i64,
        next_state: &[f32],
        td_error: f32,
        done: bool,
        device: tch::Device,
    ) {
        let Some(skill_id) = self.current_skill else {
            return;
        };

        self.rollout.push(HrlStep {
            state: state.to_vec(),
            next_state: next_state.to_vec(),
            skill_id,
            action,
            td_error,
        });

        if self.rollout.len() >= HRL_ROLLOUT_LEN || done {
            self.flush_update(optimizer, device);
        }
        if done {
            self.current_skill = None;
        }
    }

    fn flush_update(&mut self, optimizer: &mut nn::Optimizer, device: tch::Device) {
        if self.rollout.is_empty() {
            return;
        }

        let bs = i64::try_from(self.rollout.len()).expect("rollout length must fit in i64");
        let states_flat: Vec<f32> = self
            .rollout
            .iter()
            .flat_map(|s| s.state.iter().copied())
            .collect();
        let next_flat: Vec<f32> = self
            .rollout
            .iter()
            .flat_map(|s| s.next_state.iter().copied())
            .collect();
        let skill_ids: Vec<i64> = self.rollout.iter().map(|s| i64::try_from(s.skill_id).expect("skill id must fit in i64")).collect();
        let actions: Vec<i64> = self.rollout.iter().map(|s| s.action).collect();
        let td_errors: Vec<f32> = self.rollout.iter().map(|s| s.td_error).collect();

        let states_t = Tensor::from_slice(&states_flat)
            .to_device(device)
            .view([bs, self.state_dim]);
        let next_t = Tensor::from_slice(&next_flat)
            .to_device(device)
            .view([bs, self.state_dim]);
        let skills_t = Tensor::from_slice(&skill_ids)
            .to_device(device)
            .unsqueeze(1);
        let adv_raw = Tensor::from_slice(&td_errors)
            .to_device(device)
            .unsqueeze(1);
        let advantages = if bs > 1 {
            let mean = adv_raw.mean(Kind::Float);
            let std = adv_raw.std(false);
            (&adv_raw - mean) / (std + 1e-6)
        } else {
            adv_raw
        };

        // 1. Обновление MetaController: усиливаем скиллы с положительным advantage
        let meta_logits = self.meta_controller.network.forward(&states_t);
        let meta_log_probs = meta_logits.log_softmax(-1, Kind::Float);
        let meta_probs = meta_log_probs.exp();
        let meta_entropy = -(meta_probs * &meta_log_probs)
            .sum_dim_intlist(-1, false, Kind::Float)
            .mean(Kind::Float);
        let picked_skill_logp = meta_log_probs.gather(1, &skills_t, false);
        let meta_loss =
            -(picked_skill_logp * &advantages).mean(Kind::Float) - HRL_ENTROPY_COEF * meta_entropy;

        // 2. Обновление policy и termination_fn по каждому использованному скиллу
        let mut skill_loss = Tensor::zeros([], (Kind::Float, device));
        let mut active_skill_groups = 0_u32;

        for (sid, skill) in self.skills.iter().enumerate() {
            let indices: Vec<i64> = self
                .rollout
                .iter()
                .enumerate()
                .filter_map(|(idx, step)| (step.skill_id == sid).then_some(i64::try_from(idx).expect("rollout index must fit in i64")))
                .collect();
            if indices.is_empty() {
                continue;
            }
            active_skill_groups += 1;

            let idx_t = Tensor::from_slice(&indices).to_device(device);
            let s_states = states_t.index_select(0, &idx_t);
            let s_next = next_t.index_select(0, &idx_t);
            let s_adv = advantages.index_select(0, &idx_t);
            let s_actions_vec: Vec<i64> = indices.iter().map(|&i| actions[usize::try_from(i).expect("rollout index must fit in usize")]).collect();
            let s_actions = Tensor::from_slice(&s_actions_vec)
                .to_device(device)
                .unsqueeze(1);

            let pol_logits = skill.policy.forward(&s_states);
            let pol_log_probs = pol_logits.log_softmax(-1, Kind::Float);
            let pol_probs = pol_log_probs.exp();
            let pol_entropy = -(pol_probs * &pol_log_probs)
                .sum_dim_intlist(-1, false, Kind::Float)
                .mean(Kind::Float);
            let act_logp = pol_log_probs.gather(1, &s_actions, false);
            let pol_loss = -(act_logp * &s_adv).mean(Kind::Float) - HRL_ENTROPY_COEF * pol_entropy;

            // Option-Critic termination: при отрицательном advantage тянем beta вверх
            let beta = skill.termination_fn.forward(&s_next).sigmoid();
            let term_loss = (beta * (&s_adv + HRL_DELIBERATION_COST)).mean(Kind::Float);

            skill_loss = skill_loss + pol_loss + HRL_TERM_COEF * term_loss;
        }

        let total_loss = if active_skill_groups > 0 {
            meta_loss + skill_loss / f64::from(active_skill_groups)
        } else {
            meta_loss
        };

        optimizer.zero_grad();
        total_loss.backward();
        optimizer.clip_grad_norm(HRL_MAX_GRAD_NORM);
        optimizer.step();

        self.rollout.clear();
    }
}
