// ======================================================================
// ЭТАП 5: Meta-Learner (RL²) — GRU-based мета-обучение
// Источник: FINAL_INTEGRATION_with_pfc.rs
// Сохранено: recurrent policy с контекстом (state + last_action + last_reward)
// Добавлено:
//   - стохастический выбор действия по softmax с temperature из нейрохимии
//   - онлайн truncated-BPTT обучение по последовательным окнам из 16 шагов
//     (обучаются GRU, policy_head и value_head + entropy bonus + grad clip)
// ======================================================================

use tch::{nn, nn::Module, nn::RNN, Kind, Tensor};

use crate::world::Action;

const RL2_ROLLOUT_LEN: usize = 16;
const RL2_CRITIC_COEF: f64 = 0.5;
const RL2_ENTROPY_COEF: f64 = 0.01;
const RL2_MAX_GRAD_NORM: f64 = 1.0;

struct MetaStep {
    state: Vec<f32>,
    in_action: i64,
    in_reward: f32,
    taken_action: i64,
    reward: f32,
    done: bool,
}

pub struct MetaLearner {
    pub gru: nn::GRU,
    pub policy_head: nn::Sequential,
    pub value_head: nn::Sequential,
    pub hidden_state: Tensor,
    hidden_dim: i64,
    rollout_init_h: Tensor,
    pending_in_action: i64,
    pending_in_reward: f32,
    rollout: Vec<MetaStep>,
}

impl MetaLearner {
    pub fn new(vs: &nn::Path, state_dim: i64, action_dim: i64, hidden_dim: i64) -> Self {
        let ml_path = vs / "meta_learner";

        // Вход GRU: state + one-hot action + reward
        let input_size = state_dim + action_dim + 1;

        let gru = nn::gru(
            &ml_path / "gru",
            input_size,
            hidden_dim,
            nn::RNNConfig::default(),
        );

        let policy_head = nn::seq().add(nn::linear(
            &ml_path / "pol_h",
            hidden_dim,
            action_dim,
            nn::LinearConfig::default(),
        ));

        let value_head = nn::seq().add(nn::linear(
            &ml_path / "val_h",
            hidden_dim,
            1,
            nn::LinearConfig::default(),
        ));

        let hidden_state = Tensor::zeros([1, 1, hidden_dim], (Kind::Float, vs.device()));
        let rollout_init_h = hidden_state.shallow_clone();

        MetaLearner {
            gru,
            policy_head,
            value_head,
            hidden_state,
            hidden_dim,
            rollout_init_h,
            pending_in_action: 0,
            pending_in_reward: 0.0,
            rollout: Vec::with_capacity(RL2_ROLLOUT_LEN),
        }
    }

    fn build_gru_input(state_tensor: &Tensor, in_action: i64, in_reward: f32) -> Tensor {
        let device = state_tensor.device();
        let action_tensor = Tensor::from_slice(&[in_action]).to_device(device);
        let one_hot = action_tensor
            .one_hot(Action::ACTION_DIM)
            .to_kind(Kind::Float);
        let reward_tensor = Tensor::from_slice(&[in_reward])
            .to_device(device)
            .unsqueeze(0);
        Tensor::cat(&[state_tensor.shallow_clone(), one_hot, reward_tensor], 1)
    }

    /// Обновляет рекуррентное состояние GRU по (state, `last_action`, `last_reward`)
    /// и возвращает detached вектор контекста формы [1, `hidden_dim`].
    /// Сохраняет `rollout_init_h` и входные (action, reward) для truncated BPTT.
    pub fn step_context(
        &mut self,
        state_tensor: &Tensor,
        last_action: i64,
        last_reward: f32,
    ) -> Tensor {
        if self.rollout.is_empty() {
            self.rollout_init_h = self.hidden_state.detach().copy();
        }
        self.pending_in_action = last_action;
        self.pending_in_reward = last_reward;

        tch::no_grad(|| {
            let input = Self::build_gru_input(state_tensor, last_action, last_reward);
            let gru_state = self
                .gru
                .step(&input, &nn::GRUState(self.hidden_state.shallow_clone()));
            self.hidden_state = gru_state.value().detach();
            self.hidden_state.squeeze_dim(0)
        })
    }

    /// Предпросмотр следующего вектора контекста GRU без изменения `hidden_state`.
    /// Используется для согласованного `next_state` в Option-Critic HRL.
    pub fn preview_context(
        &self,
        state_tensor: &Tensor,
        last_action: i64,
        last_reward: f32,
    ) -> Vec<f32> {
        tch::no_grad(|| {
            let input = Self::build_gru_input(state_tensor, last_action, last_reward);
            let gru_state = self
                .gru
                .step(&input, &nn::GRUState(self.hidden_state.shallow_clone()));
            let next_h = gru_state.value().squeeze_dim(0);
            Self::tensor_to_vec(&next_h)
        })
    }

    /// Копирует 1D/2D float-тензор на CPU в Vec<f32>.
    pub fn tensor_to_vec(tensor: &Tensor) -> Vec<f32> {
        let flat = tensor.to_device(tch::Device::Cpu).contiguous().view([-1]);
        let len = usize::try_from(flat.size()[0]).expect("tensor length must fit in usize");
        let mut out = vec![0.0_f32; len];
        flat.copy_data(&mut out, len);
        out
    }

    /// Записывает фактический шаг и обучает GRU + `policy_head` + `value_head`
    /// по накопленной последовательности (truncated BPTT).
    /// Состояния передаются парой: до шага и после шага.
    pub fn record_and_update(
        &mut self,
        optimizer: &mut nn::Optimizer,
        (state, next_state): (&[f32], &[f32]),
        taken_action: i64,
        reward: f32,
        done: bool,
        discount: f32,
    ) {
        self.rollout.push(MetaStep {
            state: state.to_vec(),
            in_action: self.pending_in_action,
            in_reward: self.pending_in_reward,
            taken_action,
            reward,
            done,
        });

        if self.rollout.len() >= RL2_ROLLOUT_LEN || done {
            self.flush_update(optimizer, discount, next_state);
        }
    }

    fn flush_update(&mut self, optimizer: &mut nn::Optimizer, discount: f32, next_state: &[f32]) {
        if self.rollout.is_empty() {
            return;
        }

        let device = self.hidden_state.device();
        let t_len = self.rollout.len();

        // Обратный подсчёт дисконтированных возвратов с bootstrap-оценкой value_head
        // для состояния ПОСЛЕ последнего шага окна
        let mut running_return = match self.rollout.last() {
            Some(last) if !last.done => self.get_value(next_state, last.taken_action, last.reward),
            _ => 0.0,
        };
        let mut returns = vec![0.0_f32; t_len];
        for idx in (0..t_len).rev() {
            let step = &self.rollout[idx];
            if step.done {
                running_return = 0.0;
            }
            running_return = step.reward + discount * running_return;
            returns[idx] = running_return;
        }

        // Прямой проход по последовательности с градиентами (truncated BPTT)
        let mut h_state = nn::GRUState(self.rollout_init_h.detach());
        let mut action_logps = Vec::with_capacity(t_len);
        let mut entropies = Vec::with_capacity(t_len);
        let mut values = Vec::with_capacity(t_len);

        for step in &self.rollout {
            let state_t = Tensor::from_slice(&step.state)
                .unsqueeze(0)
                .to_device(device);
            let input = Self::build_gru_input(&state_t, step.in_action, step.in_reward);
            h_state = self.gru.step(&input, &h_state);

            let h = h_state.value().squeeze_dim(0);
            let logits = self.policy_head.forward(&h);
            let log_probs = logits.log_softmax(-1, Kind::Float);
            let probs = log_probs.exp();
            let ent = -(probs * &log_probs).sum_dim_intlist(-1, false, Kind::Float);
            let act_idx = Tensor::from_slice(&[step.taken_action])
                .to_device(device)
                .unsqueeze(1);
            let act_logp = log_probs.gather(1, &act_idx, false).squeeze();
            let val = self.value_head.forward(&h).squeeze();

            action_logps.push(act_logp);
            entropies.push(ent.squeeze());
            values.push(val);
        }

        let logps_t = Tensor::stack(&action_logps, 0);
        let ent_t = Tensor::stack(&entropies, 0).mean(Kind::Float);
        let values_t = Tensor::stack(&values, 0);
        let returns_t = Tensor::from_slice(&returns).to_device(device);

        let td_errors = &returns_t - &values_t;
        let critic_loss = td_errors.pow_tensor_scalar(2).mean(Kind::Float);

        let adv_raw = td_errors.detach();
        let advantages = if t_len > 1 {
            let mean = adv_raw.mean(Kind::Float);
            let std = adv_raw.std(false);
            (&adv_raw - mean) / (std + 1e-6)
        } else {
            adv_raw
        };
        let actor_loss = -(logps_t * advantages).mean(Kind::Float);

        let total_loss =
            actor_loss + RL2_CRITIC_COEF * critic_loss - RL2_ENTROPY_COEF * ent_t;

        optimizer.zero_grad();
        total_loss.backward();
        optimizer.clip_grad_norm(RL2_MAX_GRAD_NORM);
        optimizer.step();

        self.rollout.clear();
    }

    /// Оценка следующего состояния: один шаг GRU вперёд без изменения `hidden_state`
    pub fn get_value(&self, next_state: &[f32], last_action: i64, last_reward: f32) -> f32 {
        tch::no_grad(|| {
            let state_t = Tensor::from_slice(next_state)
                .unsqueeze(0)
                .to_device(self.hidden_state.device());
            let input = Self::build_gru_input(&state_t, last_action, last_reward);
            let gru_state = self
                .gru
                .step(&input, &nn::GRUState(self.hidden_state.shallow_clone()));
            let h = gru_state.value().squeeze_dim(0);
            let value = self.value_head.forward(&h);
            f32::try_from(&value).unwrap()
        })
    }

    pub fn reset_hidden_state(&mut self) {
        self.hidden_state = Tensor::zeros(
            [1, 1, self.hidden_dim],
            (Kind::Float, self.hidden_state.device()),
        );
        self.rollout_init_h = self.hidden_state.shallow_clone();
        self.rollout.clear();
    }
}
