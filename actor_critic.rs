// ======================================================================
// ЭТАП 4: Actor-Critic — нейросетевой RL
// Источник: main_with_tom.rs (богатая версия с 3-слойной сетью)
// Сохранено: temperature-based exploration, TD-error update
// Добавлено: entropy bonus, нормализация advantages, clip_grad_norm(1.0)
// Интеграция: state_dim=13 (pos + нейрохимия + гомеостаз + чувство цели),
//   learning_rate_multiplier и temporal_discount из CognitiveModulation
// ======================================================================

use tch::{nn, nn::Module, Kind, Tensor};

const ENTROPY_COEF: f64 = 0.01;
const CRITIC_COEF: f64 = 0.5;
const MAX_GRAD_NORM: f64 = 1.0;

pub struct ActorCritic {
    pub actor: nn::Sequential,
    pub critic: nn::Sequential,
}

impl ActorCritic {
    pub fn new(vs: &nn::Path, state_dim: i64, action_dim: i64, hidden_dim: i64) -> Self {
        let actor = nn::seq()
            .add(nn::linear(
                vs / "actor_fc1",
                state_dim,
                hidden_dim,
                nn::LinearConfig::default(),
            ))
            .add_fn(Tensor::relu)
            .add(nn::linear(
                vs / "actor_fc2",
                hidden_dim,
                hidden_dim / 2,
                nn::LinearConfig::default(),
            ))
            .add_fn(Tensor::relu)
            .add(nn::linear(
                vs / "actor_fc3",
                hidden_dim / 2,
                action_dim,
                nn::LinearConfig::default(),
            ));

        let critic = nn::seq()
            .add(nn::linear(
                vs / "critic_fc1",
                state_dim,
                hidden_dim,
                nn::LinearConfig::default(),
            ))
            .add_fn(Tensor::relu)
            .add(nn::linear(
                vs / "critic_fc2",
                hidden_dim,
                hidden_dim / 2,
                nn::LinearConfig::default(),
            ))
            .add_fn(Tensor::relu)
            .add(nn::linear(
                vs / "critic_fc3",
                hidden_dim / 2,
                1,
                nn::LinearConfig::default(),
            ));

        ActorCritic { actor, critic }
    }

    /// Оценка состояния критиком
    pub fn get_value(&self, state_tensor: &Tensor) -> f32 {
        let value = self.critic.forward(state_tensor);
        value.double_value(&[0, 0]) as f32
    }

    /// Пакетное обновление с параметрами из `CognitiveModulation`:
    /// TD-ошибка критика + policy gradient с нормализованными advantages
    /// + entropy bonus + ограничение нормы градиентов.
    pub fn batch_update(
        &self,
        optimizer: &mut nn::Optimizer,
        states: &Tensor,
        actions: &Tensor,
        rewards: &Tensor,
        next_states: &Tensor,
        dones: &Tensor,
        discount: f32,
    ) {
        let values = self.critic.forward(states);
        let next_values = self.critic.forward(next_states).detach();

        let targets = rewards + f64::from(discount) * &next_values * (1.0 - dones);
        let td_errors = &targets - &values;

        // Critic loss: MSE of TD errors
        let critic_loss = td_errors.pow_tensor_scalar(2).mean(Kind::Float);

        // Actor loss: policy gradient с нормализованными advantages + entropy bonus
        let logits = self.actor.forward(states);
        let log_probs = logits.log_softmax(-1, Kind::Float);
        let probs = log_probs.exp();
        let entropy = -(probs * &log_probs)
            .sum_dim_intlist(-1, false, Kind::Float)
            .mean(Kind::Float);

        let action_log_probs = log_probs.gather(1, actions, false);
        let adv_raw = td_errors.detach();
        let advantages = if adv_raw.size()[0] > 1 {
            let mean = adv_raw.mean(Kind::Float);
            let std = adv_raw.std(false);
            (&adv_raw - mean) / (std + 1e-6)
        } else {
            adv_raw
        };
        let actor_loss = -(action_log_probs * advantages).mean(Kind::Float);

        let total_loss = &actor_loss + CRITIC_COEF * &critic_loss - ENTROPY_COEF * &entropy;

        optimizer.zero_grad();
        total_loss.backward();
        optimizer.clip_grad_norm(MAX_GRAD_NORM);
        optimizer.step();
    }
}
