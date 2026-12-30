// ======================================================================
// ЭТАП 6: World Model — автоэнкодер + action-conditioned GRU-динамика
// Назначение: предсказание следующего состояния мира s_{t+1} по (s_t, a_t)
// Интеграция: state_dim=13 (pos + нейрохимия + гомеостаз + чувство цели),
//   action_dim=4 (one-hot)
// ======================================================================

use tch::{nn, nn::Module, nn::RNN, Kind, Tensor};

pub struct WorldModel {
    pub encoder: nn::Sequential,
    pub decoder: nn::Sequential,
    pub dynamics: nn::GRU,
    action_dim: i64,
}

impl WorldModel {
    pub fn new(vs: &nn::Path, state_dim: i64, action_dim: i64, hidden_dim: i64) -> Self {
        let wm_path = vs / "world_model";

        let encoder = nn::seq()
            .add(nn::linear(
                &wm_path / "enc1",
                state_dim,
                hidden_dim,
                nn::LinearConfig::default(),
            ))
            .add_fn(Tensor::relu)
            .add(nn::linear(
                &wm_path / "enc2",
                hidden_dim,
                hidden_dim,
                nn::LinearConfig::default(),
            ));

        let decoder = nn::seq()
            .add(nn::linear(
                &wm_path / "dec1",
                hidden_dim,
                hidden_dim,
                nn::LinearConfig::default(),
            ))
            .add_fn(Tensor::relu)
            .add(nn::linear(
                &wm_path / "dec2",
                hidden_dim,
                state_dim,
                nn::LinearConfig::default(),
            ));

        // Вход динамики: латентное состояние (hidden_dim) + one-hot действие (action_dim)
        let dynamics = nn::gru(
            &wm_path / "dynamics",
            hidden_dim + action_dim,
            hidden_dim,
            nn::RNNConfig::default(),
        );

        WorldModel {
            encoder,
            decoder,
            dynamics,
            action_dim,
        }
    }

    /// Кодирование состояния в латентное пространство
    pub fn encode(&self, state: &Tensor) -> Tensor {
        self.encoder.forward(state)
    }

    /// Декодирование из латентного пространства
    pub fn decode(&self, latent: &Tensor) -> Tensor {
        self.decoder.forward(latent)
    }

    /// Одношаговое предсказание следующего состояния s_{t+1} по (`s_t`, `a_t`).
    /// Принимает state формы [B, `state_dim`] и actions формы [B] или [B, 1].
    /// Скрытое состояние начинается с `zero_state` и на онлайне, и на случайных батчах,
    /// чтобы обучение на replay-буфере и оценка новизны были согласованы.
    pub fn predict_next_state(&self, state: &Tensor, actions: &Tensor) -> Tensor {
        let latent = self.encode(state);
        let batch_dim = latent.size()[0];

        let actions_1d = actions
            .view([-1])
            .to_kind(Kind::Int64)
            .to_device(state.device());
        debug_assert_eq!(actions_1d.size()[0], batch_dim);

        let action_one_hot = actions_1d.one_hot(self.action_dim).to_kind(Kind::Float);
        let dyn_input = Tensor::cat(&[latent, action_one_hot], 1);

        let init_state = self.dynamics.zero_state(batch_dim);
        let next_state = self.dynamics.step(&dyn_input, &init_state);
        let next_latent = next_state.value().squeeze_dim(0);
        self.decode(&next_latent)
    }
}
