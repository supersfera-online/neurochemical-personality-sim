// ======================================================================
// ЭТАП 1: ОСНОВА — Эпизодическая память
// Источник: main_with_tom.rs (самый старый файл)
// Сохранено: кольцевой буфер, emotional valence, homeostatic significance
// ======================================================================

use std::collections::VecDeque;
use rand::Rng;

#[derive(Clone, Debug)]
pub struct Episode {
    pub state: Vec<f32>,
    pub action: i64,
    pub reward: f32,
    pub next_state: Vec<f32>,
    pub done: bool,
    pub emotional_valence: f32,
    pub homeostatic_significance: f32,
    pub timestamp: u64,
}

pub struct EpisodicMemory {
    buffer: VecDeque<Episode>,
    max_size: usize,
}

impl EpisodicMemory {
    pub fn new(max_size: usize) -> Self {
        EpisodicMemory {
            buffer: VecDeque::with_capacity(max_size.min(65536)),
            max_size,
        }
    }

    pub fn store(&mut self, episode: Episode) {
        if self.buffer.len() >= self.max_size {
            self.buffer.pop_front();
        }
        self.buffer.push_back(episode);
    }

    pub fn sample_batch(&self, batch_size: usize) -> Vec<Episode> {
        if self.is_empty() || batch_size == 0 {
            return Vec::new();
        }
        let mut rng = rand::thread_rng();
        let actual_size = batch_size.min(self.buffer.len());
        let mut samples = Vec::with_capacity(actual_size);

        let latest_ts = self.buffer.back().map_or(0, |ep| ep.timestamp);
        let candidates = if self.buffer.len() > actual_size { 4 } else { 1 };

        for _ in 0..actual_size {
            let mut best_idx = rng.gen_range(0..self.buffer.len());
            let mut best_weight = Self::episode_weight(&self.buffer[best_idx], latest_ts);

            for _ in 1..candidates {
                let idx = rng.gen_range(0..self.buffer.len());
                let w = Self::episode_weight(&self.buffer[idx], latest_ts);
                if w > best_weight {
                    best_weight = w;
                    best_idx = idx;
                }
            }

            samples.push(self.buffer[best_idx].clone());
        }

        samples
    }

    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    /// Приоритет воспроизведения: эмоциональная выраженность, гомеостатическая значимость и давность
    fn episode_weight(ep: &Episode, latest_ts: u64) -> f32 {
        let salience = 0.2 + ep.emotional_valence.abs() + ep.homeostatic_significance.max(0.0);
        let age_ms = latest_ts.saturating_sub(ep.timestamp) as f32;
        let recency = 1.0 / (1.0 + age_ms / 100_000.0);
        salience * (0.5 + 0.5 * recency)
    }
}
