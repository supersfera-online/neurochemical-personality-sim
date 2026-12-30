// ======================================================================
// ЭТАП 3: + Theory of Mind (семантические действия, без сторон света)
// Сохранено ВСЁ: предсказание действий, кооперация, confidence,
//   estimated_goals, социальная ориентация, influence by neurochemistry
// Обновлено: работа с Action::{Explore, ApproachSocial, Withdraw, Aggressive}
//   и вывод вектора движения напрямую из смещения Position
// ======================================================================

use std::collections::HashMap;

use crate::neurochemistry::CognitiveModulation;
use crate::world::{Action, Position};

const fn action_to_slot(action: Action) -> usize {
    match action {
        Action::Explore => 0,
        Action::ApproachSocial => 1,
        Action::Withdraw => 2,
        Action::Aggressive => 3,
    }
}

const fn slot_to_action(slot: usize) -> Action {
    match slot {
        1 => Action::ApproachSocial,
        2 => Action::Withdraw,
        3 => Action::Aggressive,
        _ => Action::Explore,
    }
}

#[derive(Clone, Debug)]
pub struct OtherAgentModel {
    pub current_position: Position,
    pub last_observed_action: Option<Action>,
    pub estimated_goals: Vec<Position>,
    pub estimated_threat_sensitivity: f32,
    pub estimated_social_orientation: f32,
    pub confidence: f32,
    pub interaction_count: usize,
    /// Экспоненциально сглаженные частоты 4 поведенческих стратегий (0..=3)
    pub action_tendencies: [f32; 4],
    /// Последний локальный шаг (dx, dy) для детекции резкого разворота или замирания
    pub last_step_delta: Option<(i32, i32)>,
}

pub struct TheoryOfMind {
    pub other_agent_models: HashMap<usize, OtherAgentModel>,
    pub mentalizing_capacity: f32,
}

impl TheoryOfMind {
    pub fn new() -> Self {
        TheoryOfMind {
            other_agent_models: HashMap::new(),
            mentalizing_capacity: 1.0,
        }
    }

    /// Наблюдение за другим агентом: обновляет пространственную и поведенческую модель
    pub fn observe_other_agent(
        &mut self,
        agent_id: usize,
        observed_pos: Position,
        observed_action: Action,
    ) {
        let had_prior = self.other_agent_models.contains_key(&agent_id);
        let model = self
        .other_agent_models
        .entry(agent_id)
        .or_insert(OtherAgentModel {
            current_position: observed_pos,
            last_observed_action: None,
            estimated_goals: Vec::new(),
                   estimated_threat_sensitivity: 0.5,
                   estimated_social_orientation: 0.5,
                   confidence: 0.0,
                   interaction_count: 0,
                   action_tendencies: [0.25; 4],
                   last_step_delta: None,
        });

        let prev_pos = model.current_position;
        let dx = observed_pos.x - prev_pos.x;
        let dy = observed_pos.y - prev_pos.y;
        let step_dist = prev_pos.manhattan_distance(observed_pos);

        model.interaction_count += 1;
        model.confidence = (model.confidence + 0.1).min(1.0);
        model.current_position = observed_pos;
        model.estimated_goals.retain(|g| *g != observed_pos);

        let mut reversed = false;
        if had_prior {
            if step_dist > 3 {
                // Агент надолго выходил из радиуса видимости — сбрасываем устаревший вектор
                model.estimated_goals.clear();
                model.last_step_delta = None;
            } else if dx != 0 || dy != 0 {
                let step_delta = (dx.signum(), dy.signum());
                let inferred_goal = Position {
                    x: observed_pos.x + step_delta.0,
                    y: observed_pos.y + step_delta.1,
                };
                if !model.estimated_goals.contains(&inferred_goal) {
                    model.estimated_goals.push(inferred_goal);
                }
                if model.estimated_goals.len() > 5 {
                    model.estimated_goals.remove(0);
                }

                reversed = model
                .last_step_delta
                .is_some_and(|(px, py)| px == -step_delta.0 && py == -step_delta.1);
                model.last_step_delta = Some(step_delta);
            } else {
                model.last_step_delta = Some((0, 0));
            }
        }

        // Оценка чувствительности к угрозам: физический разворот и стратегия Withdraw её повышают,
        // а напор Aggressive — снижает
        let threat_delta = match observed_action {
            Action::Withdraw => {
                if reversed {
                    0.06
                } else {
                    0.04
                }
            }
            Action::Aggressive => -0.03,
            Action::Explore | Action::ApproachSocial => {
                if reversed {
                    0.04
                } else {
                    -0.01
                }
            }
        };
        model.estimated_threat_sensitivity =
        (model.estimated_threat_sensitivity + threat_delta).clamp(0.1, 1.0);

        // Оценка социальной ориентации по наблюдаемой поведенческой стратегии ещё до контакта
        let social_delta = match observed_action {
            Action::ApproachSocial => 0.03,
            Action::Explore => 0.0,
            Action::Withdraw => -0.015,
            Action::Aggressive => -0.04,
        };
        model.estimated_social_orientation =
        (model.estimated_social_orientation + social_delta).clamp(0.0, 1.0);

        // Обновляем EMA поведенческих предпочтений агента
        let observed_slot = action_to_slot(observed_action);
        for (slot, tendency) in model.action_tendencies.iter_mut().enumerate() {
            let target = if slot == observed_slot { 1.0 } else { 0.0 };
            *tendency = *tendency * 0.65 + target * 0.35;
        }

        model.last_observed_action = Some(observed_action);
    }

    /// Предсказание следующей поведенческой стратегии другого агента
    pub fn predict_other_action(&self, agent_id: usize) -> Option<Action> {
        let model = self.other_agent_models.get(&agent_id)?;

        if model.confidence < 0.3 || model.last_observed_action.is_none() {
            return None;
        }

        let has_goal_momentum = model
        .estimated_goals
        .iter()
        .map(|goal| model.current_position.manhattan_distance(*goal))
        .min()
        .is_some_and(|dist| dist > 0 && dist <= 5);
        let stayed_put = model.last_step_delta == Some((0, 0));

        let mut scores = model.action_tendencies;

        // Краткосрочная инерция активного скилла HRL и кэшированного плана PFC
        if let Some(last_action) = model.last_observed_action {
            scores[action_to_slot(last_action)] += 0.12;
        }

        // 0: Explore — устойчивое перемещение без высокой тревожности
        if has_goal_momentum && model.estimated_threat_sensitivity <= 0.7 {
            scores[0] += 0.06;
        }
        // 1: ApproachSocial — выраженная социальная ориентация
        scores[1] += (model.estimated_social_orientation - 0.5) * 0.30;
        // 2: Withdraw — высокая чувствительность к угрозе или удержание безопасной клетки
        scores[2] += (model.estimated_threat_sensitivity - 0.5) * 0.35;
        if stayed_put {
            scores[2] += 0.08;
        }
        // 3: Aggressive — низкая социальность, слабая осторожность и напор по траектории
        scores[3] += (0.5 - model.estimated_social_orientation).max(0.0) * 0.25
        + (0.5 - model.estimated_threat_sensitivity).max(0.0) * 0.15;
        if has_goal_momentum && model.estimated_social_orientation < 0.45 {
            scores[3] += 0.06;
        }

        let best_slot = scores
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(slot, _)| slot);

        Some(slot_to_action(best_slot))
    }

    /// Решение о кооперации на основе модели другого агента
    pub fn should_cooperate(&self, agent_id: usize) -> bool {
        self.other_agent_models.get(&agent_id).is_some_and(|model| {
            model.estimated_social_orientation > 0.6 && model.confidence > 0.4
        })
    }

    /// Плавное затухание моделей других агентов раз за шаг
    pub fn decay_models(&mut self) {
        for model in self.other_agent_models.values_mut() {
            model.confidence = (model.confidence - 0.0005).max(0.0);
            model.estimated_social_orientation +=
            (0.5 - model.estimated_social_orientation) * 0.001;
            model.estimated_threat_sensitivity +=
            (0.5 - model.estimated_threat_sensitivity) * 0.001;
            for tendency in &mut model.action_tendencies {
                *tendency += (0.25 - *tendency) * 0.002;
            }
        }
    }

    /// Обновление `ToM` на основе РЕАЛЬНОЙ когнитивной модуляции (из нейрохимии)
    pub fn update_from_neurochemistry(&mut self, cog_mod: &CognitiveModulation) {
        let serotonin_factor = (1.0 + cog_mod.emotional_valence).clamp(0.0, 2.0);
        let base_capacity = 0.5 + (serotonin_factor - 1.0) * 0.3;

        let working_memory_factor = (cog_mod.working_memory_capacity / 7.0).min(1.0);

        self.mentalizing_capacity = (base_capacity * working_memory_factor).clamp(0.1, 1.0);
    }
}

impl Default for TheoryOfMind {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_social_approach_and_enables_cooperation() {
        let mut tom = TheoryOfMind::new();
        for x in 10..15 {
            tom.observe_other_agent(1, Position { x, y: 10 }, Action::ApproachSocial);
        }
        assert_eq!(tom.predict_other_action(1), Some(Action::ApproachSocial));
        assert!(tom.should_cooperate(1));
        let model = &tom.other_agent_models[&1];
        assert!(model.estimated_goals.contains(&Position { x: 15, y: 10 }));
    }

    #[test]
    fn reversal_and_withdraw_raise_threat_sensitivity() {
        let mut tom = TheoryOfMind::new();
        tom.observe_other_agent(2, Position { x: 5, y: 5 }, Action::Explore);
        tom.observe_other_agent(2, Position { x: 6, y: 5 }, Action::Explore);
        let before = tom.other_agent_models[&2].estimated_threat_sensitivity;
        tom.observe_other_agent(2, Position { x: 5, y: 5 }, Action::Withdraw);
        let after = tom.other_agent_models[&2].estimated_threat_sensitivity;
        assert!(after > before);
    }
}
