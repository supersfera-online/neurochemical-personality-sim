// ======================================================================
// ЭТАП 1: ОСНОВА — Гомеостатический модуль
// Источник: main_with_tom.rs (самый старый файл)
// Сохранено ВСЁ: setpoints, homeostatic error, intrinsic motivation,
//   threat/social/explore events
// ======================================================================

#[derive(Clone, Debug)]
pub struct HomeostaticState {
    pub safety: f32,
    pub safety_setpoint: f32,
    pub social_connection: f32,
    pub social_setpoint: f32,
    pub curiosity: f32,
    pub curiosity_decay: f32,
    /// Драйв, зафиксированный в начале шага
    drive_before: f32,
    /// Снижение драйва за последний завершённый шаг
    last_drive_reduction: f32,
    /// Сколько раз агент уже побывал в клетке: для новизны места
    visit_counts: std::collections::HashMap<(i32, i32), u64>,
}

impl HomeostaticState {
    pub fn new() -> Self {
        HomeostaticState {
            safety: 1.0,
            safety_setpoint: 0.8,
            social_connection: 0.5,
            social_setpoint: 0.6,
            curiosity: 1.0,
            curiosity_decay: 0.998,
            drive_before: 0.0,
            last_drive_reduction: 0.0,
            visit_counts: std::collections::HashMap::new(),
        }
    }

    /// Пассивная динамика: безопасность восстанавливается, связь убывает, любопытство затухает
    pub fn update(&mut self, dt: f32) {
        self.safety = (self.safety + 0.01 * dt).min(1.0);
        self.social_connection -= 0.005 * dt;
        self.social_connection = self.social_connection.clamp(0.0, 1.0);
        self.curiosity *= self.curiosity_decay.powf(dt);
    }

    /// Текущий гомеостатический драйв (Keramati and Gutkin, 2014).
    ///
    /// Безопасность — односторонний дефицит: нехватка ниже целевого уровня штрафуется,
    /// запас выше целевого уровня (вплоть до 1.0) безопасен и драйв не увеличивает.
    /// Социальная связь — двустороннее расстояние: и изоляция, и переизбыток
    /// контактов (скученность в углу) увеличивают драйв.
    ///
    /// Драйв = 1.5 * нехватка безопасности + 0.8 * |цель связи - текущая связь|
    pub fn get_homeostatic_error(&self) -> f32 {
        let safety_error = 1.5 * (self.safety_setpoint - self.safety).max(0.0);
        let social_error = 0.8 * (self.social_setpoint - self.social_connection).abs();
        safety_error + social_error
    }

    /// Начало шага: запомнить драйв до угроз, контактов, дрейфа и исследования.
    /// Социальные контакты из main происходят между началом и концом шага,
    /// поэтому их эффект входит в награду этого же шага.
    pub fn begin_step(&mut self) {
        self.drive_before = self.get_homeostatic_error();
    }

    /// Новизна места. Если агент не сдвинулся, новизна 0.
    /// Иначе 1 / (1 + число прошлых визитов в эту клетку).
    /// Вызывать один раз за шаг: метод учитывает визит.
    pub fn observe_place(&mut self, from: (i32, i32), to: (i32, i32)) -> f32 {
        let visits_before = self.visit_counts.get(&to).copied().unwrap_or(0);
        let visits_before = f32::from(u16::try_from(visits_before).unwrap_or(u16::MAX));
        let place_novelty = if to == from {
            0.0
        } else {
            1.0 / (1.0 + visits_before)
        };
        *self.visit_counts.entry(to).or_insert(0) += 1;
        place_novelty
    }

    /// Снижение драйва, посчитанное в последнем завершённом шаге.
    pub fn last_drive_reduction(&self) -> f32 {
        self.last_drive_reduction
    }

    /// Награда гомеостатического RL: снижение драйва плюс бонус любопытства.
    ///
    /// Награда = (драйв до шага - драйв после шага) + любопытство * новизна * 0.5.
    /// Снижение положительно, когда шаг уменьшил ошибку, и отрицательно,
    /// когда ухудшил её. Бонус любопытства только при положительной новизне.
    pub fn finish_step(&mut self, state_novelty: f32) -> f32 {
        self.last_drive_reduction = self.drive_before - self.get_homeostatic_error();
        let curiosity_bonus = if state_novelty > 0.0 {
            self.curiosity * state_novelty * 0.5
        } else {
            0.0
        };
        self.last_drive_reduction + curiosity_bonus
    }

    /// Переживание угрозы: снижает безопасность
    pub fn experience_threat(&mut self, intensity: f32) {
        self.safety -= intensity;
        self.safety = self.safety.max(0.0);
    }

    /// Социальное взаимодействие: повышает связь и обновляет любопытство
    pub fn social_interaction(&mut self, quality: f32) {
        self.social_connection = (self.social_connection + quality).min(1.0);
        self.curiosity = (self.curiosity + 0.05).min(1.0);
    }

    /// Успешное исследование: всплеск любопытства
    pub fn explore_success(&mut self) {
        self.curiosity = (self.curiosity + 0.1).min(1.0);
    }
}

impl Default for HomeostaticState {
    fn default() -> Self {
        Self::new()
    }
}
