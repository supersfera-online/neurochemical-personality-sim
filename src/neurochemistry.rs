// ======================================================================
// ЭТАП 1: ОСНОВА — Биофизически согласованная нейрохимическая модель
// Сохранены все публичные типы и методы для совместимости с этапами 2–7.
// Исправлено:
//   1. Точный аналитический интегратор ОДУ выброса и клиренса + быстрая
//      синаптическая фракция (убирает одношаговую задержку мотивации).
//   2. Мультипликативное разделение базовой чувствительности, гомологической
//      десенсибилизации (GRK/beta-arrestin) и гетеросинаптического контура (ACh -> DA).
//   3. Разделение плотности рецепторов B_max (receptor_density) и аффинности
//      1/K_d (binding_affinity) с гомеостатическим ресинтезом после стресса.
//   4. Двухступенчатое непрерывное вовлечение осей стресса LC-NE и HPA.
//   5. Шаг кросс-системных правил без клонирования String и лишних аллокаций.
// ======================================================================

use std::collections::HashMap;

/// Постоянная времени опорожнения фазического везикулярного пула (в масштабированных мс)
const RELEASE_TAU_MS: f32 = 100.0;
/// Постоянная времени затухания гетеросинаптической модуляции усиления (мс)
const HETERO_MOD_TAU_MS: f32 = 2_500.0;
/// Постоянная времени белкового ресинтеза и возврата рецепторов на мембрану (мс симуляции)
const RECEPTOR_TURNOVER_TAU_MS: f32 = 30_000.0;

// --- Рецепторная модель ---

#[derive(Clone, Debug)]
pub struct ReceptorState {
    /// Итоговый коэффициент усиления каскада:
    /// base_sensitivity * (1 - 0.8 * current_desensitization) * (1 + hetero_modulation)
    pub sensitivity: f32,
    /// Индивидуальная базовая чувствительность подтипа рецептора
    pub base_sensitivity: f32,
    pub desensitization_rate: f32,
    /// Гомологическая десенсибилизация собственным агонистом в [0.0, 1.0]
    pub current_desensitization: f32,
    /// Накопленная гетеросинаптическая модуляция усиления (например, ACh -> D1)
    pub hetero_modulation: f32,
    /// Относительная поверхностная плотность рецепторов B_max / B_max_0
    pub receptor_density: f32,
    pub base_density: f32,
    /// Химическая аффинность к лиганду (~ 1 / K_d)
    pub binding_affinity: f32,
}

impl ReceptorState {
    pub fn new(
        base_sensitivity: f32,
        desensitization_rate: f32,
        binding_affinity: f32,
    ) -> Self {
        ReceptorState {
            sensitivity: base_sensitivity,
            base_sensitivity,
            desensitization_rate,
            current_desensitization: 0.0,
            hetero_modulation: 0.0,
            receptor_density: 1.0,
            base_density: 1.0,
            binding_affinity,
        }
    }

    #[inline]
    pub fn recompute_effective_sensitivity(&mut self) {
        let homologous = 1.0 - self.current_desensitization * 0.8;
        let heterosynaptic = 1.0 + self.hetero_modulation;
        self.sensitivity =
            (self.base_sensitivity * homologous * heterosynaptic).clamp(0.2, 1.8);
    }
}

// --- Нейротрансмиттерный регион ---

#[derive(Clone, Debug)]
pub struct NeurotransmitterRegion {
    pub concentration: f32,
    pub baseline: f32,
    pub release_rate: f32,
    pub reuptake_rate: f32,
    pub decay_halflife_ms: f32,
    pub receptors: HashMap<String, ReceptorState>,
}

// --- Временные масштабы нейромодуляции ---

#[derive(Clone, Copy, Debug)]
pub enum TemporalScale {
    Fast,   // дофамин, норэпинефрин — сотни миллисекунд (объёмная передача)
    Medium, // серотонин, ацетилхолин — секунды
    Slow,   // кортизол (ось HPA) — десятки секунд / минуты модельного времени
}

// --- Нейромодуляторная система (один нейротрансмиттер) ---

#[derive(Clone, Debug)]
pub struct NeuromodulatorSystem {
    pub regions: HashMap<String, NeurotransmitterRegion>,
    pub temporal_scale: TemporalScale,
}

// --- Кросс-системные взаимодействия ---

#[derive(Clone, Copy, Debug)]
pub enum ModulationType {
    Facilitation,
    Inhibition,
    SensitivityModulation,
    ReleaseModulation,
    ReceptorDensityChange,
}

#[derive(Clone, Debug)]
pub struct InteractionRule {
    pub source_system: usize,
    pub source_region: String,
    pub target_system: usize,
    pub target_region: String,
    pub modulation_type: ModulationType,
    pub strength: f32,
    pub threshold: f32,
    pub time_constant_ms: f32,
}

// --- Полное нейрохимическое состояние ---

pub struct NeurochemicalState {
    pub dopamine: NeuromodulatorSystem,
    pub serotonin: NeuromodulatorSystem,
    pub norepinephrine: NeuromodulatorSystem,
    pub cortisol: NeuromodulatorSystem,
    pub acetylcholine: NeuromodulatorSystem,
    pub interaction_rules: Vec<InteractionRule>,
    pub current_timestep_ms: u64,
}

// --- Когнитивная модуляция (выход нейрохимии → поведение) ---

#[derive(Clone, Debug)]
pub struct CognitiveModulation {
    pub learning_rate_multiplier: f32,
    pub exploration_temperature: f32,
    pub risk_sensitivity: f32,
    pub working_memory_capacity: f32,
    pub emotional_valence: f32,
    pub temporal_discount: f32,
    pub attention_focus: f32,
    pub impulse_control: f32,
}

impl NeurochemicalState {
    /// Создаёт нейрохимическую модель с 5 системами и регионами мозга
    pub fn new() -> Self {
        let dopamine = NeuromodulatorSystem {
            regions: HashMap::from([(
                "nucleus_accumbens".into(),
                NeurotransmitterRegion {
                    concentration: 0.4,
                    baseline: 0.4,
                    release_rate: 0.0,
                    reuptake_rate: 0.85,
                    // Объёмный клиренс DAT во внеклеточном пространстве NAcc (FSCV: ~250–400 мс)
                    decay_halflife_ms: 250.0,
                    receptors: HashMap::from([(
                        "D1".into(),
                        ReceptorState::new(1.1, 0.018, 0.85),
                    )]),
                },
            )]),
            temporal_scale: TemporalScale::Fast,
        };

        let serotonin = NeuromodulatorSystem {
            regions: HashMap::from([(
                "prefrontal_cortex".into(),
                NeurotransmitterRegion {
                    concentration: 0.6,
                    baseline: 0.6,
                    release_rate: 0.0,
                    reuptake_rate: 0.3,
                    decay_halflife_ms: 3_600_000.0,
                    receptors: HashMap::from([(
                        "5HT1A".into(),
                        ReceptorState::new(1.0, 0.001, 0.8),
                    )]),
                },
            )]),
            temporal_scale: TemporalScale::Medium,
        };

        let norepinephrine = NeuromodulatorSystem {
            regions: HashMap::from([(
                "locus_coeruleus".into(),
                NeurotransmitterRegion {
                    concentration: 0.4,
                    baseline: 0.4,
                    release_rate: 0.0,
                    reuptake_rate: 0.6,
                    decay_halflife_ms: 200.0,
                    receptors: HashMap::from([(
                        "alpha2".into(),
                        ReceptorState::new(1.0, 0.012, 0.7),
                    )]),
                },
            )]),
            temporal_scale: TemporalScale::Fast,
        };

        let cortisol = NeuromodulatorSystem {
            regions: HashMap::from([(
                "systemic".into(),
                NeurotransmitterRegion {
                    concentration: 0.3,
                    baseline: 0.3,
                    release_rate: 0.0,
                    // Отрицательная обратная связь оси HPA в масштабе поведенческого прогона
                    reuptake_rate: 0.30,
                    decay_halflife_ms: 3_600_000.0,
                    receptors: HashMap::new(),
                },
            )]),
            temporal_scale: TemporalScale::Slow,
        };

        let acetylcholine = NeuromodulatorSystem {
            regions: HashMap::from([(
                "hippocampus".into(),
                NeurotransmitterRegion {
                    concentration: 0.35,
                    baseline: 0.35,
                    release_rate: 0.0,
                    reuptake_rate: 0.5,
                    decay_halflife_ms: 400.0,
                    receptors: HashMap::from([(
                        "M1".into(),
                        ReceptorState::new(1.0, 0.008, 0.75),
                    )]),
                },
            )]),
            temporal_scale: TemporalScale::Medium,
        };

        let interaction_rules = vec![
            // DA -> NE: усиление возбуждения и бодрости при повышенном дофамине
            InteractionRule {
                source_system: 0,
                source_region: "nucleus_accumbens".into(),
                target_system: 2,
                target_region: "locus_coeruleus".into(),
                modulation_type: ModulationType::Facilitation,
                strength: 0.08,
                threshold: 0.45,
                time_constant_ms: 500.0,
            },
            // Cortisol -> 5HT: стресс подавляет серотонин в PFC
            InteractionRule {
                source_system: 3,
                source_region: "systemic".into(),
                target_system: 1,
                target_region: "prefrontal_cortex".into(),
                modulation_type: ModulationType::Inhibition,
                strength: 0.08,
                threshold: 0.40,
                time_constant_ms: 2000.0,
            },
            // 5HT -> DA: серотонин сдерживает импульсивные всплески дофамина
            InteractionRule {
                source_system: 1,
                source_region: "prefrontal_cortex".into(),
                target_system: 0,
                target_region: "nucleus_accumbens".into(),
                modulation_type: ModulationType::Inhibition,
                strength: 0.05,
                threshold: 0.65,
                time_constant_ms: 1000.0,
            },
            // ACh -> DA: ацетилхолин модулирует усиление каскада D1-рецепторов
            InteractionRule {
                source_system: 4,
                source_region: "hippocampus".into(),
                target_system: 0,
                target_region: "nucleus_accumbens".into(),
                modulation_type: ModulationType::SensitivityModulation,
                strength: 0.08,
                threshold: 0.40,
                time_constant_ms: 1500.0,
            },
            // NE -> ACh: активация LC запускает фазический выброс ацетилхолина в гиппокампе
            InteractionRule {
                source_system: 2,
                source_region: "locus_coeruleus".into(),
                target_system: 4,
                target_region: "hippocampus".into(),
                modulation_type: ModulationType::ReleaseModulation,
                strength: 0.06,
                threshold: 0.45,
                time_constant_ms: 800.0,
            },
            // Cortisol -> DA: затяжной кортизол обратимо снижает плотность D1 (B_max)
            InteractionRule {
                source_system: 3,
                source_region: "systemic".into(),
                target_system: 0,
                target_region: "nucleus_accumbens".into(),
                modulation_type: ModulationType::ReceptorDensityChange,
                strength: 0.03,
                threshold: 0.50,
                time_constant_ms: 5000.0,
            },
        ];

        NeurochemicalState {
            dopamine,
            serotonin,
            norepinephrine,
            cortisol,
            acetylcholine,
            interaction_rules,
            current_timestep_ms: 0,
        }
    }

    /// Доступ к системе по индексу (0=DA, 1=5HT, 2=NE, 3=Cort, 4=ACh)
    pub fn get_system_mut(&mut self, idx: usize) -> Option<&mut NeuromodulatorSystem> {
        match idx {
            0 => Some(&mut self.dopamine),
            1 => Some(&mut self.serotonin),
            2 => Some(&mut self.norepinephrine),
            3 => Some(&mut self.cortisol),
            4 => Some(&mut self.acetylcholine),
            _ => None,
        }
    }

    pub fn get_system(&self, idx: usize) -> Option<&NeuromodulatorSystem> {
        match idx {
            0 => Some(&self.dopamine),
            1 => Some(&self.serotonin),
            2 => Some(&self.norepinephrine),
            3 => Some(&self.cortisol),
            4 => Some(&self.acetylcholine),
            _ => None,
        }
    }

    /// Рецепторный выход по уравнению Хилла — Ленгмюра:
    /// E = (B_max * sensitivity) * ([L] * affinity) / ([L] * affinity + 0.5)
    pub fn get_receptor_output(&self, system_idx: usize, region: &str, receptor: &str) -> f32 {
        let Some(system) = self.get_system(system_idx) else {
            return 0.0;
        };

        system
            .regions
            .get(region)
            .and_then(|r| {
                r.receptors.get(receptor).map(|rec| {
                    let effective = r.concentration.max(0.0) * rec.binding_affinity;
                    let occupancy = effective / (effective + 0.5);
                    occupancy * rec.receptor_density * rec.sensitivity
                })
            })
            .unwrap_or(0.0)
    }

    /// Фазический выброс нейромедиатора:
    /// быстрая синаптическая компонента сразу отражается во внеклеточной концентрации
    /// (доступна к началу следующего тика), остаток поступает в везикулярный пул release_rate.
    pub fn phasic_release(&mut self, system_idx: usize, region: &str, amount: f32) {
        if let Some(sys) = self.get_system_mut(system_idx) {
            let fast_fraction = match sys.temporal_scale {
                TemporalScale::Fast => 0.30,
                TemporalScale::Medium => 0.15,
                TemporalScale::Slow => 0.0,
            };
            if let Some(r) = sys.regions.get_mut(region) {
                let immediate = amount * fast_fraction;
                let sustained = amount - immediate;
                r.concentration = (r.concentration + immediate).clamp(0.0, 2.0);
                r.release_rate = (r.release_rate + sustained).clamp(-2.0, 2.0);
            }
        }
    }

    /// Шаг временной динамики: точное интегрирование выброса и клиренса,
    /// гомологическая/гетеросинаптическая адаптация рецепторов и ресинтез B_max.
    pub fn step(&mut self, dt_ms: u64) {
        if dt_ms == 0 {
            return;
        }
        let dt = dt_ms as f32;
        let r_rel = 1.0 / RELEASE_TAU_MS;
        let hetero_decay = (-dt / HETERO_MOD_TAU_MS).exp();
        let density_alpha = 1.0 - (-dt / RECEPTOR_TURNOVER_TAU_MS).exp();

        for sys in [
            &mut self.dopamine,
            &mut self.serotonin,
            &mut self.norepinephrine,
            &mut self.cortisol,
            &mut self.acetylcholine,
        ] {
            let scale_factor = match sys.temporal_scale {
                TemporalScale::Fast => 1.0,
                TemporalScale::Medium => 0.25,
                TemporalScale::Slow => 0.05,
            };
            let scaled_dt = dt * scale_factor;

            for region in sys.regions.values_mut() {
                region.release_rate = region.release_rate.clamp(-2.0, 2.0);

                let half_life_rate = if region.decay_halflife_ms > 0.0 {
                    std::f32::consts::LN_2 / region.decay_halflife_ms
                } else {
                    0.0
                };
                let reuptake_component = region.reuptake_rate.max(0.0) / 1000.0;
                let k = half_life_rate + reuptake_component;

                // Точное решение линейного ОДУ:
                // dx/du = r_rel * R0 * exp(-r_rel * u) - k * x(u), где x = C - C_baseline
                let x0 = region.concentration - region.baseline;
                let r0 = region.release_rate;
                let exp_clear = (-k * scaled_dt).exp();
                let exp_rel = (-r_rel * scaled_dt).exp();

                let release_transient = if r0 != 0.0 {
                    let diff = k - r_rel;
                    if diff.abs() > 1e-6 {
                        r0 * (r_rel / diff) * (exp_rel - exp_clear)
                    } else {
                        r0 * (r_rel * scaled_dt) * exp_rel
                    }
                } else {
                    0.0
                };

                region.concentration =
                    (region.baseline + x0 * exp_clear + release_transient).clamp(0.0, 2.0);
                region.release_rate = r0 * exp_rel;
                if region.release_rate.abs() < 1e-6 {
                    region.release_rate = 0.0;
                }

                // Рецепторная пластичность: гомологическая десенсибилизация, затухание
                // гетеросинаптического сдвига и медленный ресинтез плотности B_max.
                let excess = (region.concentration - region.baseline).max(0.0);
                let recov_rate = 0.005 / 100.0;
                for rec in region.receptors.values_mut() {
                    let up_rate = (rec.desensitization_rate * excess) / 100.0;
                    let total_rate = up_rate + recov_rate;
                    if total_rate > 0.0 {
                        let steady = up_rate / total_rate;
                        rec.current_desensitization = (steady
                            + (rec.current_desensitization - steady)
                                * (-total_rate * scaled_dt).exp())
                        .clamp(0.0, 1.0);
                    }

                    rec.hetero_modulation *= hetero_decay;
                    if rec.hetero_modulation.abs() < 1e-6 {
                        rec.hetero_modulation = 0.0;
                    }

                    rec.receptor_density = (rec.receptor_density
                        + (rec.base_density - rec.receptor_density) * density_alpha)
                        .clamp(0.35, 1.2);

                    rec.recompute_effective_sensitivity();
                }
            }
        }

        // Кросс-системные взаимодействия по снимку концентраций (без клонирования правил)
        let mut stack_levels = [0.0_f32; 16];
        let mut heap_levels = Vec::new();
        let rule_count = self.interaction_rules.len();
        let levels_slice: &mut [f32] = if rule_count <= stack_levels.len() {
            &mut stack_levels[..rule_count]
        } else {
            heap_levels.resize(rule_count, 0.0);
            &mut heap_levels[..]
        };

        for (slot, rule) in levels_slice.iter_mut().zip(self.interaction_rules.iter()) {
            *slot = self
                .get_system(rule.source_system)
                .and_then(|s| s.regions.get(rule.source_region.as_str()))
                .map_or(0.0, |r| r.concentration);
        }

        let NeurochemicalState {
            dopamine,
            serotonin,
            norepinephrine,
            cortisol,
            acetylcholine,
            interaction_rules,
            ..
        } = self;

        for (rule, &source_conc) in interaction_rules.iter().zip(levels_slice.iter()) {
            if source_conc <= rule.threshold {
                continue;
            }

            let excess = source_conc - rule.threshold;
            let tau = rule.time_constant_ms.max(1.0);
            let alpha = 1.0 - (-dt / tau).exp();
            let delta = excess * rule.strength * alpha;

            let target_sys = match rule.target_system {
                0 => Some(&mut *dopamine),
                1 => Some(&mut *serotonin),
                2 => Some(&mut *norepinephrine),
                3 => Some(&mut *cortisol),
                4 => Some(&mut *acetylcholine),
                _ => None,
            };

            if let Some(sys) = target_sys {
                if let Some(target_region) = sys.regions.get_mut(rule.target_region.as_str()) {
                    match rule.modulation_type {
                        ModulationType::Facilitation => {
                            target_region.concentration =
                                (target_region.concentration + delta).clamp(0.0, 2.0);
                        }
                        ModulationType::Inhibition => {
                            target_region.concentration =
                                (target_region.concentration - delta).clamp(0.0, 2.0);
                        }
                        ModulationType::SensitivityModulation => {
                            for rec in target_region.receptors.values_mut() {
                                rec.hetero_modulation =
                                    (rec.hetero_modulation + delta).clamp(-0.5, 0.6);
                                rec.recompute_effective_sensitivity();
                            }
                        }
                        ModulationType::ReleaseModulation => {
                            target_region.release_rate =
                                (target_region.release_rate + delta).clamp(-2.0, 2.0);
                        }
                        ModulationType::ReceptorDensityChange => {
                            for rec in target_region.receptors.values_mut() {
                                rec.receptor_density =
                                    (rec.receptor_density - delta).clamp(0.35, 1.2);
                            }
                        }
                    }
                }
            }
        }

        self.current_timestep_ms += dt_ms;
    }

    /// Конвертирует нейрохимическое состояние в когнитивные параметры
    pub fn compute_cognitive_modulation(&self) -> CognitiveModulation {
        let da_nacc = self.get_receptor_output(0, "nucleus_accumbens", "D1");
        let sero_pfc = self.get_receptor_output(1, "prefrontal_cortex", "5HT1A");
        let cortisol_level = self.cortisol_level();
        let ne_lc = self.get_receptor_output(2, "locus_coeruleus", "alpha2");
        let ach_hipp = self.get_receptor_output(4, "hippocampus", "M1");

        let learning_rate_multiplier = {
            let da_boost = da_nacc;
            let stress_penalty = (1.0 - cortisol_level.min(1.0) * 0.5).max(0.1);
            (da_boost * stress_penalty).clamp(0.1, 3.0)
        };

        let exploration_temperature = {
            let ne_drive = ne_lc * 2.0;
            let da_curiosity = da_nacc * 0.5;
            (ne_drive + da_curiosity).clamp(0.5, 3.0)
        };

        let risk_sensitivity = {
            let reward_seeking = da_nacc * 1.5;
            let harm_avoidance = (1.0 - sero_pfc) * 1.2;
            let stress = cortisol_level * 0.8;
            (reward_seeking - harm_avoidance - stress).clamp(-2.0, 2.0)
        };

        let emotional_valence = {
            let positive = da_nacc * 1.5;
            let negative = (1.0 - sero_pfc) * 1.0 + cortisol_level * 0.5;
            (positive - negative).clamp(-1.0, 1.0)
        };

        let temporal_discount = {
            let patience = (da_nacc * 0.4 + sero_pfc * 0.6).min(1.0);
            0.9 + patience * 0.09
        };

        let impulse_control = (0.5 + sero_pfc * 1.0 - cortisol_level * 0.4).clamp(0.2, 1.5);

        let working_memory_capacity = (7.0 + 2.0 * (da_nacc - 0.4)
            - (ne_lc - 0.5).abs() * 2.0
            - (cortisol_level - 0.3).max(0.0) * 3.0)
            .clamp(3.0, 9.0);

        CognitiveModulation {
            learning_rate_multiplier,
            exploration_temperature,
            risk_sensitivity,
            working_memory_capacity,
            emotional_valence,
            temporal_discount,
            attention_focus: (0.5 + ach_hipp * 1.5).clamp(0.3, 2.0),
            impulse_control,
        }
    }

    /// TD-ошибка → плавный дофаминовый всплеск или пауза VTA без ступенчатого разрыва
    pub fn process_prediction_error(&mut self, td_error: f32) {
        let pos_excess = (td_error - 0.05).max(0.0);
        let neg_excess = (-td_error - 0.05).max(0.0);

        if pos_excess > 0.0 {
            let burst_amount = (pos_excess * 2.0).min(1.0);
            self.phasic_release(0, "nucleus_accumbens", burst_amount);
        } else if neg_excess > 0.0 {
            let dip_amount = (neg_excess * 1.5).min(0.8);
            self.phasic_release(0, "nucleus_accumbens", -dip_amount);
        }
    }

    /// Угроза → двухступенчатый ответ:
    /// 1. Быстрая ось бдительности LC–NE включается градуально уже на слабых угрозах (> 0.05).
    /// 2. Эндокринная ось HPA (кортизол) подключается на выраженных угрозах (> 0.20)
    ///    либо при затяжном норадренергическом возбуждении голубого пятна.
    pub fn process_threat(&mut self, threat_level: f32) {
        if threat_level <= 0.0 {
            return;
        }

        let ne_excess = (threat_level - 0.05).max(0.0);
        if ne_excess > 0.0 {
            let ne_burst = (ne_excess * 0.85).min(0.8);
            self.phasic_release(2, "locus_coeruleus", ne_burst);
        }

        let ne_sustained = (self.norepinephrine_level() - 0.55).max(0.0) * 0.25;
        let effective_hpa_drive = (threat_level + ne_sustained - 0.20).max(0.0);
        if effective_hpa_drive > 0.0 {
            let cort_burst = (effective_hpa_drive * 0.55).min(0.6);
            self.phasic_release(3, "systemic", cort_burst);
        }
    }

    pub fn dopamine_level(&self) -> f32 {
        self.dopamine
            .regions
            .get("nucleus_accumbens")
            .map_or(0.0, |r| r.concentration)
    }

    pub fn serotonin_level(&self) -> f32 {
        self.serotonin
            .regions
            .get("prefrontal_cortex")
            .map_or(0.0, |r| r.concentration)
    }

    pub fn cortisol_level(&self) -> f32 {
        self.cortisol
            .regions
            .get("systemic")
            .map_or(0.0, |r| r.concentration)
    }

    pub fn norepinephrine_level(&self) -> f32 {
        self.norepinephrine
            .regions
            .get("locus_coeruleus")
            .map_or(0.0, |r| r.concentration)
    }

    pub fn acetylcholine_level(&self) -> f32 {
        self.acetylcholine
            .regions
            .get("hippocampus")
            .map_or(0.0, |r| r.concentration)
    }
}

impl Default for NeurochemicalState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phasic_dopamine_retains_volume_peak_and_relaxes() {
        let mut neuro = NeurochemicalState::new();
        neuro.phasic_release(0, "nucleus_accumbens", 0.5);
        // Быстрая синаптическая доля видна сразу до вызова step
        assert!(neuro.dopamine_level() > 0.50);

        neuro.step(100);
        // После первого тика объёмный пик не гасится в ноль
        assert!(neuro.dopamine_level() > 0.60);

        for _ in 0..30 {
            neuro.step(100);
        }
        assert!((neuro.dopamine_level() - 0.4).abs() < 0.02);
    }

    #[test]
    fn heterosynaptic_ach_accumulates_and_preserves_d1_base_sensitivity() {
        let mut neuro = NeurochemicalState::new();
        neuro.step(100);
        let d1_quiet = neuro.dopamine.regions["nucleus_accumbens"].receptors["D1"].sensitivity;
        assert!((d1_quiet - 1.1).abs() < 1e-3);

        for _ in 0..15 {
            neuro.acetylcholine.regions.get_mut("hippocampus").unwrap().concentration = 0.85;
            neuro.step(100);
        }
        let d1 = &neuro.dopamine.regions["nucleus_accumbens"].receptors["D1"];
        assert!(d1.hetero_modulation > 0.02);
        assert!(d1.sensitivity > 1.12);
    }

    #[test]
    fn cortisol_downregulates_density_reversibly_without_changing_affinity() {
        let mut neuro = NeurochemicalState::new();
        for _ in 0..80 {
            neuro.cortisol.regions.get_mut("systemic").unwrap().concentration = 1.2;
            neuro.step(100);
        }
        let d1_stressed = &neuro.dopamine.regions["nucleus_accumbens"].receptors["D1"];
        let stressed_density = d1_stressed.receptor_density;
        assert!(stressed_density < 0.95);
        assert!((d1_stressed.binding_affinity - 0.85).abs() < 1e-6);

        neuro.cortisol.regions.get_mut("systemic").unwrap().concentration = 0.3;
        for _ in 0..400 {
            neuro.step(100);
        }
        let recovered_density =
            neuro.dopamine.regions["nucleus_accumbens"].receptors["D1"].receptor_density;
        assert!(recovered_density > stressed_density);
        assert!(recovered_density > 0.96);
    }

    #[test]
    fn mild_threat_recruits_lc_ne_before_hpa_cortisol() {
        let mut neuro = NeurochemicalState::new();
        neuro.process_threat(0.18);
        neuro.step(100);
        assert!(neuro.norepinephrine_level() > 0.45);
        assert!((neuro.cortisol_level() - 0.30).abs() < 1e-4);

        neuro.process_threat(0.55);
        neuro.step(100);
        assert!(neuro.cortisol_level() > 0.30);
    }
}