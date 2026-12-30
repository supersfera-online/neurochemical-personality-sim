// ======================================================================
// ЭТАП 2: PFC Planner на базе ядра Evolution (SupersphereEngine)
// Адаптирован под мир без стен и 4 семантические стратегии Action:
//   0: Explore, 1: ApproachSocial, 2: Withdraw, 3: Aggressive
//
// Что реализовано:
//   1. Битовое ядро Evolution (u64): прямой проход эпох (_unfold), матрица
//      совместной достижимости фактов (mates), доминаторы путей (through),
//      допустимая нижняя оценка least(steps, price), коммутативное отсечение
//      last_steps (leads/ties), фильтрация избыточных шагов (purpose + tight)
//      и поддержка расходуемых фактов (consumes).
//   2. Семантика Supersphere: сначала минимизируется длина пути (steps),
//      при равной длине выбирается меньшая суммарная сложность (mass).
//   3. Замкнутый граф нейрохимических предикатов: корректное распознавание
//      достигнутого гомеостаза (FACT_HOMEOSTASIS_STABLE возвращает None и
//      отдаёт управление RL² + HRL), реакция на смену top_goal без задержки TTL
//      и связь с гиппокампальным ацетилхолином (ACh -> knowledge_gained).
//   4. Семантический скоринг apply_plan_step и стресс-вето gate_action:
//      подавление Action::Aggressive при стрессе и согласование шагов GOAP
//      с поведенческими стратегиями агента.
// ======================================================================

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};

use rand::Rng;

use crate::homeostasis::HomeostaticState;
use crate::neurochemistry::NeurochemicalState;
use crate::world::Action;

const MAX_FACTS: usize = 64;
const MAX_RULES: usize = 64;
const MAX_PLAN_STEPS: usize = 32;
const DEFAULT_EFFORT: i32 = 4_096;
const PRICE_SCALE: f64 = 1_000_000_000.0;

#[inline]
fn scale_price(price: f64) -> i64 {
    (price * PRICE_SCALE).round() as i64
}

/// Итератор по индексам установленных битов в u64
#[derive(Clone, Copy)]
struct BitIter(u64);

impl Iterator for BitIter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            None
        } else {
            let idx = self.0.trailing_zeros() as usize;
            self.0 &= self.0 - 1;
            Some(idx)
        }
    }
}

/// Лексикографическое сравнение двух множеств индексов правил одинаковой мощности
#[inline]
fn makers_lex_lt(mask_a: u64, mask_b: u64) -> bool {
    let diff = mask_a ^ mask_b;
    if diff == 0 {
        return false;
    }
    let lowest = diff.trailing_zeros();
    (mask_a & (1_u64 << lowest)) != 0
}

/// Оценка последствий одной из 4 поведенческих стратегий агента (без стен)
#[derive(Debug, Clone, Copy)]
pub struct StepOption {
    pub action: i64,
    pub threat: f32,
    pub social: f32,
    pub unvisited: bool,
}

/// Правило домена (аналог `InformationRemnant` из `SupersphereEngine`).
/// `mass` задаёт цену/сложность шага: среди путей равной длины побеждает меньшая сумма `mass`.
#[derive(Debug, Clone)]
pub struct ValueRule {
    pub name: &'static str,
    pub preconditions: &'static [&'static str],
    pub effects: &'static [&'static str],
    pub consumes: &'static [&'static str],
    pub mass: f32,
}

impl ValueRule {
    pub const fn new(
        name: &'static str,
        preconditions: &'static [&'static str],
        effects: &'static [&'static str],
        mass: f32,
    ) -> Self {
        ValueRule {
            name,
            preconditions,
            effects,
            consumes: &[],
            mass,
        }
    }

    #[allow(dead_code)]
    pub const fn with_consumes(
        name: &'static str,
        preconditions: &'static [&'static str],
        effects: &'static [&'static str],
        consumes: &'static [&'static str],
        mass: f32,
    ) -> Self {
        ValueRule {
            name,
            preconditions,
            effects,
            consumes,
            mass,
        }
    }
}

/// Результат анализа достижимости домена (аналог `supersphere_analyze_domain`)
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomainAnalysis {
    pub reachable_facts: Vec<&'static str>,
    pub unreachable_preconditions: Vec<&'static str>,
    pub grounded_actions: usize,
}

#[derive(Clone, Copy, Debug)]
struct CompiledRemnant {
    name: &'static str,
    pre: u64,
    eff: u64,
    use_mask: u64,
    mass: f64,
}

/// Стандартные предикаты нейрохимического состояния мира (фиксированные младшие биты)
const FACT_UNSAFE: usize = 0;
const FACT_SAFE: usize = 1;
const FACT_SAFETY_MET: usize = 2;
const FACT_ISOLATED: usize = 3;
const FACT_SOCIAL_MET: usize = 4;
const FACT_UNDER_THREAT: usize = 5;
const FACT_STRESS_REDUCED: usize = 6;
const FACT_CURIOUS: usize = 7;
const FACT_REWARD_SIGNAL: usize = 8;
const FACT_SEROTONIN_HIGH: usize = 9;
const FACT_KNOWLEDGE_GAINED: usize = 10;
const FACT_HOMEOSTASIS_STABLE: usize = 11;
const FACT_COOPERATION_DONE: usize = 12;
const FACT_REWARD_OBTAINED: usize = 13;
const FACT_EXPERIENCE_STORED: usize = 14;

const BUILTIN_FACTS: [&str; 15] = [
    "unsafe",
"safe",
"safety_met",
"isolated",
"social_met",
"under_threat",
"stress_reduced",
"curious",
"reward_signal",
"serotonin_high",
"knowledge_gained",
"homeostasis_stable",
"cooperation_done",
"reward_obtained",
"experience_stored",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct InlinePath {
    steps: [u8; MAX_PLAN_STEPS],
    len: u8,
}

impl InlinePath {
    #[inline]
    const fn empty() -> Self {
        InlinePath {
            steps: [0; MAX_PLAN_STEPS],
            len: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.steps[..self.len as usize]
    }

    #[inline]
    fn prepend(&self, step: u8) -> Option<Self> {
        let cur_len = self.len as usize;
        if cur_len >= MAX_PLAN_STEPS {
            return None;
        }
        let mut next = InlinePath::empty();
        next.steps[0] = step;
        next.steps[1..=cur_len].copy_from_slice(&self.steps[..cur_len]);
        next.len = (cur_len + 1) as u8;
        Some(next)
    }

    #[inline]
    fn sorted_key(&self) -> Self {
        let mut copy = *self;
        copy.steps[..copy.len as usize].sort_unstable();
        copy
    }
}

#[derive(Clone, Copy, Debug)]
struct Unfinished;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KnownCost {
    Solved(u32, i64),
    Collapse,
}

struct WayLink {
    goals: u64,
    done: u32,
    paid: f64,
    parent: Option<usize>,
}

struct CostEntry {
    est_steps: u32,
    est_price: i64,
    neg_done: i32,
    order: u64,
    paid: f64,
    way_idx: usize,
}

impl PartialEq for CostEntry {
    fn eq(&self, other: &Self) -> bool {
        self.order == other.order
    }
}

impl Eq for CostEntry {}

impl PartialOrd for CostEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CostEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.est_steps, self.est_price, self.neg_done, self.order).cmp(&(
            other.est_steps,
            other.est_price,
            other.neg_done,
            other.order,
        ))
    }
}

struct PathEntry {
    bound_steps: u32,
    bound_price: i64,
    neg_len: i32,
    unknown_flag: u8,
    order: u64,
    price: f64,
    goals: u64,
    path: InlinePath,
    trail: [u64; MAX_PLAN_STEPS],
    trail_len: u8,
    uses: [u64; MAX_PLAN_STEPS],
}

impl PartialEq for PathEntry {
    fn eq(&self, other: &Self) -> bool {
        self.order == other.order
    }
}

impl Eq for PathEntry {}

impl PartialOrd for PathEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PathEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        (
            self.bound_steps,
         self.bound_price,
         self.neg_len,
         self.unknown_flag,
         self.order,
        )
        .cmp(&(
            other.bound_steps,
            other.bound_price,
            other.neg_len,
            other.unknown_flag,
            other.order,
        ))
    }
}

/// Ядро обратного поиска Evolution из `SupersphereEngine` на битовых масках u64
struct Evolution<'a> {
    remnants: &'a [CompiledRemnant],
    symmetry: u64,
    effort: i32,
    reached: u64,
    era: [u8; MAX_FACTS],
    able_mask: u64,
    by_era: [u8; MAX_RULES],
    by_era_len: usize,
    spends: bool,
    lasting: u64,
    sources: [u64; MAX_FACTS],
    share: [f64; MAX_FACTS],
    toll: [f64; MAX_FACTS],
    plain: bool,
    mates: [u64; MAX_FACTS],
    mates_ready: bool,
    leads: [u64; MAX_FACTS],
    ties: [u64; MAX_RULES],
    moves_ready: bool,
    through: [u64; MAX_FACTS],
    through_ready: bool,
    known: HashMap<u64, KnownCost>,
}

impl<'a> Evolution<'a> {
    fn new(remnants: &'a [CompiledRemnant], symmetry: u64, effort: i32) -> Self {
        let mut era = [u8::MAX; MAX_FACTS];
        for f in BitIter(symmetry) {
            era[f] = 0;
        }

        // _unfold(): волновой расчёт самой ранней эпохи появления каждого факта
        let mut reached = symmetry;
        let mut fired_rules = 0_u64;
        let mut now = 0_u8;
        loop {
            let mut ready_wave = 0_u64;
            for (i, r) in remnants.iter().enumerate() {
                let bit = 1_u64 << i;
                if (fired_rules & bit) == 0 && (r.pre & !reached) == 0 {
                    ready_wave |= bit;
                }
            }
            if ready_wave == 0 {
                break;
            }
            fired_rules |= ready_wave;
            now = now.saturating_add(1);

            let mut new_facts = 0_u64;
            for i in BitIter(ready_wave) {
                new_facts |= remnants[i].eff & !reached;
            }
            if new_facts == 0 {
                break;
            }
            for f in BitIter(new_facts) {
                era[f] = now;
            }
            reached |= new_facts;
        }

        let mut able_mask = 0_u64;
        let mut used_up = 0_u64;
        let mut all_single_pre = true;
        let mut by_era = [0_u8; MAX_RULES];
        let mut by_era_len = 0_usize;

        for (i, r) in remnants.iter().enumerate() {
            if (r.pre & !reached) == 0 {
                able_mask |= 1_u64 << i;
                used_up |= r.use_mask;
                if r.pre.count_ones() >= 2 {
                    all_single_pre = false;
                }
                by_era[by_era_len] = i as u8;
                by_era_len += 1;
            }
        }

        // Сортировка шагов по самой ранней эпохе готовности их предусловий
        by_era[..by_era_len].sort_by_key(|&idx| {
            let pre = remnants[idx as usize].pre;
            BitIter(pre).map(|f| era[f]).max().unwrap_or(0)
        });

        let spends = used_up != 0;
        let lasting = symmetry & !used_up;
        let mut sources = [0_u64; MAX_FACTS];
        for &idx in &by_era[..by_era_len] {
            let i = idx as usize;
            for fact in BitIter(remnants[i].eff & !lasting) {
                sources[fact] |= 1_u64 << i;
            }
        }

        let mut share = [0.0_f64; MAX_FACTS];
        let mut toll = [0.0_f64; MAX_FACTS];
        for (fact, &makers) in sources.iter().enumerate() {
            if makers != 0 && (symmetry & (1_u64 << fact)) == 0 {
                let mut max_new = 1_u32;
                let mut min_toll = f64::INFINITY;
                for i in BitIter(makers) {
                    let n = (remnants[i].eff & !symmetry).count_ones().max(1);
                    if n > max_new {
                        max_new = n;
                    }
                    let unit = remnants[i].mass / f64::from(n);
                    if unit < min_toll {
                        min_toll = unit;
                    }
                }
                share[fact] = 1.0 / f64::from(max_new);
                toll[fact] = min_toll;
            }
        }

        let plain = !spends && all_single_pre;

        Evolution {
            remnants,
            symmetry,
            effort,
            reached,
            era,
            able_mask,
            by_era,
            by_era_len,
            spends,
            lasting,
            sources,
            share,
            toll,
            plain,
            mates: [0; MAX_FACTS],
            mates_ready: false,
            leads: [0; MAX_FACTS],
            ties: [0; MAX_RULES],
            moves_ready: false,
            through: [0; MAX_FACTS],
            through_ready: false,
            known: HashMap::new(),
        }
    }

    #[inline]
    fn spend(&mut self, amount: i32) -> Result<(), Unfinished> {
        self.effort -= amount;
        if self.effort < 0 {
            Err(Unfinished)
        } else {
            Ok(())
        }
    }

    fn ensure_mates(&mut self) {
        if self.mates_ready {
            return;
        }
        let mut alive = self.symmetry;
        for f in BitIter(self.symmetry) {
            self.mates[f] = alive;
        }
        let mut changed = true;
        while changed {
            changed = false;
            for pos in 0..self.by_era_len {
                let i = self.by_era[pos] as usize;
                let r = &self.remnants[i];
                let mut beside = alive;
                for f in BitIter(r.pre) {
                    beside &= self.mates[f];
                }
                if (r.pre & !beside) != 0 {
                    continue;
                }
                alive |= r.eff;
                beside = (beside & !r.use_mask) | r.eff;
                for f in BitIter(r.eff) {
                    let new_bits = beside & !self.mates[f];
                    if new_bits != 0 {
                        changed = true;
                        self.mates[f] |= new_bits;
                        let f_bit = 1_u64 << f;
                        for other in BitIter(new_bits) {
                            self.mates[other] |= f_bit;
                        }
                    }
                }
            }
        }
        self.mates_ready = true;
    }

    #[inline]
    fn possible(&mut self, goals: u64) -> bool {
        if (goals & !self.reached) != 0 {
            return false;
        }
        if !self.spends {
            return true;
        }
        self.ensure_mates();
        for f in BitIter(goals) {
            if (goals & !self.mates[f]) != 0 {
                return false;
            }
        }
        true
    }

    #[allow(dead_code)]
    fn reachable_mask(&mut self) -> u64 {
        if !self.spends {
            return self.reached;
        }
        let mut mask = 0_u64;
        let candidates = self.reached;
        for f in BitIter(candidates) {
            let bit = 1_u64 << f;
            if self.possible(bit) {
                mask |= bit;
            }
        }
        mask
    }

    #[inline]
    fn before(&mut self, i: usize, goals: u64) -> Option<u64> {
        let step = &self.remnants[i];
        if (step.use_mask & goals) != 0 {
            return None;
        }
        let needed = ((goals & !step.eff) | step.pre) & !self.lasting;
        self.possible(needed).then_some(needed)
    }

    fn ensure_moves(&mut self) {
        if self.moves_ready {
            return;
        }
        let mut need = [0_u64; MAX_FACTS];
        let mut make = [0_u64; MAX_FACTS];
        let mut spend = [0_u64; MAX_FACTS];

        for i in BitIter(self.able_mask) {
            let r = &self.remnants[i];
            let bit = 1_u64 << i;
            for f in BitIter(r.pre & !self.lasting) {
                need[f] |= bit;
            }
            for f in BitIter(r.eff & !self.lasting) {
                make[f] |= bit;
            }
            for f in BitIter(r.use_mask & !self.lasting) {
                spend[f] |= bit;
            }
        }

        for i in BitIter(self.able_mask) {
            let r = &self.remnants[i];
            let mut mask = 0_u64;
            for f in BitIter(r.eff) {
                mask |= need[f];
            }
            for f in BitIter(r.use_mask) {
                mask |= need[f] | make[f];
            }
            for f in BitIter(r.pre) {
                mask |= spend[f];
            }
            self.ties[i] = mask & !(1_u64 << i);
        }

        let mut changed = true;
        while changed {
            changed = false;
            for pos in 0..self.by_era_len {
                let i = self.by_era[pos] as usize;
                let r = &self.remnants[i];
                let mut mask = 1_u64 << i;
                for f in BitIter(r.pre) {
                    mask |= self.leads[f];
                }
                for f in BitIter(r.eff & !self.lasting) {
                    if (mask & !self.leads[f]) != 0 {
                        self.leads[f] |= mask;
                        changed = true;
                    }
                }
            }
        }
        self.moves_ready = true;
    }

    fn last_steps(&mut self, goals: u64) -> u64 {
        if goals.count_ones() > 1 {
            self.ensure_moves();
            let mut about = 0_u64;
            for f in BitIter(goals) {
                about |= self.leads[f];
            }
            let mut best_free: Option<u64> = None;
            for f in BitIter(goals & !self.symmetry) {
                let makers = self.sources[f];
                if makers == 0 {
                    continue;
                }
                let is_free = BitIter(makers).all(|i| (self.ties[i] & about) == 0);
                if is_free {
                    best_free = Some(match best_free {
                        None => makers,
                        Some(cur) => {
                            let m_cnt = makers.count_ones();
                            let c_cnt = cur.count_ones();
                            if m_cnt < c_cnt || (m_cnt == c_cnt && makers_lex_lt(makers, cur)) {
                                makers
                            } else {
                                cur
                            }
                        }
                    });
                }
            }
            if let Some(free_makers) = best_free {
                return free_makers;
            }
        }

        let mut union_makers = 0_u64;
        for f in BitIter(goals) {
            union_makers |= self.sources[f];
        }
        union_makers
    }

    fn ensure_through(&mut self) {
        if self.through_ready {
            return;
        }
        let mut init_mask = self.symmetry;
        let mut changed = true;
        while changed {
            changed = false;
            for pos in 0..self.by_era_len {
                let i = self.by_era[pos] as usize;
                let r = &self.remnants[i];
                if (r.pre & !init_mask) != 0 {
                    continue;
                }
                let mut via = 0_u64;
                for f in BitIter(r.pre) {
                    via |= self.through[f];
                }
                for f in BitIter(r.eff & !self.symmetry) {
                    let f_bit = 1_u64 << f;
                    let candidate = via | f_bit;
                    let next = if (init_mask & f_bit) != 0 {
                        self.through[f] & candidate
                    } else {
                        candidate
                    };
                    if (init_mask & f_bit) == 0 || next != self.through[f] {
                        init_mask |= f_bit;
                        self.through[f] = next;
                        changed = true;
                    }
                }
            }
        }
        self.through_ready = true;
    }

    fn least(&mut self, goals: u64) -> (u32, f64) {
        let need = if self.plain {
            goals
        } else {
            self.ensure_through();
            let mut acc = 0_u64;
            for f in BitIter(goals) {
                acc |= self.through[f];
            }
            acc
        };

        let mut shares = 0.0_f64;
        let mut total_toll = 0.0_f64;
        for f in BitIter(need) {
            shares += self.share[f];
            total_toll += self.toll[f];
        }
        let max_era = BitIter(goals)
        .map(|f| u32::from(self.era[f]))
        .max()
        .unwrap_or(0);
        let share_steps = (shares - 1e-9).max(0.0).ceil() as u32;
        (max_era.max(share_steps), total_toll)
    }

    fn cost(&mut self, goals: u64) -> Result<Option<(u32, f64)>, Unfinished> {
        if (goals & !self.symmetry) == 0 {
            return Ok(Some((0, 0.0)));
        }
        if let Some(&cached) = self.known.get(&goals) {
            return Ok(match cached {
                KnownCost::Solved(s, p) => Some((s, p as f64 / PRICE_SCALE)),
                      KnownCost::Collapse => None,
            });
        }
        if self.plain && goals.count_ones() < 2 {
            return Ok(Some(self.least(goals)));
        }

        let (init_steps, init_price) = self.least(goals);
        let mut ways = Vec::with_capacity(16);
        ways.push(WayLink {
            goals,
            done: 0,
            paid: 0.0,
            parent: None,
        });

        let mut order = 0_u64;
        let mut frontier = BinaryHeap::new();
        frontier.push(Reverse(CostEntry {
            est_steps: init_steps,
            est_price: scale_price(init_price),
                              neg_done: 0,
                              order,
                              paid: 0.0,
                              way_idx: 0,
        }));
        order += 1;

        let mut seen = HashSet::new();
        while let Some(Reverse(entry)) = frontier.pop() {
            let now = ways[entry.way_idx].goals;
            if !seen.insert(now) {
                continue;
            }

            let rest: Option<(u32, f64)> = if (now & !self.symmetry) == 0 {
                Some((0, 0.0))
            } else {
                match self.known.get(&now).copied() {
                    Some(KnownCost::Solved(s, p)) => Some((s, p as f64 / PRICE_SCALE)),
                    Some(KnownCost::Collapse) => continue,
                    None => None,
                }
            };

            if let Some((rest_steps, rest_price)) = rest {
                let cur_done = ways[entry.way_idx].done;
                let total_steps = rest_steps + cur_done;
                let total_price = rest_price + entry.paid;
                let mut cursor = Some(entry.way_idx);
                while let Some(idx) = cursor {
                    let link = &ways[idx];
                    self.known.insert(
                        link.goals,
                        KnownCost::Solved(
                            total_steps - link.done,
                            scale_price(total_price - link.paid),
                        ),
                    );
                    cursor = link.parent;
                }
                return Ok(match self.known.get(&goals).copied() {
                    Some(KnownCost::Solved(s, p)) => Some((s, p as f64 / PRICE_SCALE)),
                          _ => None,
                });
            }

            let candidates = self.last_steps(now);
            let cur_done = ways[entry.way_idx].done;
            for i in BitIter(candidates) {
                let Some(earlier) = self.before(i, now) else {
                    continue;
                };
                if seen.contains(&earlier) {
                    continue;
                }
                let (steps_left, price_left) = match self.known.get(&earlier).copied() {
                    Some(KnownCost::Collapse) => continue,
                    Some(KnownCost::Solved(s, p)) => (s, p as f64 / PRICE_SCALE),
                    None => self.least(earlier),
                };
                self.spend(1)?;
                let done = cur_done + 1;
                let paid = entry.paid + self.remnants[i].mass;
                let way_idx = ways.len();
                ways.push(WayLink {
                    goals: earlier,
                    done,
                    paid,
                    parent: Some(entry.way_idx),
                });
                frontier.push(Reverse(CostEntry {
                    est_steps: done + steps_left,
                    est_price: scale_price(paid + price_left),
                                      neg_done: -(done as i32),
                                      order,
                                      paid,
                                      way_idx,
                }));
                order += 1;
            }
        }

        for dead in seen {
            self.known.insert(dead, KnownCost::Collapse);
        }
        Ok(None)
    }

    fn tight(&mut self, path: &InlinePath, target: u64) -> Result<bool, Unfinished> {
        let sorted = path.sorted_key();
        let mut own = [CompiledRemnant {
            name: "",
            pre: 0,
            eff: 0,
            use_mask: 0,
            mass: 1.0,
        }; MAX_RULES];
        let mut own_len = 0_usize;
        let mut prev: Option<u8> = None;
        for &step_idx in sorted.as_slice() {
            if prev != Some(step_idx) {
                own[own_len] = self.remnants[step_idx as usize];
                own_len += 1;
                prev = Some(step_idx);
            }
        }

        let mut sub = Evolution::new(&own[..own_len], self.symmetry, self.effort);
        let res = sub.cost(target & !sub.lasting)?;
        self.effort = sub.effort;
        Ok(res.map_or(false, |(steps, _)| steps as usize == path.len()))
    }

    fn purpose(
        &self,
        i: usize,
        goals: u64,
        path: &InlinePath,
        uses: &[u64; MAX_PLAN_STEPS],
    ) -> Option<[u64; MAX_PLAN_STEPS]> {
        let mut left = self.remnants[i].eff;
        let mut kept = [0_u64; MAX_PLAN_STEPS];
        kept[0] = left & goals;
        if kept[0] == 0 {
            return None;
        }
        for idx in 0..path.len() {
            let j = path.steps[idx] as usize;
            let mut u = uses[idx];
            if left != 0 {
                u &= !left;
                if u == 0 {
                    return None;
                }
                left &= !self.remnants[j].use_mask;
            }
            kept[idx + 1] = u;
        }
        Some(kept)
    }

    fn find_paths(&mut self, target: u64, limit: usize) -> (Vec<InlinePath>, bool) {
        let mut results = Vec::new();
        let complete = match self.find_paths_into(target, limit, &mut results) {
            Ok(c) => c,
            Err(Unfinished) => false,
        };
        (results, complete)
    }

    fn find_paths_into(
        &mut self,
        target: u64,
        limit: usize,
        results: &mut Vec<InlinePath>,
    ) -> Result<bool, Unfinished> {
        if limit == 0 {
            return Ok(false);
        }

        let goals = target & !self.lasting;
        if !self.possible(goals) {
            return Ok(true);
        }

        let mut order = 0_u64;
        let mut frontier = BinaryHeap::new();
        let (init_steps, init_price) = self.least(goals);
        self.spend(1)?;
        frontier.push(Reverse(PathEntry {
            bound_steps: init_steps,
            bound_price: scale_price(init_price),
                              neg_len: 0,
                              unknown_flag: u8::from(!self.known.contains_key(&goals)),
                              order,
                              price: 0.0,
                              goals,
                              path: InlinePath::empty(),
                              trail: [0; MAX_PLAN_STEPS],
                              trail_len: 0,
                              uses: [0; MAX_PLAN_STEPS],
        }));
        order += 1;

        let mut seen: HashSet<(InlinePath, u64)> = HashSet::new();
        let mut shown: HashSet<InlinePath> = HashSet::new();

        while let Some(Reverse(entry)) = frontier.pop() {
            let Some((ahead_steps, ahead_price)) = self.cost(entry.goals)? else {
                continue;
            };
            let total_steps = entry.path.len() as u32 + ahead_steps;
            let total_price = scale_price(entry.price + ahead_price);

            if (total_steps, total_price) > (entry.bound_steps, entry.bound_price) {
                self.spend(1 + (entry.path.len() as i32) / 32)?;
                frontier.push(Reverse(PathEntry {
                    bound_steps: total_steps,
                    bound_price: total_price,
                    neg_len: -(entry.path.len() as i32),
                                      unknown_flag: u8::from(!self.known.contains_key(&entry.goals)),
                                      order,
                                      ..entry
                }));
                order += 1;
                continue;
            }

            if (entry.goals & !self.symmetry) == 0 {
                let key = entry.path.sorted_key();
                if shown.insert(key) && self.tight(&entry.path, target)? {
                    results.push(entry.path);
                    if results.len() >= limit {
                        return Ok(false);
                    }
                }
                continue;
            }

            let t_len = entry.trail_len as usize;
            if t_len >= MAX_PLAN_STEPS {
                continue;
            }
            let mut next_trail = entry.trail;
            next_trail[t_len] = entry.goals;
            let next_trail_len = (t_len + 1) as u8;

            let candidates = self.last_steps(entry.goals);
            for i in BitIter(candidates) {
                let Some(earlier) = self.before(i, entry.goals) else {
                    continue;
                };
                if next_trail[..next_trail_len as usize]
                    .iter()
                    .any(|&later| (earlier & later) == later)
                    {
                        continue;
                    }
                    let Some(next_path) = entry.path.prepend(i as u8) else {
                        continue;
                    };
                let Some(still) = self.purpose(i, entry.goals, &entry.path, &entry.uses) else {
                    continue;
                };
                let seen_key = (next_path.sorted_key(), earlier);
                if !seen.insert(seen_key) {
                    continue;
                }

                let paid = entry.price + self.remnants[i].mass;
                let (steps_left, price_left) = self.least(earlier);
                let least_steps = next_path.len() as u32 + steps_left;
                let least_price = scale_price(paid + price_left);
                let (bound_steps, bound_price) =
                (total_steps, total_price).max((least_steps, least_price));

                self.spend(1 + (next_path.len() as i32) / 32)?;
                frontier.push(Reverse(PathEntry {
                    bound_steps,
                    bound_price,
                    neg_len: -(next_path.len() as i32),
                                      unknown_flag: u8::from(!self.known.contains_key(&earlier)),
                                      order,
                                      price: paid,
                                      goals: earlier,
                                      path: next_path,
                                      trail: next_trail,
                                      trail_len: next_trail_len,
                                      uses: still,
                }));
                order += 1;
            }
        }

        Ok(true)
    }
}

pub struct PfcPlanner {
    rules: Vec<ValueRule>,
    compiled: Vec<CompiledRemnant>,
    vocab: Vec<&'static str>,
    fact_index: HashMap<&'static str, usize>,
    cached_goal: Option<&'static str>,
    cached_plan: Vec<&'static str>,
    cached_rule_ids: Vec<u8>,
    plan_ttl: u8,
}

impl PfcPlanner {
    pub fn new(rules: Vec<ValueRule>) -> Self {
        assert!(
            rules.len() <= MAX_RULES,
                "PfcPlanner supports up to {MAX_RULES} ValueRules (got {})",
                rules.len()
        );

        let mut vocab: Vec<&'static str> = Vec::with_capacity(32);
        let mut fact_index: HashMap<&'static str, usize> = HashMap::with_capacity(32);

        for &builtin in &BUILTIN_FACTS {
            let idx = vocab.len();
            vocab.push(builtin);
            fact_index.insert(builtin, idx);
        }

        let mut intern = |sym: &'static str| -> usize {
            if let Some(&idx) = fact_index.get(sym) {
                idx
            } else {
                let idx = vocab.len();
                assert!(
                    idx < MAX_FACTS,
                    "PfcPlanner domain exceeds {MAX_FACTS} unique predicates"
                );
                vocab.push(sym);
                fact_index.insert(sym, idx);
                idx
            }
        };

        let mut compiled = Vec::with_capacity(rules.len());
        for rule in &rules {
            let mut pre = 0_u64;
            for &p in rule.preconditions {
                pre |= 1_u64 << intern(p);
            }
            let mut eff = 0_u64;
            for &e in rule.effects {
                eff |= 1_u64 << intern(e);
            }
            let mut consumes = 0_u64;
            for &c in rule.consumes {
                consumes |= 1_u64 << intern(c);
            }
            // Семантика InformationRemnant: consumes входят в pre и исчезают, если не входят в eff
            pre |= consumes;
            let use_mask = consumes & !eff;

            compiled.push(CompiledRemnant {
                name: rule.name,
                pre,
                eff,
                use_mask,
                mass: f64::from(rule.mass.max(1e-4)),
            });
        }

        PfcPlanner {
            rules,
            compiled,
            vocab,
            fact_index,
            cached_goal: None,
            cached_plan: Vec::new(),
            cached_rule_ids: Vec::new(),
            plan_ttl: 0,
        }
    }

    /// Базовая конфигурация ПФК: замкнутый граф без мёртвых правил и тупиков при стрессе.
    /// Меньшая `mass` соответствует более простому/приоритетному шагу при равной длине плана.
    pub fn default_personality() -> Self {
        PfcPlanner::new(vec![
            ValueRule::new("reduce_stress", &["under_threat"], &["stress_reduced"], 0.8),
                        ValueRule::new(
                            "meet_safety_need",
                            &["unsafe"],
                            &["safety_met", "safe"],
                            0.9,
                        ),
                        ValueRule::new(
                            "restore_homeostasis",
                            &["stress_reduced", "safety_met"],
                            &["homeostasis_stable", "serotonin_high"],
                            1.0,
                        ),
                        ValueRule::new(
                            "exploit_reward",
                            &["reward_signal", "safe"],
                            &["reward_obtained"],
                            1.0,
                        ),
                        ValueRule::new(
                            "explore_novelty",
                            &["curious", "safe"],
                            &["knowledge_gained"],
                            1.1,
                        ),
                        ValueRule::new(
                            "seek_social_bond",
                            &["isolated"],
                            &["social_met", "serotonin_high"],
                            1.2,
                        ),
                        ValueRule::new(
                            "cooperate",
                            &["social_met", "serotonin_high", "safe"],
                            &["cooperation_done"],
                            1.2,
                        ),
                        ValueRule::new(
                            "consolidate_memory",
                            &["knowledge_gained"],
                            &["experience_stored"],
                            1.3,
                        ),
        ])
    }

    #[allow(dead_code)]
    pub fn rules(&self) -> &[ValueRule] {
        &self.rules
    }

    /// Быстрое построение битовой маски состояния мира без аллокаций в куче
    #[inline]
    pub fn derive_world_mask(neuro: &NeurochemicalState, homeo: &HomeostaticState) -> u64 {
        let mut mask = 0_u64;

        let cortisol = neuro.cortisol_level();
        let dopamine = neuro.dopamine_level();
        let serotonin = neuro.serotonin_level();
        let acetylcholine = neuro.acetylcholine_level();

        if homeo.safety < 0.3 {
            mask |= 1_u64 << FACT_UNSAFE;
        } else {
            mask |= (1_u64 << FACT_SAFE) | (1_u64 << FACT_SAFETY_MET);
        }

        if homeo.social_connection < 0.3 {
            mask |= 1_u64 << FACT_ISOLATED;
        } else {
            mask |= 1_u64 << FACT_SOCIAL_MET;
        }

        if cortisol > 0.6 {
            mask |= 1_u64 << FACT_UNDER_THREAT;
        } else {
            mask |= 1_u64 << FACT_STRESS_REDUCED;
        }

        if homeo.curiosity > 0.5 {
            mask |= 1_u64 << FACT_CURIOUS;
        }

        if dopamine > 0.6 {
            mask |= 1_u64 << FACT_REWARD_SIGNAL;
        }

        if serotonin > 0.5 {
            mask |= 1_u64 << FACT_SEROTONIN_HIGH;
        }

        // Фазический всплеск ACh в гиппокампе (выше фона 0.35) сигнализирует о кодировании новизны
        if acetylcholine > 0.42 {
            mask |= 1_u64 << FACT_KNOWLEDGE_GAINED;
        }

        // Когда агент действительно спокоен и гомеостаз устойчив, цель homeostasis_stable уже достигнута:
        // plan_cached вернёт None и не будет перехватывать управление у обученной политики RL² + HRL.
        if homeo.safety >= 0.6
            && homeo.social_connection >= 0.4
            && cortisol <= 0.45
            && serotonin > 0.5
            {
                mask |= 1_u64 << FACT_HOMEOSTASIS_STABLE;
            }

            mask
    }

    /// Конвертирует нейрохимию и гомеостаз в символьное множество (обратная совместимость API)
    #[allow(dead_code)]
    pub fn derive_world_state(
        neuro: &NeurochemicalState,
        homeo: &HomeostaticState,
    ) -> HashSet<String> {
        let mask = Self::derive_world_mask(neuro, homeo);
        BitIter(mask)
        .filter_map(|idx| BUILTIN_FACTS.get(idx).map(|s| (*s).to_string()))
        .collect()
    }

    #[allow(dead_code)]
    #[inline]
    fn mask_from_set(&self, world_state: &HashSet<String>) -> u64 {
        let mut mask = 0_u64;
        for fact in world_state {
            if let Some(&idx) = self.fact_index.get(fact.as_str()) {
                mask |= 1_u64 << idx;
            }
        }
        mask
    }

    #[allow(dead_code)]
    #[inline]
    fn target_mask_for_set(&self, target: &[&str], world_state: &HashSet<String>) -> Option<u64> {
        let mut mask = 0_u64;
        for &goal in target {
            if let Some(&idx) = self.fact_index.get(goal) {
                mask |= 1_u64 << idx;
            } else if !world_state.contains(goal) {
                return None;
            }
        }
        Some(mask)
    }

    /// Поиск кратчайшего (а при равенстве — наименее сложного по сумме `mass`) плана
    #[allow(dead_code)]
    pub fn plan(
        &self,
        target: &[&str],
        world_state: &HashSet<String>,
    ) -> Option<Vec<&'static str>> {
        let symmetry = self.mask_from_set(world_state);
        let target_mask = self.target_mask_for_set(target, world_state)?;
        let mut evo = Evolution::new(&self.compiled, symmetry, DEFAULT_EFFORT);
        let (paths, _) = evo.find_paths(target_mask, 1);
        let first = paths.first()?;
        Some(
            first
            .as_slice()
            .iter()
            .map(|&id| self.compiled[id as usize].name)
            .collect(),
        )
    }

    /// Перечисление до `limit` минимальных путей (аналог `SupersphereEngine::all_paths`)
    #[allow(dead_code)]
    pub fn all_paths(
        &self,
        target: &[&str],
        world_state: &HashSet<String>,
        limit: usize,
    ) -> (Vec<Vec<&'static str>>, bool) {
        let symmetry = self.mask_from_set(world_state);
        let Some(target_mask) = self.target_mask_for_set(target, world_state) else {
            return (Vec::new(), true);
        };
        let mut evo = Evolution::new(&self.compiled, symmetry, DEFAULT_EFFORT);
        let (paths, complete) = evo.find_paths(target_mask, limit.max(1));
        let named = paths
        .into_iter()
        .map(|p| {
            p.as_slice()
            .iter()
            .map(|&id| self.compiled[id as usize].name)
            .collect()
        })
        .collect();
        (named, complete)
    }

    /// Анализ достижимости домена (аналог `supersphere_analyze_domain`)
    #[allow(dead_code)]
    pub fn analyze_domain(&self, world_state: &HashSet<String>) -> DomainAnalysis {
        let symmetry = self.mask_from_set(world_state);
        let mut evo = Evolution::new(&self.compiled, symmetry, 0);
        let reachable = evo.reachable_mask();

        let mut all_effects = 0_u64;
        let mut all_pre = 0_u64;
        let mut grounded_actions = 0_usize;
        for r in &self.compiled {
            all_effects |= r.eff;
            all_pre |= r.pre;
            if evo.possible(r.pre) {
                grounded_actions += 1;
            }
        }

        let unreachable_mask = all_pre & !reachable & !all_effects;
        let mut reachable_facts: Vec<&'static str> =
        BitIter(reachable).map(|i| self.vocab[i]).collect();
        let mut unreachable_preconditions: Vec<&'static str> =
        BitIter(unreachable_mask).map(|i| self.vocab[i]).collect();
        reachable_facts.sort_unstable();
        unreachable_preconditions.sort_unstable();

        DomainAnalysis {
            reachable_facts,
            unreachable_preconditions,
            grounded_actions,
        }
    }

    /// Определяет приоритетную цель и её фиксированный бит в `BUILTIN_FACTS` без поиска в `HashMap`
    #[inline]
    fn current_top_goal_entry(
        neuro: &NeurochemicalState,
        homeo: &HomeostaticState,
    ) -> (&'static str, usize) {
        let cortisol = neuro.cortisol_level();
        let dopamine = neuro.dopamine_level();

        if homeo.safety < 0.3 || cortisol > 0.6 {
            return (
                BUILTIN_FACTS[FACT_HOMEOSTASIS_STABLE],
                FACT_HOMEOSTASIS_STABLE,
            );
        }
        if homeo.social_connection < 0.3 {
            return (BUILTIN_FACTS[FACT_COOPERATION_DONE], FACT_COOPERATION_DONE);
        }
        if dopamine > 0.65 {
            return (BUILTIN_FACTS[FACT_REWARD_OBTAINED], FACT_REWARD_OBTAINED);
        }
        if (homeo.curiosity > 0.6 && dopamine > 0.5) || homeo.curiosity > 0.75 {
            return (
                BUILTIN_FACTS[FACT_EXPERIENCE_STORED],
                FACT_EXPERIENCE_STORED,
            );
        }
        (
            BUILTIN_FACTS[FACT_HOMEOSTASIS_STABLE],
            FACT_HOMEOSTASIS_STABLE,
        )
    }

    /// Определяет приоритетную цель на основе нейрохимии и гомеостаза
    pub fn current_top_goal(
        neuro: &NeurochemicalState,
        homeo: &HomeostaticState,
    ) -> &'static str {
        Self::current_top_goal_entry(neuro, homeo).0
    }

    /// Возвращает первый ещё не выполненный шаг кэшированного плана,
    /// если его предусловия истинны в текущем `world_mask`.
    #[inline]
    fn active_cached_step(&self, world_mask: u64) -> Option<&'static str> {
        for &rule_id in &self.cached_rule_ids {
            let r = &self.compiled[rule_id as usize];
            // Если все эффекты шага уже присутствуют в мире — шаг завершён, идём к следующему
            if (r.eff & !world_mask) == 0 {
                continue;
            }
            // Если предусловия текущего очередного шага истинны — выполняем его;
            // если нарушены внешним событием — нужен реплан
            return ((r.pre & !world_mask) == 0).then_some(r.name);
        }
        None
    }

    /// Кэшированное планирование без аллокаций строк и без поиска в `HashMap` на тике:
    /// продвигается по шагам плана по мере достижения промежуточных фактов,
    /// мгновенно перестраивает план при смене `top_goal` или срыве предусловий
    /// и возвращает `None`, если целевое состояние уже достигнуто.
    pub fn plan_cached(
        &mut self,
        neuro: &NeurochemicalState,
        homeo: &HomeostaticState,
    ) -> Option<&'static str> {
        let world_mask = Self::derive_world_mask(neuro, homeo);
        let (top_goal, goal_bit_idx) = Self::current_top_goal_entry(neuro, homeo);
        debug_assert_eq!(self.fact_index.get(top_goal), Some(&goal_bit_idx));
        let target_mask = 1_u64 << goal_bit_idx;

        // Если текущая цель уже выполнена (например, гомеостаз устойчив),
        // ПФК не вмешивается и отдаёт управление обученной политике RL² + HRL.
        if (target_mask & !world_mask) == 0 {
            self.cached_goal = Some(top_goal);
            self.cached_plan.clear();
            self.cached_rule_ids.clear();
            self.plan_ttl = 0;
            return None;
        }

        if self.plan_ttl > 0
            && !self.cached_rule_ids.is_empty()
            && self.cached_goal == Some(top_goal)
        {
            if let Some(step_name) = self.active_cached_step(world_mask) {
                self.plan_ttl -= 1;
                return Some(step_name);
            }
        }

        self.cached_goal = Some(top_goal);
        self.cached_plan.clear();
        self.cached_rule_ids.clear();

        let mut evo = Evolution::new(&self.compiled, world_mask, DEFAULT_EFFORT);
        let (paths, _) = evo.find_paths(target_mask, 1);
        if let Some(first_path) = paths.first() {
            for &id in first_path.as_slice() {
                self.cached_rule_ids.push(id);
                self.cached_plan.push(self.compiled[id as usize].name);
            }
        }

        self.plan_ttl = 6;
        self.active_cached_step(world_mask)
            .or_else(|| self.cached_plan.first().copied())
    }

    /// Переводит текущий шаг плана GOAP в одну из 4 поведенческих стратегий `Action`
    pub fn apply_plan_step(
        plan_step: Option<&'static str>,
        raw_action: i64,
        options: &[StepOption; 4],
    ) -> i64 {
        let mut rng = rand::thread_rng();
        Self::apply_plan_step_with_rng(plan_step, raw_action, options, &mut rng)
    }

    /// Версия `apply_plan_step` с явным генератором случайных чисел (для воспроизводимости)
    pub fn apply_plan_step_with_rng(
        plan_step: Option<&'static str>,
        raw_action: i64,
        options: &[StepOption; 4],
        rng: &mut impl Rng,
    ) -> i64 {
        let Some(step) = plan_step else {
            return raw_action;
        };

        let score = |o: &StepOption| -> f32 {
            let semantic = Action::from_index(o.action);
            match step {
                "reduce_stress" | "meet_safety_need" => {
                    let intent = match semantic {
                        Action::Withdraw => 0.35,
                        Action::Explore => 0.15,
                        Action::ApproachSocial => 0.0,
                        Action::Aggressive => -0.80,
                    };
                    -o.threat * 5.0 + intent
                }
                "restore_homeostasis" => {
                    let penalty = if semantic == Action::Aggressive {
                        -0.50
                    } else {
                        0.0
                    };
                    -o.threat * 4.0 + o.social * 0.8 + penalty
                }
                "seek_social_bond" | "cooperate" => {
                    let bonus = if semantic == Action::ApproachSocial {
                        0.25
                    } else {
                        0.0
                    };
                    o.social * 3.0 - o.threat * 2.0 + bonus
                }
                "explore_novelty" => {
                    let novelty = if o.unvisited { 1.0 } else { 0.0 };
                    let bonus = if semantic == Action::Explore {
                        0.25
                    } else {
                        0.0
                    };
                    novelty - o.threat * 2.0 + o.social * 0.5 + bonus
                }
                "consolidate_memory" => {
                    let intent = match semantic {
                        Action::Explore | Action::Withdraw => 0.25,
                        Action::ApproachSocial => 0.10,
                        Action::Aggressive => -0.60,
                    };
                    -o.threat * 3.0 + o.social * 0.5 + intent
                }
                "exploit_reward" => {
                    let intent = match semantic {
                        Action::Aggressive => 0.65,
                        Action::Explore => 0.35,
                        Action::ApproachSocial => 0.20 + o.social.max(0.0) * 0.5,
                        Action::Withdraw => -0.25,
                    };
                    intent - o.threat * 1.5
                }
                _ => 0.0,
            }
        };

        let raw_opt = options.iter().find(|o| o.action == raw_action);
        let raw_score = raw_opt.map_or(f32::NEG_INFINITY, &score);
        let best_score = options.iter().map(&score).fold(f32::NEG_INFINITY, f32::max);

        if !best_score.is_finite() || raw_score >= best_score - 1e-4 {
            return raw_action;
        }

        Self::pick_random_best(options, score, raw_action, rng)
    }

    /// Стресс-вето ПФК: при остром стрессе блокирует `Action::Aggressive`
    /// и переводит агента на строго более безопасную стратегию, если она доступна.
    pub fn gate_action(
        &self,
        proposed: i64,
        options: &[StepOption; 4],
        neuro: &NeurochemicalState,
        homeo: &HomeostaticState,
    ) -> i64 {
        let mut rng = rand::thread_rng();
        self.gate_action_with_rng(proposed, options, neuro, homeo, &mut rng)
    }

    /// Версия `gate_action` с явным генератором случайных чисел
    pub fn gate_action_with_rng(
        &self,
        proposed: i64,
        options: &[StepOption; 4],
        neuro: &NeurochemicalState,
        homeo: &HomeostaticState,
        rng: &mut impl Rng,
    ) -> i64 {
        let cortisol = neuro.cortisol_level();
        let high_stress = cortisol > 0.8 || homeo.safety < 0.25;
        if !high_stress {
            return proposed;
        }

        let Some(opt) = options.iter().find(|o| o.action == proposed) else {
            return proposed;
        };

        let min_threat = options.iter().map(|o| o.threat).fold(f32::INFINITY, f32::min);
        if !min_threat.is_finite() {
            return proposed;
        }

        let is_aggressive = Action::from_index(proposed) == Action::Aggressive;
        let has_safer = opt.threat > 1e-4 && opt.threat > min_threat + 1e-4;
        let has_non_aggressive_safe = options.iter().any(|o| {
            Action::from_index(o.action) != Action::Aggressive && o.threat <= min_threat + 1e-4
        });

        if has_safer || (is_aggressive && has_non_aggressive_safe) {
            return Self::pick_random_best(
                options,
                |o| {
                    if o.threat > min_threat + 1e-4 {
                        return f32::NEG_INFINITY;
                    }
                    match Action::from_index(o.action) {
                        Action::Aggressive => f32::NEG_INFINITY,
                        Action::Withdraw => 0.30 + o.social * 0.2,
                        Action::Explore => 0.15 + o.social * 0.2,
                        Action::ApproachSocial => 0.10 + o.social * 0.2,
                    }
                },
                proposed,
                rng,
            );
        }

        proposed
    }

    fn pick_random_best(
        options: &[StepOption; 4],
        score: impl Fn(&StepOption) -> f32,
                        fallback: i64,
                        rng: &mut impl Rng,
    ) -> i64 {
        let best = options.iter().map(&score).fold(f32::NEG_INFINITY, f32::max);
        if !best.is_finite() {
            return fallback;
        }

        let mut tied = [0_i64; 4];
        let mut count = 0_usize;
        for o in options {
            let s = score(o);
            if s.is_finite() && (s - best).abs() <= 1e-4 {
                tied[count] = o.action;
                count += 1;
            }
        }
        if count == 0 {
            fallback
        } else {
            tied[rng.gen_range(0..count)]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_semantic_options() -> [StepOption; 4] {
        [
            StepOption {
                action: Action::Explore.to_index(),
                threat: 0.0,
                social: 0.0,
                unvisited: true,
            },
            StepOption {
                action: Action::ApproachSocial.to_index(),
                threat: 0.0,
                social: 0.3,
                unvisited: true,
            },
            StepOption {
                action: Action::Withdraw.to_index(),
                threat: 0.0,
                social: -0.1,
                unvisited: false,
            },
            StepOption {
                action: Action::Aggressive.to_index(),
                threat: 0.0,
                social: -0.6,
                unvisited: true,
            },
        ]
    }

    #[test]
    fn cortisol_stress_while_physically_safe_no_longer_collapses_plan() {
        let planner = PfcPlanner::default_personality();
        let mut neuro = NeurochemicalState::new();
        let mut homeo = HomeostaticState::new();

        homeo.safety = 0.85;
        neuro.cortisol.regions.get_mut("systemic").unwrap().concentration = 0.80;

        let ws = PfcPlanner::derive_world_state(&neuro, &homeo);
        let top_goal = PfcPlanner::current_top_goal(&neuro, &homeo);
        let plan = planner.plan(&[top_goal], &ws).expect("plan must exist");

        assert_eq!(plan, vec!["reduce_stress", "restore_homeostasis"]);
    }

    #[test]
    fn hippocampal_ach_advances_exploration_to_memory_consolidation() {
        let mut planner = PfcPlanner::default_personality();
        let mut neuro = NeurochemicalState::new();
        let mut homeo = HomeostaticState::new();

        homeo.curiosity = 0.9;
        neuro
        .dopamine
        .regions
        .get_mut("nucleus_accumbens")
        .unwrap()
        .concentration = 0.58;

        assert_eq!(planner.plan_cached(&neuro, &homeo), Some("explore_novelty"));

        // Всплеск ACh в гиппокампе (> 0.42) даёт факт knowledge_gained -> переход к consolidate_memory
        neuro
        .acetylcholine
        .regions
        .get_mut("hippocampus")
        .unwrap()
        .concentration = 0.50;

        assert_eq!(
            planner.plan_cached(&neuro, &homeo),
                   Some("consolidate_memory")
        );
    }

    #[test]
    fn stable_homeostasis_yields_none_and_reacts_immediately_to_new_goal() {
        let mut planner = PfcPlanner::default_personality();
        let mut neuro = NeurochemicalState::new();
        let mut homeo = HomeostaticState::new();

        homeo.safety = 0.80;
        homeo.social_connection = 0.60;
        homeo.curiosity = 0.30;
        for region in neuro.cortisol.regions.values_mut() {
            region.concentration = 0.25;
        }
        for region in neuro.serotonin.regions.values_mut() {
            region.concentration = 0.65;
        }

        // Гомеостаз уже достигнут — ПФК не перехватывает управление у RL² + HRL
        assert_eq!(planner.plan_cached(&neuro, &homeo), None);

        // Даже если сначала шёл план restore_homeostasis, резкое падение соцсвязи сразу меняет план
        homeo.safety = 0.45; // < 0.6, запускает restore_homeostasis
        assert_eq!(
            planner.plan_cached(&neuro, &homeo),
                   Some("restore_homeostasis")
        );
        homeo.social_connection = 0.15; // новая цель cooperation_done без ожидания TTL
        assert_eq!(
            planner.plan_cached(&neuro, &homeo),
                   Some("seek_social_bond")
        );
    }

    #[test]
    fn supersphere_consumes_detects_resource_mutex_and_picks_cheaper_tie() {
        let planner = PfcPlanner::new(vec![
            ValueRule::with_consumes("spend_a_expensive", &[], &["goal_x"], &["token"], 3.0),
                                      ValueRule::with_consumes("spend_a_cheap", &[], &["goal_x"], &["token"], 1.0),
                                      ValueRule::with_consumes("spend_b", &[], &["goal_y"], &["token"], 1.0),
        ]);
        let ws = HashSet::from(["token".to_string()]);

        assert_eq!(planner.plan(&["goal_x"], &ws), Some(vec!["spend_a_cheap"]));
        assert_eq!(planner.plan(&["goal_x", "goal_y"], &ws), None);
    }

    #[test]
    fn gate_action_vetoes_aggression_under_stress_and_preserves_safe_social_choice() {
        let planner = PfcPlanner::default_personality();
        let mut neuro = NeurochemicalState::new();
        let mut homeo = HomeostaticState::new();
        homeo.safety = 0.15;
        neuro.cortisol.regions.get_mut("systemic").unwrap().concentration = 0.95;

        let mut opts = default_semantic_options();
        opts[0].threat = 0.8; // Explore — опасно
        opts[1].threat = 0.2; // ApproachSocial — минимальная доступная угроза + высокий соцбонус
        opts[1].social = 1.0;
        opts[2].threat = 0.2; // Withdraw — минимальная доступная угроза
        opts[3].threat = 0.2; // Aggressive — та же угроза, но должна блокироваться при остром стрессе

        let step_choice = PfcPlanner::apply_plan_step(
            Some("seek_social_bond"),
                                                      Action::Aggressive.to_index(),
                                                      &opts,
        );
        assert_eq!(step_choice, Action::ApproachSocial.to_index());

        // ApproachSocial уже имеет минимальную угрозу (0.2) и не агрессивен — вето его сохраняет
        let gated_social = planner.gate_action(step_choice, &opts, &neuro, &homeo);
        assert_eq!(gated_social, Action::ApproachSocial.to_index());

        // Прямая попытка выбрать Aggressive при остром стрессе блокируется в пользу ApproachSocial
        // (та же минимальная угроза 0.2 и высокий соцбонус 1.0)
        let gated_aggr =
        planner.gate_action(Action::Aggressive.to_index(), &opts, &neuro, &homeo);
        assert_eq!(gated_aggr, Action::ApproachSocial.to_index());
    }
}
