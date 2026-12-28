// ======================================================================
// ЭТАП 3: + GridWorld — масштабируемая среда
// Источник: main_with_tom.rs (Grid + threats + social zones)
// Сохранено: obstacles, threats, social_zones, goal
// Добавлено: параметрический размер (не хардкод 10x10)
// ======================================================================

use rand::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    Up,
    Down,
    Left,
    Right,
}

impl Action {
    pub fn to_index(self) -> i64 {
        match self {
            Action::Up => 0,
            Action::Down => 1,
            Action::Left => 2,
            Action::Right => 3,
        }
    }

    pub fn from_index(idx: i64) -> Self {
        match idx {
            0 => Action::Up,
            1 => Action::Down,
            2 => Action::Left,
            3 => Action::Right,
            _ => Action::Up,
        }
    }

    pub const ACTION_DIM: i64 = 4;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Position {
    pub x: i32,
    pub y: i32,
}

impl Position {
    pub fn apply(self, action: Action) -> Self {
        match action {
            Action::Up => Position { x: self.x, y: self.y - 1 },
            Action::Down => Position { x: self.x, y: self.y + 1 },
            Action::Left => Position { x: self.x - 1, y: self.y },
            Action::Right => Position { x: self.x + 1, y: self.y },
        }
    }

    /// Нормализованный вектор состояния для RL
    pub fn to_state_vec(self, width: i32, height: i32) -> Vec<f32> {
        vec![
            self.x as f32 / width as f32,
            self.y as f32 / height as f32,
        ]
    }

    pub fn manhattan_distance(self, other: Position) -> i32 {
        (self.x - other.x).abs() + (self.y - other.y).abs()
    }
}

/// Размер пространственного сектора для быстрого поиска зон.
const BUCKET: i32 = 100;
/// Сторона движущейся зоны (слой 2).
const MOVING_SIZE: i32 = 5;
/// Сторона статичной зоны (слой 3).
const STATIC_SIZE: i32 = 10;
/// Период полной смены внезапных точек (слой 1), шагов.
const SUDDEN_PERIOD: usize = 100;
/// Период сдвига движущихся зон (слой 2), шагов.
const MOVING_PERIOD: usize = 50;
/// Период смены уровня вреда статичных зон (слой 3), шагов.
const STATIC_PERIOD: usize = 1000;

/// Детерминированный 64-битный хеш `SplitMix64`.
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Хеш внезапной точки по (seed, эпоха, x, y).
fn sudden_hash(seed: u64, epoch: u64, x: i32, y: i32) -> u64 {
    let mut h = splitmix64(seed ^ epoch.wrapping_mul(0xD1B5_4A32_D192_ED03));
    h = splitmix64(h ^ u64::from(x.cast_unsigned()).wrapping_mul(0xA24B_AED4_963E_E407));
    splitmix64(h ^ u64::from(y.cast_unsigned()).wrapping_mul(0x9FB2_1C65_1E98_DF25))
}

/// Прямоугольная зона угрозы: левый верхний угол (x, y) и сила вреда.
#[derive(Clone, Copy, Debug)]
struct ThreatZone {
    x: i32,
    y: i32,
    strength: f32,
}

#[derive(Clone, Debug)]
pub struct GridWorld {
    pub width: i32,
    pub height: i32,
    pub obstacles: Vec<Position>,
    /// Зерно статичных приятных соцзон 2x2 (15% карты).
    social_seed: u64,
    /// Счётчик тиков мира (растёт в `step_threats`).
    step_count: usize,
    /// Слой 1: зерно внезапных точек 1x1.
    sudden_seed: u64,
    /// Слой 2: движущиеся зоны 5x5.
    moving_zones: Vec<ThreatZone>,
    moving_buckets: Vec<Vec<u32>>,
    /// Слой 3: статичные зоны 10x10.
    static_zones: Vec<ThreatZone>,
    static_buckets: Vec<Vec<u32>>,
    buckets_x: usize,
    buckets_y: usize,
}

impl GridWorld {
    pub fn new(width: i32, height: i32) -> Self {
        let mid_x = width / 2;
        let mid_y = height / 2;
        let obstacles = vec![
            Position { x: mid_x, y: mid_y - 1 },
            Position { x: mid_x, y: mid_y + 1 },
        ];

        let mut rng = rand::thread_rng();
        let area = i64::from(width) * i64::from(height);
        let buckets_x = usize::try_from((width + BUCKET - 1) / BUCKET).unwrap_or(1).max(1);
        let buckets_y = usize::try_from((height + BUCKET - 1) / BUCKET).unwrap_or(1).max(1);

        // Слой 2: 5% карты покрыто зонами 5x5 (200 000 зон на 10 000 x 10 000)
        // 5% площади / 25 клеток зоны, с округлением
        let num_moving = usize::try_from((area + 250) / 500).unwrap_or(0);
        let move_limit_x = (width - MOVING_SIZE).max(0);
        let move_limit_y = (height - MOVING_SIZE).max(0);
        let moving_zones: Vec<ThreatZone> = (0..num_moving)
            .map(|_| ThreatZone {
                x: rng.gen_range(0..=move_limit_x),
                y: rng.gen_range(0..=move_limit_y),
                strength: rng.gen_range(0.30..=0.75),
            })
            .collect();

        // Слой 3: 10% карты покрыто зонами 10x10 (100 000 зон на 10 000 x 10 000)
        // 10% площади / 100 клеток зоны, с округлением
        let num_static = usize::try_from((area + 500) / 1000).unwrap_or(0);
        let static_limit_x = (width - STATIC_SIZE).max(0);
        let static_limit_y = (height - STATIC_SIZE).max(0);
        let static_zones: Vec<ThreatZone> = (0..num_static)
            .map(|_| ThreatZone {
                x: rng.gen_range(0..=static_limit_x),
                y: rng.gen_range(0..=static_limit_y),
                strength: rng.gen_range(0.20..=0.85),
            })
            .collect();

        let mut world = GridWorld {
            width,
            height,
            obstacles,
            social_seed: rng.gen::<u64>(),
            step_count: 0,
            sudden_seed: rng.gen::<u64>(),
            moving_zones,
            moving_buckets: Vec::new(),
            static_zones,
            static_buckets: Vec::new(),
            buckets_x,
            buckets_y,
        };
        world.moving_buckets = world.build_buckets(false);
        world.static_buckets = world.build_buckets(true);
        world
    }

    fn bucket_index(&self, x: i32, y: i32) -> usize {
        let bx = usize::try_from((x / BUCKET).clamp(0, i32::try_from(self.buckets_x).unwrap_or(i32::MAX) - 1))
            .unwrap_or(0);
        let by = usize::try_from((y / BUCKET).clamp(0, i32::try_from(self.buckets_y).unwrap_or(i32::MAX) - 1))
            .unwrap_or(0);
        by * self.buckets_x + bx
    }

    /// Раскладывает зоны по секторам по их левому верхнему углу.
    fn build_buckets(&self, is_static: bool) -> Vec<Vec<u32>> {
        let zones = if is_static { &self.static_zones } else { &self.moving_zones };
        let mut buckets = vec![Vec::new(); self.buckets_x * self.buckets_y];
        for (i, z) in zones.iter().enumerate() {
            let idx = self.bucket_index(z.x, z.y);
            if let (Some(bucket), Ok(id)) = (buckets.get_mut(idx), u32::try_from(i)) {
                bucket.push(id);
            }
        }
        buckets
    }

    pub fn is_valid(&self, pos: Position) -> bool {
        pos.x >= 0
            && pos.x < self.width
            && pos.y >= 0
            && pos.y < self.height
            && !self.obstacles.contains(&pos)
    }

    /// Слой 1: внезапная точка 1x1 — 10% клеток, сила 0.30..=0.80, новая раскладка каждые 100 шагов.
    fn sudden_threat(&self, pos: Position) -> f32 {
        let epoch = (self.step_count / SUDDEN_PERIOD) as u64;
        let h = sudden_hash(self.sudden_seed, epoch, pos.x, pos.y);
        if h % 100 < 10 {
            let frac = f32::from(u16::try_from(h >> 48).unwrap_or(0)) / 65_535.0;
            0.30 + frac * 0.50
        } else {
            0.0
        }
    }

    /// Собирает номера секторов для проверки клетки: свой сектор и соседние слева/сверху,
    /// если клетка ближе чем `reach` к границе сектора (зона может заходить из соседнего сектора).
    fn candidate_buckets(&self, pos: Position, reach: i32, out: &mut [usize; 4]) -> usize {
        let bx = pos.x / BUCKET;
        let by = pos.y / BUCKET;
        let left = pos.x % BUCKET < reach && bx > 0;
        let up = pos.y % BUCKET < reach && by > 0;
        let mut n = 0;
        let mut push = |x: i32, y: i32, n: &mut usize| {
            out[*n] = self.bucket_index(x * BUCKET, y * BUCKET);
            *n += 1;
        };
        push(bx, by, &mut n);
        if left {
            push(bx - 1, by, &mut n);
        }
        if up {
            push(bx, by - 1, &mut n);
        }
        if left && up {
            push(bx - 1, by - 1, &mut n);
        }
        n
    }

    /// Максимальная сила зон размера `size`, накрывающих клетку.
    fn zone_threat(&self, pos: Position, is_static: bool) -> f32 {
        let (zones, buckets, size) = if is_static {
            (&self.static_zones, &self.static_buckets, STATIC_SIZE)
        } else {
            (&self.moving_zones, &self.moving_buckets, MOVING_SIZE)
        };
        let mut cand = [0usize; 4];
        let n = self.candidate_buckets(pos, size, &mut cand);
        let mut best = 0.0f32;
        for &b in cand.iter().take(n) {
            let Some(bucket) = buckets.get(b) else { continue };
            for &id in bucket {
                let Some(z) = zones.get(id as usize) else { continue };
                if pos.x >= z.x && pos.x < z.x + size && pos.y >= z.y && pos.y < z.y + size {
                    best = best.max(z.strength);
                }
            }
        }
        best
    }

    /// Случайная свободная клетка под личную цель агента:
    /// не стена, не соцзона, не в списке исключений и по возможности вне статичных зон угроз.
    pub fn random_goal(&self, rng: &mut impl Rng, exclude: &[Position]) -> Position {
        let mut fallback: Option<Position> = None;
        for attempt in 0..1000 {
            let pos = Position {
                x: rng.gen_range(0..self.width),
                y: rng.gen_range(0..self.height),
            };
            if !(self.is_valid(pos) && self.get_social_value(pos) == 0.0 && !exclude.contains(&pos)) {
                continue;
            }
            if self.zone_threat(pos, true) <= 0.0 && self.sudden_threat(pos) <= 0.0 {
                return pos;
            }
            if fallback.is_none() {
                fallback = Some(pos);
            }
            if attempt >= 999 {
                break;
            }
        }
        if let Some(pos) = fallback {
            return pos;
        }
        // Крайний случай: любая проходимая клетка
        loop {
            let pos = Position {
                x: rng.gen_range(0..self.width),
                y: rng.gen_range(0..self.height),
            };
            if self.is_valid(pos) {
                return pos;
            }
        }
    }

    pub fn get_extrinsic_reward(&self, pos: Position, goal: Option<Position>) -> f32 {
        if goal == Some(pos) { 10.0 } else { 0.0 }
    }

    /// Суммарный вред трёх слоёв в клетке, не больше 1.0.
    pub fn get_threat(&self, pos: Position) -> f32 {
        let s1 = self.sudden_threat(pos);
        let s2 = self.zone_threat(pos, false);
        let s3 = self.zone_threat(pos, true);
        (s1 + s2 + s3).min(1.0)
    }

    /// Статичные приятные соцзоны 2x2: 15% плиток 2x2 карты, сила 0.25..=0.55.
    /// Раскладка задаётся хешем плитки (tx, ty) и не зависит от шага мира.
    pub fn get_social_value(&self, pos: Position) -> f32 {
        if !self.is_valid(pos) {
            return 0.0;
        }
        let tx = pos.x / 2;
        let ty = pos.y / 2;
        let h = sudden_hash(self.social_seed, 0, tx, ty);
        if h % 100 < 15 {
            let frac = f32::from(u16::try_from(h >> 48).unwrap_or(0)) / 65_535.0;
            0.25 + frac * 0.30
        } else {
            0.0
        }
    }

    pub fn is_terminal(&self, pos: Position, goal: Option<Position>) -> bool {
        goal == Some(pos)
    }

    /// Тик мира: внезапные точки меняются каждые 100 шагов (через эпоху хеша),
    /// движущиеся зоны 5x5 сдвигаются на 1 клетку каждые 50 шагов,
    /// у статичных зон 10x10 меняется уровень вреда каждые 1000 шагов.
    pub fn step_threats(&mut self, rng: &mut impl Rng) {
        self.step_count += 1;

        if self.step_count.is_multiple_of(MOVING_PERIOD) {
            let move_limit_x = (self.width - MOVING_SIZE).max(0);
            let move_limit_y = (self.height - MOVING_SIZE).max(0);
            for z in &mut self.moving_zones {
                match rng.gen_range(0..4) {
                    0 => z.y = (z.y - 1).max(0),
                    1 => z.y = (z.y + 1).min(move_limit_y),
                    2 => z.x = (z.x - 1).max(0),
                    _ => z.x = (z.x + 1).min(move_limit_x),
                }
            }
            self.moving_buckets = self.build_buckets(false);
        }

        if self.step_count.is_multiple_of(STATIC_PERIOD) {
            for z in &mut self.static_zones {
                z.strength = rng.gen_range(0.20..=0.85);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn coverage(world: &GridWorld, f: impl Fn(&GridWorld, Position) -> f32) -> f64 {
        let mut hit = 0usize;
        let mut total = 0usize;
        for y in 0..world.height {
            for x in 0..world.width {
                total += 1;
                if f(world, Position { x, y }) > 0.0 {
                    hit += 1;
                }
            }
        }
        f64::from(u32::try_from(hit).unwrap_or(u32::MAX)) / f64::from(u32::try_from(total).unwrap_or(u32::MAX))
    }

    #[test]
    fn sudden_points_cover_about_10_percent_and_change_at_100() {
        let mut world = GridWorld::new(1000, 1000);
        let mut rng = StdRng::seed_from_u64(1);
        let before: Vec<bool> = (0..1000)
            .flat_map(|y| (0..1000).map(move |x| (x, y)))
            .map(|(x, y)| world.sudden_threat(Position { x, y }) > 0.0)
            .collect();
        let cov = f64::from(u32::try_from(before.iter().filter(|b| **b).count()).unwrap_or(u32::MAX))
            / f64::from(u32::try_from(before.len()).unwrap_or(u32::MAX));
        assert!((0.09..0.11).contains(&cov), "sudden coverage {cov}");
        for y in 0..1000 {
            for x in 0..1000 {
                let s = world.sudden_threat(Position { x, y });
                assert!(s == 0.0 || (0.30..=0.80).contains(&s), "strength {s}");
            }
        }
        for _ in 0..99 {
            world.step_threats(&mut rng);
        }
        let mid: Vec<bool> = (0..1000)
            .flat_map(|y| (0..1000).map(move |x| (x, y)))
            .map(|(x, y)| world.sudden_threat(Position { x, y }) > 0.0)
            .collect();
        assert_eq!(before, mid, "sudden layout must hold until step 100");
        world.step_threats(&mut rng);
        let after: Vec<bool> = (0..1000)
            .flat_map(|y| (0..1000).map(move |x| (x, y)))
            .map(|(x, y)| world.sudden_threat(Position { x, y }) > 0.0)
            .collect();
        assert_ne!(before, after, "sudden layout must change at step 100");
    }

    #[test]
    fn moving_zones_cover_about_5_percent_and_move_at_50() {
        let mut world = GridWorld::new(1000, 1000);
        let mut rng = StdRng::seed_from_u64(2);
        assert_eq!(world.moving_zones.len(), 2000);
        let cov = coverage(&world, |w, p| w.zone_threat(p, false));
        assert!((0.03..0.07).contains(&cov), "moving coverage {cov}");
        let before: Vec<(i32, i32)> = world.moving_zones.iter().map(|z| (z.x, z.y)).collect();
        for _ in 0..49 {
            world.step_threats(&mut rng);
        }
        let mid: Vec<(i32, i32)> = world.moving_zones.iter().map(|z| (z.x, z.y)).collect();
        assert_eq!(before, mid, "moving zones must hold until step 50");
        world.step_threats(&mut rng);
        let after: Vec<(i32, i32)> = world.moving_zones.iter().map(|z| (z.x, z.y)).collect();
        let moved = before
            .iter()
            .zip(after.iter())
            .filter(|(a, b)| (a.0 - b.0).abs() + (a.1 - b.1).abs() == 1)
            .count();
        assert!(moved > before.len() * 9 / 10, "moved {moved} of {}", before.len());
    }

    #[test]
    fn static_zones_stay_fixed_and_change_strength_at_1000() {
        let mut world = GridWorld::new(1000, 1000);
        let mut rng = StdRng::seed_from_u64(3);
        assert_eq!(world.static_zones.len(), 1000);
        let cov = coverage(&world, |w, p| w.zone_threat(p, true));
        assert!((0.06..0.14).contains(&cov), "static coverage {cov}");
        let pos_before: Vec<(i32, i32)> = world.static_zones.iter().map(|z| (z.x, z.y)).collect();
        let str_before: Vec<f32> = world.static_zones.iter().map(|z| z.strength).collect();
        for _ in 0..999 {
            world.step_threats(&mut rng);
        }
        let str_mid: Vec<f32> = world.static_zones.iter().map(|z| z.strength).collect();
        assert_eq!(str_before, str_mid, "static strength must hold until step 1000");
        world.step_threats(&mut rng);
        let pos_after: Vec<(i32, i32)> = world.static_zones.iter().map(|z| (z.x, z.y)).collect();
        let str_after: Vec<f32> = world.static_zones.iter().map(|z| z.strength).collect();
        assert_eq!(pos_before, pos_after, "static zones must not move");
        assert_ne!(str_before, str_after, "static strength must change at step 1000");
        assert!(str_after.iter().all(|s| (0.20..=0.85).contains(s)));
    }

    #[test]
    fn bucket_lookup_matches_brute_force_across_bucket_borders() {
        let mut world = GridWorld::new(450, 330);
        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..250 {
            world.step_threats(&mut rng);
        }
        for y in 0..world.height {
            for x in 0..world.width {
                let p = Position { x, y };
                for is_static in [false, true] {
                    let (zones, size) = if is_static {
                        (&world.static_zones, STATIC_SIZE)
                    } else {
                        (&world.moving_zones, MOVING_SIZE)
                    };
                    let brute = zones
                        .iter()
                        .filter(|z| x >= z.x && x < z.x + size && y >= z.y && y < z.y + size)
                        .map(|z| z.strength)
                        .fold(0.0f32, f32::max);
                    let fast = world.zone_threat(p, is_static);
                    assert!((brute - fast).abs() < 1e-6, "mismatch at ({x},{y}) static={is_static}");
                }
                let t = world.get_threat(p);
                assert!((0.0..=1.0).contains(&t));
            }
        }
    }

    #[test]
    fn random_goal_is_valid_and_free() {
        let world = GridWorld::new(1000, 1000);
        let mut rng = StdRng::seed_from_u64(5);
        for _ in 0..200 {
            let g = world.random_goal(&mut rng, &[]);
            assert!(world.is_valid(g));
            assert!(world.get_social_value(g) <= 0.0);
        }
    }

    #[test]
    fn social_zones_2x2_cover_about_15_percent_and_stay_static() {
        let mut world = GridWorld::new(1000, 1000);
        let mut rng = StdRng::seed_from_u64(6);
        let snapshot = |w: &GridWorld| -> Vec<f32> {
            (0..w.height)
                .flat_map(|y| (0..w.width).map(move |x| Position { x, y }))
                .map(|p| w.get_social_value(p))
                .collect()
        };
        // Все 4 клетки плитки 2x2 имеют одинаковую соцценность (кроме препятствий).
        for ty in 0..500 {
            for tx in 0..500 {
                let vals: Vec<f32> = (0..2)
                    .flat_map(|dy| (0..2).map(move |dx| Position { x: tx * 2 + dx, y: ty * 2 + dy }))
                    .filter(|p| world.is_valid(*p))
                    .map(|p| world.get_social_value(p))
                    .collect();
                if let Some(&first) = vals.first() {
                    assert!(vals.iter().all(|v| v.to_bits() == first.to_bits()), "tile ({tx},{ty}) not uniform: {vals:?}");
                    assert!(first == 0.0 || (0.25..=0.55).contains(&first), "strength {first}");
                }
            }
        }
        let before = snapshot(&world);
        let hit = before.iter().filter(|v| **v > 0.0).count();
        let cov = f64::from(u32::try_from(hit).unwrap_or(u32::MAX))
            / f64::from(u32::try_from(before.len()).unwrap_or(u32::MAX));
        assert!((0.13..0.17).contains(&cov), "social coverage {cov}");
        assert_eq!(world.get_social_value(Position { x: -1, y: 0 }), 0.0);
        assert_eq!(world.get_social_value(Position { x: 0, y: 1000 }), 0.0);
        // Соцзоны статичны: 2000 тиков мира их не меняют.
        for _ in 0..2000 {
            world.step_threats(&mut rng);
        }
        let after = snapshot(&world);
        assert_eq!(before, after, "social zones must stay static");
    }
}
