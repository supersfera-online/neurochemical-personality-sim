// ======================================================================
// ЭТАП 3: + GridWorld — масштабируемая среда (без стен и сторон света)
// Сохранено: 3 слоя угроз, social_zones 2x2, goal, лог зон для live_plot.py
// Обновлено: семантический Action (0..=3), мир без obstacles и смерти о стену
// ======================================================================

use rand::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    Explore,
    ApproachSocial,
    Withdraw,
    Aggressive,
}

impl Action {
    pub const ACTION_DIM: i64 = 4;

    pub fn to_index(self) -> i64 {
        match self {
            Action::Explore => 0,
            Action::ApproachSocial => 1,
            Action::Withdraw => 2,
            Action::Aggressive => 3,
        }
    }

    pub fn from_index(idx: i64) -> Self {
        match idx {
            1 => Action::ApproachSocial,
            2 => Action::Withdraw,
            3 => Action::Aggressive,
            // 0 и любой неизвестный индекс -> нейтральное исследование
            _ => Action::Explore,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Position {
    pub x: i32,
    pub y: i32,
}

impl Position {
    /// Нормализованный вектор состояния для RL
    pub fn to_state_vec(self, width: i32, height: i32) -> Vec<f32> {
        vec![
            (f64::from(self.x) / f64::from(width)) as f32,
            (f64::from(self.y) / f64::from(height)) as f32,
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

/// Пишет один блок зон: строка-заголовок и по строке "x y сила" на зону.
fn write_zone_block(
    out: &mut impl std::io::Write,
    kind: &str,
    step: usize,
    zones: &[ThreatZone],
) -> std::io::Result<()> {
    writeln!(out, "ZONES kind={kind} step={step} count={}", zones.len())?;
    for z in zones {
        writeln!(out, "{} {} {:.2}", z.x, z.y, z.strength)?;
    }
    out.flush()
}

#[derive(Clone, Debug)]
pub struct GridWorld {
    pub width: i32,
    pub height: i32,
    /// Зерно статичных приятных соцзон 2x2 (15% карты).
    social_seed: u64,
    /// Счётчик тиков мира (растёт в `step_threats`).
    step_count: usize,
    /// Слой 1: зерно внезапных точек 1x1.
    sudden_seed: u64,
    /// Слой 2: движущиеся зоны 5x5.
    moving_zones: Vec<ThreatZone>,
    moving_buckets: Vec<Vec<u64>>,
    /// Слой 3: статичные зоны 10x10.
    static_zones: Vec<ThreatZone>,
    static_buckets: Vec<Vec<u64>>,
    buckets_x: usize,
    buckets_y: usize,
}

impl GridWorld {
    pub fn new(width: i32, height: i32) -> Self {
        let mut rng = rand::thread_rng();
        let area = i64::from(width) * i64::from(height);
        let buckets_x = usize::try_from((width + BUCKET - 1) / BUCKET)
        .unwrap_or(1)
        .max(1);
        let buckets_y = usize::try_from((height + BUCKET - 1) / BUCKET)
        .unwrap_or(1)
        .max(1);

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
        let bx = usize::try_from(
            (x / BUCKET).clamp(0, i32::try_from(self.buckets_x).unwrap_or(i32::MAX) - 1),
        )
        .unwrap_or(0);
        let by = usize::try_from(
            (y / BUCKET).clamp(0, i32::try_from(self.buckets_y).unwrap_or(i32::MAX) - 1),
        )
        .unwrap_or(0);
        by * self.buckets_x + bx
    }

    /// Раскладывает зоны по секторам по их левому верхнему углу.
    fn build_buckets(&self, is_static: bool) -> Vec<Vec<u64>> {
        let zones = if is_static {
            &self.static_zones
        } else {
            &self.moving_zones
        };
        let mut buckets = vec![Vec::new(); self.buckets_x * self.buckets_y];
        for (i, z) in zones.iter().enumerate() {
            let idx = self.bucket_index(z.x, z.y);
            if let (Some(bucket), Ok(id)) = (buckets.get_mut(idx), u64::try_from(i)) {
                bucket.push(id);
            }
        }
        buckets
    }

    /// Проверка, что координаты лежат в пределах карты (препятствий и стен больше нет).
    pub fn in_bounds(&self, pos: Position) -> bool {
        pos.x >= 0 && pos.x < self.width && pos.y >= 0 && pos.y < self.height
    }

    /// Совместимый алиас `in_bounds`: любая клетка внутри карты проходима.
    pub fn is_valid(&self, pos: Position) -> bool {
        self.in_bounds(pos)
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
            let Some(bucket) = buckets.get(b) else {
                continue;
            };
            for &id in bucket {
                let Some(z) = zones.get(id as usize) else {
                    continue;
                };
                if pos.x >= z.x && pos.x < z.x + size && pos.y >= z.y && pos.y < z.y + size {
                    best = best.max(z.strength);
                }
            }
        }
        best
    }

    /// Случайная клетка под личную цель агента:
    /// не соцзона, не в списке исключений и по возможности вне зон угроз.
    pub fn random_goal(&self, rng: &mut impl Rng, exclude: &[Position]) -> Position {
        let mut fallback: Option<Position> = None;
        for _ in 0..1000 {
            let pos = Position {
                x: rng.gen_range(0..self.width),
                y: rng.gen_range(0..self.height),
            };
            if !(self.in_bounds(pos)
                && self.get_social_value(pos) == 0.0
                && !exclude.contains(&pos))
            {
                continue;
            }
            if self.zone_threat(pos, true) <= 0.0 && self.sudden_threat(pos) <= 0.0 {
                return pos;
            }
            if fallback.is_none() {
                fallback = Some(pos);
            }
        }
        fallback.unwrap_or_else(|| Position {
            x: rng.gen_range(0..self.width),
                                y: rng.gen_range(0..self.height),
        })
    }

    pub fn get_extrinsic_reward(&self, pos: Position, goal: Option<Position>) -> f32 {
        if goal == Some(pos) { 10.0 } else { 0.0 }
    }

    /// Суммарный вред трёх слоёв в клетке, не больше 1.0.
    pub fn get_threat(&self, pos: Position) -> f32 {
        if !self.in_bounds(pos) {
            return 0.0;
        }
        let s1 = self.sudden_threat(pos);
        let s2 = self.zone_threat(pos, false);
        let s3 = self.zone_threat(pos, true);
        (s1 + s2 + s3).min(1.0)
    }

    /// Статичные приятные соцзоны 2x2: 15% плиток 2x2 карты, сила 0.25..=0.55.
    /// Раскладка задаётся хешем плитки (tx, ty) и не зависит от шага мира.
    pub fn get_social_value(&self, pos: Position) -> f32 {
        if !self.in_bounds(pos) {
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

    /// Стены отменены, а цель остаётся на месте и продолжает давать награду,
    /// поэтому терминальных клеток в мире нет.
    pub fn is_terminal(&self, _pos: Position) -> bool {
        false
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

    /// Заголовок лога зон: размеры мира и параметры, по которым внезапные точки
    /// восстанавливаются бит в бит (см. `sudden_hash` и `sudden_threat`).
    pub fn write_zones_header(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        writeln!(
            out,
            "WORLD width={} height={} moving_size={MOVING_SIZE} static_size={STATIC_SIZE} moving_period={MOVING_PERIOD} static_period={STATIC_PERIOD}",
            self.width, self.height
        )?;
        writeln!(
            out,
            "SUDDEN algo=splitmix64_v1 seed={} period={SUDDEN_PERIOD} modulo=100 threshold=10 strength_shift=48 strength_div=65535 strength_base=0.30 strength_span=0.50",
            self.sudden_seed
        )?;
        writeln!(
            out,
            "SUDDEN_HASH epoch_mul=0xD1B54A32D192ED03 x_mul=0xA24BAED4963EE407 y_mul=0x9FB21C651E98DF25 mix_add=0x9E3779B97F4A7C15 mix_mul1=0xBF58476D1CE4E5B9 mix_mul2=0x94D049BB133111EB shifts=30,27,31"
        )?;
        out.flush()
    }

    /// Записывает в лог зон текущие статичные и движущиеся зоны.
    /// `step` в заголовке блока — счётчик тиков мира; эпоха внезапных точек = `step / period`.
    /// Статичные зоны пишутся, только если с прошлой записи сменился их период.
    /// Возвращает номер периода статичных зон, записанного последним.
    pub fn write_zones(
        &self,
        out: &mut impl std::io::Write,
        last_static_period: Option<usize>,
    ) -> std::io::Result<usize> {
        let period = self.step_count / STATIC_PERIOD;
        if last_static_period != Some(period) {
            write_zone_block(out, "static", self.step_count, &self.static_zones)?;
        }
        write_zone_block(out, "moving", self.step_count, &self.moving_zones)?;
        Ok(period)
    }

    /// Пора ли писать очередной снимок зон (раз в `interval` тиков мира).
    pub fn zones_due(&self, interval: usize) -> bool {
        self.step_count.is_multiple_of(interval)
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
        f64::from(u32::try_from(hit).unwrap_or(u32::MAX))
        / f64::from(u32::try_from(total).unwrap_or(u32::MAX))
    }

    #[test]
    fn semantic_actions_roundtrip_and_world_has_no_walls() {
        let world = GridWorld::new(20, 20);
        for idx in 0..Action::ACTION_DIM {
            assert_eq!(Action::from_index(idx).to_index(), idx);
        }
        assert_eq!(Action::from_index(99), Action::Explore);
        assert!(world.is_valid(Position { x: 10, y: 9 }));
        assert!(world.is_valid(Position { x: 10, y: 11 }));
        assert!(!world.is_terminal(Position { x: 0, y: 0 }));
    }

    /// Эталонные значения для проверки хеша в `live_plot.py`:
    /// (эпоха, x, y, хеш, биты силы `f32`).
    #[test]
    fn sudden_hash_matches_reference_values() {
        let seed: u64 = 0xFEDC_BA98_7654_3210;
        let cases: [(u32, i32, i32, u64, u32); 12] = [
            (0, 0, 0, 0x869F_85FE_068A_7B68, 0x0000_0000),
            (0, 1_234, 5_678, 0xBAFD_1169_7CFA_FCAD, 0x3F2A_4BAA),
            (7, 9_999, 9_999, 0xF5CA_11A9_DB64_D412, 0x0000_0000),
            (499, 42, 7_777, 0x6A08_4465_0EAD_8418, 0x0000_0000),
            (0, 148, 377, 0xE39D_31DC_387D_6F58, 0x3F3E_9BBF),
            (0, 555, 1_378, 0x64F4_5E1E_F581_60B1, 0x3ECC_8DCD),
            (1, 408, 1_014, 0x9B35_3FFB_7C54_517F, 0x3F1A_679A),
            (1, 630, 1_560, 0x3FCA_834A_702F_9910, 0x3ED9_63DA),
            (120, 453, 864, 0xDF4A_DA87_3A5B_E488, 0x3F3C_723C),
            (120, 675, 1_378, 0x3674_A3DD_5D87_91BE, 0x3ED0_0DD0),
            (499, 869, 923, 0x7038_F234_80D5_4993, 0x3F04_E905),
            (499, 1_905, 3_471, 0x0F5E_2593_71DB_3060, 0x3EA8_F7A9),
        ];
        let mut world = GridWorld::new(10_000, 10_000);
        world.sudden_seed = seed;
        for (epoch, x, y, hash, bits) in cases {
            assert_eq!(
                sudden_hash(seed, u64::from(epoch), x, y),
                       hash,
                       "hash ({epoch},{x},{y})"
            );
            world.step_count = usize::try_from(epoch).unwrap_or(0) * SUDDEN_PERIOD;
            let s = world.sudden_threat(Position { x, y });
            assert_eq!(s.to_bits(), bits, "strength ({epoch},{x},{y}) = {s}");
        }
    }

    #[test]
    fn zones_log_has_header_and_blocks() {
        let mut world = GridWorld::new(500, 400);
        let mut buf: Vec<u8> = Vec::new();
        world.write_zones_header(&mut buf).unwrap();
        let first = world.write_zones(&mut buf, None).unwrap();
        let mut rng = StdRng::seed_from_u64(8);
        world.step_threats(&mut rng);
        assert!(world.zones_due(1));
        world.write_zones(&mut buf, Some(first)).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.starts_with("WORLD width=500 height=400 moving_size=5 static_size=10"));
        assert!(text.contains(&format!("seed={} ", world.sudden_seed)));
        assert_eq!(text.matches("ZONES kind=static").count(), 1);
        assert_eq!(text.matches("ZONES kind=moving").count(), 2);
        assert!(text.contains("ZONES kind=static step=0 count=200\n"));
        assert!(text.contains("ZONES kind=moving step=1 count=400\n"));
        assert_eq!(text.lines().count(), 3 + 3 + 200 + 800);
    }

    #[test]
    fn sudden_points_cover_about_10_percent_and_change_at_100() {
        let mut world = GridWorld::new(1000, 1000);
        let mut rng = StdRng::seed_from_u64(1);
        let before: Vec<bool> = (0..1000)
        .flat_map(|y| (0..1000).map(move |x| (x, y)))
        .map(|(x, y)| world.sudden_threat(Position { x, y }) > 0.0)
        .collect();
        let cov = f64::from(
            u32::try_from(before.iter().filter(|b| **b).count()).unwrap_or(u32::MAX),
        ) / f64::from(u32::try_from(before.len()).unwrap_or(u32::MAX));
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
        assert!(
            moved > before.len() * 9 / 10,
                "moved {moved} of {}",
                before.len()
        );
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
                    assert!(
                        (brute - fast).abs() < 1e-6,
                            "mismatch at ({x},{y}) static={is_static}"
                    );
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
        // Все 4 клетки каждой плитки 2x2 имеют одинаковую соцценность.
        for ty in 0..500 {
            for tx in 0..500 {
                let vals: Vec<f32> = (0..2)
                .flat_map(|dy| {
                    (0..2).map(move |dx| Position {
                        x: tx * 2 + dx,
                        y: ty * 2 + dy,
                    })
                })
                .map(|p| world.get_social_value(p))
                .collect();
                if let Some(&first) = vals.first() {
                    assert!(
                        vals.iter().all(|v| v.to_bits() == first.to_bits()),
                            "tile ({tx},{ty}) not uniform: {vals:?}"
                    );
                    assert!(
                        first == 0.0 || (0.25..=0.55).contains(&first),
                            "strength {first}"
                    );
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
