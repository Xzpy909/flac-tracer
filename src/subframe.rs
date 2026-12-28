//! Encoding of one channel of a frame.

use std::borrow::Cow;
use std::ops::Sub;

use crate::bits::BitWriter;
use crate::lpc::{self, Predictor};
use crate::rice::{self, RicePlan};

/// Limit for the partitions while predictors are compared. Smaller ones hardly
/// change which is best.
const COMPARE_PARTITION_ORDER: u32 = 6;

/// How much effort to put into a subframe.
pub(crate) struct Effort {
    pub(crate) max_lpc_order: usize,
    pub(crate) max_partition_order: u32,
    /// Windows to try for the linear prediction, as long as a block.
    pub(crate) windows: Vec<Vec<f64>>,
    /// Stereo modes that look worse than the best by this many bits per sample
    /// are not tried.
    pub(crate) mode_tolerance: f64,
}

/// A subframe that is ready to be written.
pub(crate) struct Subframe {
    /// Size in bits.
    pub(crate) cost: u64,
    /// Bit depth without the wasted bits.
    bits: u32,
    wasted: u32,
    kind: Kind,
}

enum Kind {
    Constant(i32),
    Verbatim(Vec<i32>),
    Predicted {
        /// `None` for a fixed predictor, whose order shows in `warm_up`.
        predictor: Option<Predictor>,
        /// The first samples, which are stored as they are.
        warm_up: Vec<i32>,
        residual: Vec<i32>,
        rice: RicePlan,
    },
}

impl Subframe {
    /// Finds a small representation of `samples`, which have `bits` bits. Only
    /// the first of the windows is used, and small partitions are left out.
    pub(crate) fn new(samples: &[i32], bits: u32, fixed: FixedOrder, effort: &Effort) -> Self {
        if samples.iter().all(|&s| s == samples[0]) {
            let cost = 8 + u64::from(bits);
            return Subframe { cost, bits, wasted: 0, kind: Kind::Constant(samples[0]) };
        }
        // Zero bits at the end of all samples need not be stored. There are
        // fewer than `bits` of them, as not all samples are zero.
        let wasted = samples.iter().fold(0, |all, s| all | s).trailing_zeros();
        let samples = without_wasted_bits(samples, wasted);
        let bits = bits - wasted;

        let mut subframe = Subframe {
            cost: 8 + u64::from(wasted) + u64::from(bits) * samples.len() as u64,
            bits,
            wasted,
            kind: Kind::Verbatim(samples.to_vec()),
        };
        if effort.max_lpc_order > 0 {
            subframe.try_window(&samples, &effort.windows[0], effort);
        }
        // A closer look is only worth it if the residual is not clearly larger.
        let worth_it = match &subframe.kind {
            Kind::Predicted { residual, .. } => {
                let other: u64 = residual.iter().map(|r| u64::from(r.unsigned_abs())).sum();
                fixed.sum >> wasted <= other / 2 * 3
            }
            _ => true,
        };
        if worth_it {
            if let Some(residual) = fixed_residual(&samples, bits, fixed.order) {
                subframe.try_residual(&samples, None, fixed.order, residual, effort);
            }
        }
        subframe
    }

    /// Tries all the other windows.
    pub(crate) fn improve(&mut self, samples: &[i32], effort: &Effort) {
        if effort.max_lpc_order > 0 && !matches!(self.kind, Kind::Constant(_)) {
            let samples = without_wasted_bits(samples, self.wasted);
            for window in effort.windows.iter().skip(1) {
                self.try_window(&samples, window, effort);
            }
        }
    }

    /// Splits the residual into partitions as small as allowed.
    pub(crate) fn finish(&mut self, effort: &Effort) {
        if effort.max_partition_order <= COMPARE_PARTITION_ORDER {
            return;
        }
        if let Kind::Predicted { warm_up, residual, rice, .. } = &mut self.kind {
            let better = rice::plan(residual, warm_up.len(), effort.max_partition_order);
            self.cost = self.cost - rice.cost + better.cost;
            *rice = better;
        }
    }

    fn try_window(&mut self, samples: &[i32], window: &[f64], effort: &Effort) {
        let order = effort.max_lpc_order;
        let found = lpc::find_predictor(samples, window, self.bits, order, &mut Vec::new());
        let Some(predictor) = found else { return };
        if let Some(residual) = lpc::residual(samples, &predictor, self.bits) {
            let order = predictor.coefs.len();
            self.try_residual(samples, Some(predictor), order, residual, effort);
        }
    }

    /// Uses this residual if it takes less space.
    fn try_residual(
        &mut self,
        samples: &[i32],
        predictor: Option<Predictor>,
        order: usize,
        residual: Vec<i32>,
        effort: &Effort,
    ) {
        let max_partition_order = effort.max_partition_order.min(COMPARE_PARTITION_ORDER);
        let rice = rice::plan(&residual, order, max_partition_order);
        let coefs = predictor.as_ref().map_or(0, |p| 9 + p.precision as u64 * order as u64);
        let other = 8 + u64::from(self.wasted) + u64::from(self.bits) * order as u64 + coefs;
        let cost = other.saturating_add(rice.cost);
        if cost < self.cost {
            self.cost = cost;
            let warm_up = samples[..order].to_vec();
            self.kind = Kind::Predicted { predictor, warm_up, residual, rice };
        }
    }

    pub(crate) fn write(&self, out: &mut BitWriter) {
        let code = match &self.kind {
            Kind::Constant(_) => 0,
            Kind::Verbatim(_) => 1,
            Kind::Predicted { predictor: None, warm_up, .. } => 8 + warm_up.len(),
            Kind::Predicted { predictor: Some(_), warm_up, .. } => 31 + warm_up.len(),
        };
        // The leading zero bit is included.
        out.write(7, code as u64);
        out.write(1, u64::from(self.wasted > 0));
        if self.wasted > 0 {
            out.write_unary(self.wasted - 1);
        }
        match &self.kind {
            Kind::Constant(value) => out.write_signed(self.bits, (*value).into()),
            Kind::Verbatim(samples) => self.write_samples(out, samples),
            Kind::Predicted { predictor, warm_up, residual, rice } => {
                self.write_samples(out, warm_up);
                if let Some(p) = predictor {
                    out.write(4, u64::from(p.precision - 1));
                    out.write(5, p.shift.into());
                    for &c in &p.coefs {
                        out.write_signed(p.precision, c.into());
                    }
                }
                rice::write(out, rice, residual, warm_up.len());
            }
        }
    }

    fn write_samples(&self, out: &mut BitWriter, samples: &[i32]) {
        for &s in samples {
            out.write_signed(self.bits, s.into());
        }
    }
}

fn without_wasted_bits(samples: &[i32], wasted: u32) -> Cow<'_, [i32]> {
    if wasted > 0 {
        samples.iter().map(|s| s >> wasted).collect()
    } else {
        samples.into()
    }
}

/// The fixed predictor that suits a channel best.
#[derive(Clone, Copy)]
pub(crate) struct FixedOrder {
    order: usize,
    /// The sum of all absolute values in its residual.
    pub(crate) sum: u64,
}

impl FixedOrder {
    pub(crate) fn find(samples: &[i32], bits: u32) -> Self {
        // Each order is the difference of neighbors in the one below. The
        // differences can grow by a bit each time.
        let sums =
            if bits <= 25 { difference_sums(samples, bits) } else { wide_difference_sums(samples) };
        let possible = 5.min(samples.len());
        let (order, &sum) =
            sums[..possible].iter().enumerate().min_by_key(|s| s.1).unwrap_or((0, &0));
        FixedOrder { order, sum }
    }
}

/// Sums of the absolute differences of order 0 to 4. The first four samples do
/// not count, as not all orders have them.
fn difference_sums(samples: &[i32], bits: u32) -> [u64; 5] {
    // Few enough for a sum of 32 bits, as the largest is below 2^(bits + 3).
    let len = 256.min(1 << (28 - bits));
    let mut sums = [0; 5];
    for start in (4..samples.len()).step_by(len) {
        let part = &samples[start - 4..samples.len().min(start + len)];
        let mut part_sums = [0u32; 5];
        for w in part.windows(5) {
            let [a, b, c, d, e] = [w[0], w[1], w[2], w[3], w[4]];
            let (a1, b1, c1, d1) = (b - a, c - b, d - c, e - d);
            let (a2, b2, c2) = (b1 - a1, c1 - b1, d1 - c1);
            let (a3, b3) = (b2 - a2, c2 - b2);
            for (sum, value) in part_sums.iter_mut().zip([e, d1, c2, b3, b3 - a3]) {
                *sum += value.unsigned_abs();
            }
        }
        for (sum, part) in sums.iter_mut().zip(part_sums) {
            *sum += u64::from(part);
        }
    }
    sums
}

/// The same for samples of any size.
fn wide_difference_sums(samples: &[i32]) -> [u64; 5] {
    let mut current: Vec<i64> = samples.iter().map(|&s| s.into()).collect();
    let mut sums = [0; 5];
    for (order, sum) in sums.iter_mut().enumerate() {
        *sum = current.iter().skip(4 - order).map(|d| d.unsigned_abs()).sum();
        current = current.windows(2).map(|w| w[1] - w[0]).collect();
    }
    sums
}

/// The residual of a fixed predictor, or `None` if it is too large for FLAC.
fn fixed_residual(samples: &[i32], bits: u32, order: usize) -> Option<Vec<i32>> {
    if bits + (order as u32) < 32 {
        return Some(differences(samples.to_vec(), order));
    }
    let residual = differences(samples.iter().map(|&s| i64::from(s)).collect(), order);
    let fits = residual.iter().all(|r| r.unsigned_abs() < 1 << 31);
    fits.then(|| residual.iter().map(|&r| r as i32).collect())
}

/// Takes the difference of neighbors `order` times.
fn differences<T: Copy + Sub<Output = T>>(mut values: Vec<T>, order: usize) -> Vec<T> {
    for _ in 0..order {
        values = values.windows(2).map(|w| w[1] - w[0]).collect();
    }
    values
}
