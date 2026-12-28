//! Encoding of one channel of a frame.

use std::ops::Sub;

use crate::bits::BitWriter;
use crate::lpc::{self, Predictor};
use crate::rice::{self, RicePlan};

/// How much effort to put into a subframe.
pub(crate) struct Effort {
    pub(crate) max_lpc_order: usize,
    pub(crate) max_partition_order: u32,
    /// Windows to try for the linear prediction, as long as a block.
    pub(crate) windows: Vec<Vec<f64>>,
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
    /// Finds a small representation of `samples`, which have `bits` bits.
    pub(crate) fn new(samples: &[i32], bits: u32, effort: &Effort) -> Self {
        if samples.iter().all(|&s| s == samples[0]) {
            let cost = 8 + u64::from(bits);
            return Subframe { cost, bits, wasted: 0, kind: Kind::Constant(samples[0]) };
        }
        // Zero bits at the end of all samples need not be stored. There are
        // fewer than `bits` of them, as not all samples are zero.
        let wasted = samples.iter().fold(0, |all, s| all | s).trailing_zeros();
        let shifted: Vec<i32>;
        let samples = if wasted > 0 {
            shifted = samples.iter().map(|s| s >> wasted).collect();
            &shifted
        } else {
            samples
        };
        let bits = bits - wasted;

        let mut candidates = Vec::new();
        if let Some((order, residual)) = fixed_residual(samples, bits) {
            candidates.push((None, order, residual));
        }
        if effort.max_lpc_order > 0 {
            let mut scratch = Vec::new();
            for window in &effort.windows {
                let order = effort.max_lpc_order;
                let found = lpc::find_predictor(samples, window, bits, order, &mut scratch);
                let Some(predictor) = found else { continue };
                if let Some(residual) = lpc::residual(samples, &predictor, bits) {
                    let order = predictor.coefs.len();
                    candidates.push((Some(predictor), order, residual));
                }
            }
        }

        let header = 8 + u64::from(wasted);
        let mut cost = header + u64::from(bits) * samples.len() as u64;
        let mut kind = None;
        for (predictor, order, residual) in candidates {
            let rice = rice::plan(&residual, order, effort.max_partition_order);
            let coefs = predictor.as_ref().map_or(0, |p| 9 + p.precision as u64 * order as u64);
            let total = (header + u64::from(bits) * order as u64 + coefs).saturating_add(rice.cost);
            if total < cost {
                cost = total;
                let warm_up = samples[..order].to_vec();
                kind = Some(Kind::Predicted { predictor, warm_up, residual, rice });
            }
        }
        let kind = kind.unwrap_or_else(|| Kind::Verbatim(samples.to_vec()));
        Subframe { cost, bits, wasted, kind }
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

/// Picks the fixed predictor that leaves the smallest residual. Returns its
/// order with the residual, or `None` if even that is too large for FLAC.
fn fixed_residual(samples: &[i32], bits: u32) -> Option<(usize, Vec<i32>)> {
    // Each order is the difference of neighbors in the one below. The
    // differences can grow by a bit each time.
    if bits + 4 < 32 {
        return smallest_difference(samples.to_vec(), |r| r.unsigned_abs().into());
    }
    let samples = samples.iter().map(|&s| i64::from(s)).collect();
    let (order, residual) = smallest_difference(samples, |r| r.unsigned_abs())?;
    let fits = residual.iter().all(|r| r.unsigned_abs() < 1 << 31);
    fits.then(|| (order, residual.iter().map(|&r| r as i32).collect()))
}

/// Takes the difference of neighbors up to four times. Returns how often was
/// best, and the result.
fn smallest_difference<T: Copy + Sub<Output = T>>(
    samples: Vec<T>,
    size: impl Fn(T) -> u64,
) -> Option<(usize, Vec<T>)> {
    let max_order = 4.min(samples.len().checked_sub(1)?);
    let mut best = (u64::MAX, 0, Vec::new());
    let mut current = samples;
    for order in 0..=max_order {
        let next = current.windows(2).map(|w| w[1] - w[0]).collect();
        // The first four samples do not count, as not all orders have them.
        let sum = current.iter().skip(4 - order).map(|&r| size(r)).sum();
        if sum < best.0 {
            best = (sum, order, current);
        }
        current = next;
    }
    Some((best.1, best.2))
}
