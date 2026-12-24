//! Choosing and writing the coding of a residual.

use crate::bits::BitWriter;

/// Largest Rice parameter there is.
const MAX_PARAMETER: usize = 30;
/// Largest parameter that fits in the shorter, 4-bit form.
const MAX_SHORT_PARAMETER: usize = 14;

/// How the samples of one partition are stored.
#[derive(Clone, Copy, Debug)]
enum Coding {
    Rice(u32),
    /// As plain numbers of this many bits.
    Raw(u32),
}

/// The best way found to store a residual.
#[derive(Clone, Debug)]
pub(crate) struct RicePlan {
    /// Size of the coded residual in bits.
    pub(crate) cost: u64,
    long_parameters: bool,
    partitions: Vec<Coding>,
}

/// What each coding would cost for one partition, without its parameter.
#[derive(Clone)]
struct Costs {
    rice: [u64; MAX_PARAMETER + 1],
    samples: u64,
    /// Bits needed to store any of the samples as a plain number.
    raw_bits: u32,
}

/// Maps 0, -1, 1, -2, 2... to 0, 1, 2, 3, 4...
fn fold(residual: i32) -> u32 {
    ((residual << 1) ^ (residual >> 31)) as u32
}

impl Costs {
    /// `parameters` is how many Rice parameters are worth a look.
    fn new(residual: &[i32], parameters: usize) -> Self {
        let samples = residual.len() as u64;
        let mut rice = [u64::MAX; MAX_PARAMETER + 1];
        for (k, cost) in rice.iter_mut().enumerate().take(parameters) {
            let high: u64 = residual.iter().map(|&r| u64::from(fold(r) >> k)).sum();
            *cost = high + samples * (k as u64 + 1);
        }
        let all = residual.iter().fold(0, |all, &r| all | fold(r));
        Costs { rice, samples, raw_bits: 32 - all.leading_zeros() }
    }

    /// The costs for two neighboring partitions as one.
    fn merge(&self, other: &Costs) -> Costs {
        let mut merged = self.clone();
        for (a, b) in merged.rice.iter_mut().zip(other.rice) {
            *a = a.saturating_add(b);
        }
        merged.samples += other.samples;
        merged.raw_bits = merged.raw_bits.max(other.raw_bits);
        merged
    }

    fn best(&self, max_parameter: usize) -> (u64, Coding) {
        let mut best = (u64::MAX, Coding::Rice(0));
        for (k, &cost) in self.rice[..=max_parameter].iter().enumerate() {
            if cost < best.0 {
                best = (cost, Coding::Rice(k as u32));
            }
        }
        // The size of plain numbers is stored in five bits.
        let raw = self.samples * u64::from(self.raw_bits) + 5;
        if self.raw_bits < 32 && raw < best.0 {
            best = (raw, Coding::Raw(self.raw_bits));
        }
        best
    }
}

/// Finds the cheapest partitioning for the residual of a block whose first
/// `order` samples are stored in another way.
pub(crate) fn plan(residual: &[i32], order: usize, max_partition_order: u32) -> RicePlan {
    let block_size = residual.len() + order;
    let mut partition_order = max_partition_order.min(block_size.trailing_zeros());
    while partition_order > 0 && block_size >> partition_order <= order {
        partition_order -= 1;
    }

    // Measure the finest partitions, then get the others by merging.
    let all = residual.iter().fold(0, |all, &r| all | fold(r));
    let parameters = (33 - all.leading_zeros() as usize).min(MAX_PARAMETER + 1);
    let len = block_size >> partition_order;
    let (first, rest) = residual.split_at(len - order);
    let mut costs = vec![Costs::new(first, parameters)];
    costs.extend(rest.chunks_exact(len).map(|part| Costs::new(part, parameters)));

    let mut best: Option<RicePlan> = None;
    loop {
        for long_parameters in [false, true] {
            if long_parameters && parameters <= MAX_SHORT_PARAMETER + 1 {
                continue;
            }
            let (max, width) =
                if long_parameters { (MAX_PARAMETER, 5) } else { (MAX_SHORT_PARAMETER, 4) };
            let cost =
                6 + costs.iter().fold(0u64, |sum, c| sum.saturating_add(c.best(max).0 + width));
            if best.as_ref().is_none_or(|b| cost < b.cost) {
                let partitions = costs.iter().map(|c| c.best(max).1).collect();
                best = Some(RicePlan { cost, long_parameters, partitions });
            }
        }
        if costs.len() == 1 {
            break;
        }
        costs = costs.chunks_exact(2).map(|pair| pair[0].merge(&pair[1])).collect();
    }
    best.unwrap_or(RicePlan { cost: u64::MAX, long_parameters: false, partitions: Vec::new() })
}

pub(crate) fn write(out: &mut BitWriter, plan: &RicePlan, residual: &[i32], order: usize) {
    out.write(2, plan.long_parameters.into());
    out.write(4, plan.partitions.len().trailing_zeros().into());
    let width = if plan.long_parameters { 5 } else { 4 };
    let len = (residual.len() + order) / plan.partitions.len();
    let mut rest = residual;
    for (i, coding) in plan.partitions.iter().enumerate() {
        let (part, after) = rest.split_at(if i == 0 { len - order } else { len });
        rest = after;
        match *coding {
            Coding::Rice(k) => {
                out.write(width, k.into());
                for &r in part {
                    let folded = fold(r);
                    let zeros = folded >> k;
                    let low = u64::from(folded) & ((1 << k) - 1);
                    if zeros + 1 + k <= 56 {
                        out.write(zeros + 1 + k, 1 << k | low);
                    } else {
                        out.write_unary(zeros);
                        out.write(k, low);
                    }
                }
            }
            Coding::Raw(bits) => {
                // All ones mark a partition of plain numbers.
                out.write(width, u64::MAX);
                out.write(5, bits.into());
                for &r in part {
                    out.write_signed(bits, r.into());
                }
            }
        }
    }
}
