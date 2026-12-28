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

/// Maps 0, -1, 1, -2, 2... to 0, 1, 2, 3, 4...
fn fold(residual: i32) -> u32 {
    ((residual << 1) ^ (residual >> 31)) as u32
}

/// What each coding would cost for all partitions of one size.
struct Costs {
    /// The Rice parameters with a cost in `rice`, starting at this one.
    first_parameter: usize,
    /// How many parameters there are.
    width: usize,
    /// Bits for each parameter, for one partition after the other.
    rice: Vec<u64>,
    /// Bits needed to store any sample of a partition as a plain number.
    raw_bits: Vec<u32>,
    /// Samples in each partition. The first one has `order` samples fewer.
    len: usize,
    order: usize,
}

/// The sum of all `values`, each without its lowest `shift` bits. The values
/// have at most `bits` bits.
fn sum_shifted(values: &[u32], shift: u32, bits: u32) -> u64 {
    // Sums that fit in 32 bits suit vector units better.
    if (values.len() as u64) << bits.saturating_sub(shift) <= 1 << 32 {
        values.iter().map(|v| v >> shift).sum::<u32>().into()
    } else {
        values.iter().map(|v| u64::from(v >> shift)).sum()
    }
}

impl Costs {
    /// `folded` holds the residual after [`fold`].
    fn new(folded: &[u32], order: usize, len: usize) -> Self {
        let (first, rest) = folded.split_at(len - order);
        let partitions = || std::iter::once(first).chain(rest.chunks_exact(len));

        // With a larger parameter k, each sample has one more low bit, and the
        // unary parts lose half of their length, rounded up. The first gets no
        // smaller and the second no larger as k grows, so the best k is the
        // first where the change does not pay off. From the sum of the samples
        // follow bounds for it. The best k for several partitions together is
        // between the best ones for each.
        let reaches = |factor: u64, samples: usize, target: u64| {
            let covers = |k: &usize| (factor * samples as u64) << k >= target;
            (0..MAX_PARAMETER).find(covers).unwrap_or(MAX_PARAMETER)
        };
        let mut raw_bits = Vec::with_capacity(rest.len() / len + 1);
        let mut sums = partitions().map(|part| {
            let bits = 32 - part.iter().fold(0, |all, u| all | u).leading_zeros();
            raw_bits.push(bits);
            sum_shifted(part, 0, bits)
        });
        let sum = sums.next().unwrap_or(0);
        let mut low = reaches(3, first.len(), sum + first.len() as u64);
        let mut high = reaches(1, first.len(), sum);
        // The others are all of the same length.
        let (least, most) = sums.fold((u64::MAX, 0), |(l, m), sum| (l.min(sum), m.max(sum)));
        if least <= most {
            low = low.min(reaches(3, len, least + len as u64));
            high = high.max(reaches(1, len, most));
        }
        // If the best is out of reach for short parameters, their largest is
        // the best of them.
        let first_parameter = low.min(MAX_SHORT_PARAMETER);
        let width = high.max(first_parameter) + 1 - first_parameter;

        let mut rice = Vec::with_capacity(raw_bits.len() * width);
        for (part, &bits) in partitions().zip(&raw_bits) {
            for k in first_parameter..first_parameter + width {
                let high = sum_shifted(part, k as u32, bits);
                rice.push(high + part.len() as u64 * (k as u64 + 1));
            }
        }
        Costs { first_parameter, width, rice, raw_bits, len, order }
    }

    /// Joins each pair of neighboring partitions to one.
    fn merge(&mut self) {
        let count = self.raw_bits.len() / 2;
        for i in 0..count {
            for j in 0..self.width {
                let from = 2 * i * self.width + j;
                self.rice[i * self.width + j] = self.rice[from] + self.rice[from + self.width];
            }
            self.raw_bits[i] = self.raw_bits[2 * i].max(self.raw_bits[2 * i + 1]);
        }
        self.rice.truncate(count * self.width);
        self.raw_bits.truncate(count);
        self.len *= 2;
    }

    /// For each partition, the costs of the parameters up to the given one, and
    /// the bits and the cost for plain numbers.
    fn partitions(&self, max_parameter: usize) -> impl Iterator<Item = (&[u64], u32, u64)> {
        let count = self.width.min(max_parameter + 1 - self.first_parameter);
        let samples = std::iter::once(self.len - self.order).chain(std::iter::repeat(self.len));
        self.rice.chunks_exact(self.width).zip(&self.raw_bits).zip(samples).map(
            move |((rice, &bits), samples)| {
                // The size of plain numbers is stored in five bits.
                let raw = samples as u64 * u64::from(bits) + 5;
                (&rice[..count], bits, if bits < 32 { raw } else { u64::MAX })
            },
        )
    }

    /// Size of all partitions without their parameters.
    fn total(&self, max_parameter: usize) -> u64 {
        self.partitions(max_parameter)
            .map(|(rice, _, raw)| rice.iter().fold(raw, |min, &cost| min.min(cost)))
            .sum()
    }

    /// The codings that lead to this size.
    fn codings(&self, max_parameter: usize) -> Vec<Coding> {
        self.partitions(max_parameter)
            .map(|(rice, bits, raw)| {
                let best = (self.first_parameter as u32..).zip(rice).min_by_key(|(_, &cost)| cost);
                match best {
                    Some((k, &cost)) if cost <= raw => Coding::Rice(k),
                    _ => Coding::Raw(bits),
                }
            })
            .collect()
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
    let folded: Vec<u32> = residual.iter().map(|&r| fold(r)).collect();
    let mut costs = Costs::new(&folded, order, block_size >> partition_order);
    let long_is_useful = costs.first_parameter + costs.width > MAX_SHORT_PARAMETER + 1;

    let mut best: Option<RicePlan> = None;
    loop {
        for long_parameters in [false, true] {
            if long_parameters && !long_is_useful {
                continue;
            }
            let (max, width) =
                if long_parameters { (MAX_PARAMETER, 5) } else { (MAX_SHORT_PARAMETER, 4) };
            let cost = 6 + costs.total(max) + width * costs.raw_bits.len() as u64;
            if best.as_ref().is_none_or(|b| cost < b.cost) {
                let partitions = costs.codings(max);
                best = Some(RicePlan { cost, long_parameters, partitions });
            }
        }
        if costs.raw_bits.len() == 1 {
            break;
        }
        costs.merge();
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The size of the best plan, found by trying everything.
    fn smallest(residual: &[i32], order: usize, max_partition_order: u32) -> u64 {
        let block_size = residual.len() + order;
        let mut smallest = u64::MAX;
        for partition_order in 0..=max_partition_order {
            let len = block_size >> partition_order;
            if len << partition_order != block_size || len <= order {
                break;
            }
            let (first, rest) = residual.split_at(len - order);
            for (max, width) in [(MAX_SHORT_PARAMETER, 4), (MAX_PARAMETER, 5)] {
                let mut cost = 6;
                for part in std::iter::once(first).chain(rest.chunks(len)) {
                    let rice = |k: usize| -> u64 {
                        part.iter().map(|&r| u64::from(fold(r) >> k) + k as u64 + 1).sum()
                    };
                    let bits = part.iter().map(|&r| 32 - fold(r).leading_zeros()).max().unwrap();
                    let raw =
                        if bits < 32 { part.len() as u64 * u64::from(bits) + 5 } else { u64::MAX };
                    cost += width + (0..=max).map(rice).min().unwrap().min(raw);
                }
                smallest = smallest.min(cost);
            }
        }
        smallest
    }

    #[test]
    fn plans_are_the_smallest_possible() {
        let mut state = 1u64;
        let mut random = || {
            state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (state >> 32) as i32
        };
        for i in 0..600 {
            let block_size = [16, 24, 64, 192, 256][i % 5];
            let order = i % 13;
            // The loudness changes within the block, and there are peaks.
            let loudness = i as u32 % 32;
            let residual: Vec<i32> = (order..block_size)
                .map(|j| {
                    let quieter = (j / 16 * (i / 32)) as u32 % 9;
                    let peak = if random() & 63 == 0 { 6 } else { 0 };
                    let shift = (31 - loudness + quieter).saturating_sub(peak).min(31);
                    (random() >> shift).max(-i32::MAX)
                })
                .collect();
            let plan = plan(&residual, order, 8);
            assert_eq!(plan.cost, smallest(&residual, order, 8), "case {i}");
        }
    }
}
