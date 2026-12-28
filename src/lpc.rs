//! Finding a linear predictor for a block of samples.
//!
//! The result only affects how small the output gets, never whether it is
//! right, so floating-point numbers are fine here.

/// Largest order the format allows.
pub(crate) const MAX_ORDER: usize = 32;

/// Numbers of bits to try for the coefficients. The format allows up to 15.
const PRECISIONS: std::ops::RangeInclusive<u32> = 7..=15;

/// A predictor as FLAC stores it.
#[derive(Clone, Debug)]
pub(crate) struct Predictor {
    /// The factor for the newest sample comes first.
    pub(crate) coefs: Vec<i32>,
    /// Bits per factor.
    pub(crate) precision: u32,
    /// Predictions are divided by two to the power of this.
    pub(crate) shift: u32,
}

/// A window that is flat in the middle. `taper` is the part of it that is not.
pub(crate) fn tukey_window(len: usize, taper: f64) -> Vec<f64> {
    let ramp = taper / 2.0 * len as f64;
    let rise = |distance: f64| {
        let x = (distance / ramp).min(1.0);
        0.5 - 0.5 * (std::f64::consts::PI * x).cos()
    };
    (0..len).map(|i| rise((i.min(len - 1 - i)) as f64 + 0.5)).collect()
}

/// Finds a good predictor of at most `max_order` coefficients. `bits` is the
/// bit depth of the samples. `scratch` is only there to reuse its memory.
pub(crate) fn find_predictor(
    samples: &[i32],
    window: &[f64],
    bits: u32,
    max_order: usize,
    scratch: &mut Vec<f64>,
) -> Option<Predictor> {
    let max_order = max_order.min(MAX_ORDER).min(samples.len().checked_sub(1)?);
    let correlation = autocorrelation(samples, window, max_order, scratch);
    solve(&correlation[..=max_order], samples.len(), bits)
}

fn autocorrelation(
    samples: &[i32],
    window: &[f64],
    max_lag: usize,
    windowed: &mut Vec<f64>,
) -> [f64; MAX_ORDER + 1] {
    // Zeros in front, so that every sample has a full history.
    windowed.clear();
    windowed.resize(MAX_ORDER, 0.0);
    windowed.extend(samples.iter().zip(window).map(|(&s, w)| f64::from(s) * w));
    // Where the window is zero there is nothing to add up.
    let used = window.iter().rposition(|&w| w != 0.0).map_or(0, |last| last + 1);
    let unused = window.iter().position(|&w| w != 0.0).unwrap_or(0).min(used);
    let newest = &windowed[MAX_ORDER + unused..MAX_ORDER + used];
    let mut result = [0.0; MAX_ORDER + 1];
    for (lag, result) in result.iter_mut().enumerate().take(max_lag + 1) {
        // Several sums side by side suit vector units, and do not have to wait
        // for each other.
        let older = &windowed[MAX_ORDER + unused - lag..][..newest.len()];
        let mut sums = [0.0; 8];
        let (groups, older_groups) = (newest.chunks_exact(8), older.chunks_exact(8));
        let rest = groups.remainder().iter().zip(older_groups.remainder());
        for (a, b) in groups.zip(older_groups) {
            for (sum, (a, b)) in sums.iter_mut().zip(a.iter().zip(b)) {
                *sum += a * b;
            }
        }
        let rest: f64 = rest.map(|(a, b)| a * b).sum();
        *result = sums.iter().sum::<f64>() + rest;
    }
    result
}

/// Solves for the coefficients with the Levinson-Durbin recursion, which passes
/// through all lower orders on its way. Returns those of the order that is
/// expected to take the least space for `len` samples of `bits` bits. With steep
/// spectra, as in audio with high sample rates, long predictors lose a lot when
/// their coefficients are rounded, so that is part of the expectation.
fn solve(correlation: &[f64], len: usize, bits: u32) -> Option<Predictor> {
    // Good enough to compare the orders. The best is looked for at the end.
    let precision = if bits > 17 { 14 } else { len.ilog2().clamp(7, 13) };
    // Bits for the residual, from the size of a Rice code for values that
    // follow a Laplace distribution, and for the predictor.
    let cost = |error: f64, order: usize, precision: u32| {
        let variance = error.max(0.0) / len as f64;
        let each = (0.5 * (variance * 0.24).log2()).max(0.0) + 1.0;
        each * len as f64 + f64::from(bits + precision) * order as f64
    };
    let mut error = correlation[0];
    if error.is_nan() || error <= 0.0 {
        return None;
    }
    let mut coefs: Vec<f64> = Vec::with_capacity(correlation.len());
    let mut best: Option<(f64, Predictor)> = None;
    let mut best_exact = (0.0, Vec::new());
    for order in 1..correlation.len() {
        let past = correlation[1..order].iter().rev();
        let predicted: f64 = coefs.iter().zip(past).map(|(c, r)| c * r).sum();
        let reflection = (correlation[order] - predicted) / error;
        let previous = coefs.clone();
        for (c, p) in coefs.iter_mut().zip(previous.iter().rev()) {
            *c -= reflection * p;
        }
        coefs.push(reflection);
        error *= 1.0 - reflection * reflection;

        // Rounding only makes it worse, so there is often no need to try.
        let lowest = cost(error, order, precision);
        let promising = best.as_ref().is_none_or(|b| lowest < b.0);
        if let Some(p) = promising.then(|| quantize(&coefs, precision)).flatten() {
            let cost = cost(error + rounding_error(&coefs, &p, correlation), order, precision);
            if cost.is_finite() && best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, p));
                best_exact = (error, coefs.clone());
            }
        }
        if error.is_nan() || error <= 0.0 {
            break;
        }
    }
    let (error, coefs) = best_exact;
    for precision in PRECISIONS {
        if best.as_ref().is_some_and(|b| cost(error, coefs.len(), precision) >= b.0) {
            break;
        }
        let Some(p) = quantize(&coefs, precision) else { continue };
        let cost = cost(error + rounding_error(&coefs, &p, correlation), coefs.len(), precision);
        if best.as_ref().is_some_and(|b| cost < b.0) {
            best = Some((cost, p));
        }
    }
    best.map(|b| b.1)
}

/// How much rounding the coefficients adds to the squared error of the
/// predictions.
fn rounding_error(exact: &[f64], rounded: &Predictor, correlation: &[f64]) -> f64 {
    let scale = 1.0 / f64::from(1u32 << rounded.shift);
    let mut change = [0.0; MAX_ORDER];
    for ((d, e), &r) in change.iter_mut().zip(exact).zip(&rounded.coefs) {
        *d = f64::from(r) * scale - e;
    }
    // The error is smallest for the exact ones. Around them it grows with
    // the square of the change.
    let change = &change[..exact.len()];
    let products =
        |lag: usize| -> f64 { change[lag..].iter().zip(change).map(|(a, b)| a * b).sum() };
    let others: f64 = (1..change.len()).map(|lag| products(lag) * correlation[lag]).sum();
    products(0) * correlation[0] + 2.0 * others
}

/// Turns coefficients into whole numbers of `precision` bits.
fn quantize(coefs: &[f64], precision: u32) -> Option<Predictor> {
    let largest = coefs.iter().fold(0.0, |m: f64, c| m.max(c.abs()));
    if !largest.is_finite() || largest == 0.0 {
        return None;
    }
    let magnitude = largest.log2().floor() as i32 + 1;
    let shift = (precision as i32 - 1 - magnitude).clamp(0, 15) as u32;
    let scale = f64::from(1u32 << shift);
    let limit = f64::from(1i32 << (precision - 1));
    // Pass rounding errors on to the next coefficient, so they even out.
    let mut carry = 0.0;
    let coefs: Vec<i32> = coefs
        .iter()
        .map(|c| {
            carry += c * scale;
            let rounded = carry.round().clamp(-limit, limit - 1.0);
            carry -= rounded;
            rounded as i32
        })
        .collect();
    coefs.iter().any(|&c| c != 0).then_some(Predictor { coefs, precision, shift })
}

/// Computes the residual of all samples but the first `coefs.len()`. Returns
/// `None` if one is too large for FLAC.
pub(crate) fn residual(samples: &[i32], predictor: &Predictor, bits: u32) -> Option<Vec<i32>> {
    // Oldest first, like the samples.
    let mut factors = [0; MAX_ORDER];
    for (f, c) in factors.iter_mut().zip(predictor.coefs.iter().rev()) {
        *f = *c;
    }
    let shift = predictor.shift;
    let gain: u64 = predictor.coefs.iter().map(|c| u64::from(c.unsigned_abs())).sum();
    let short = samples.iter().fold(true, |all, &s| all & (i32::from(s as i16) == s));
    // Limits for the sums of products. The residual is too small to overflow
    // in the first two cases.
    let largest_sum = gain << (bits - 1);
    let use_short = short && gain << 15 < 1 << 30;
    let use_floats = bits <= 30 && largest_sum < 1 << 50 && largest_sum >> shift < 1 << 30;
    macro_rules! by_order {
        ($($n:literal)*) => {
            match predictor.coefs.len() {
                $($n => {
                    let factors = factors.first_chunk::<$n>()?;
                    if use_short {
                        Some(residual_of_short(samples, factors, shift))
                    } else if use_floats {
                        residual_with_floats(samples, factors, shift)
                    } else {
                        residual_of_any(samples, factors, shift)
                    }
                })*
                _ => None,
            }
        };
    }
    by_order!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32)
}

/// For samples of 16 bits. Processors have an instruction for sums of products
/// of such numbers, which makes this the fastest.
fn residual_of_short<const N: usize>(samples: &[i32], factors: &[i32; N], shift: u32) -> Vec<i32> {
    let samples: Vec<i16> = samples.iter().map(|&s| s as i16).collect();
    let factors = factors.map(|f| f as i16);
    let zeros = [0; N];
    let residual = samples.windows(N + 1).map(|w| {
        let history = w.first_chunk().unwrap_or(&zeros);
        let products = history.iter().zip(&factors).map(|(&h, &f)| i32::from(h) * i32::from(f));
        i32::from(w[N]) - (products.sum::<i32>() >> shift)
    });
    residual.collect()
}

/// For sums below 2^50 and predictions below 2^30. Products of large whole
/// numbers are slow without special instructions, but floating-point numbers
/// of this size are exact too.
fn residual_with_floats<const N: usize>(
    samples: &[i32],
    factors: &[i32; N],
    shift: u32,
) -> Option<Vec<i32>> {
    /// At this size the last bits of a number are its whole part.
    const WHOLE: f64 = (3u64 << 51) as f64;
    const GROUP: usize = 16;

    let scale = 1.0 / f64::from(1u32 << shift);
    let factors = factors.map(|f| f64::from(f) * scale);
    // Turns rounding to the nearest number into rounding down.
    let start = 0.5 * scale - 0.5;
    let floats: Vec<f64> = samples.iter().map(|&s| s.into()).collect();
    let current = samples.get(N..)?;
    let mut residual = vec![0; current.len()];

    let done = residual.len() / GROUP * GROUP;
    let (whole, rest) = residual.split_at_mut(done);
    let groups = whole.chunks_exact_mut(GROUP).zip(current.chunks_exact(GROUP));
    for ((group, current), i) in groups.zip((0..).step_by(GROUP)) {
        let mut sums = [start; GROUP];
        for (j, f) in factors.iter().enumerate() {
            let history = floats[i + j..].first_chunk::<GROUP>()?;
            for (sum, h) in sums.iter_mut().zip(history) {
                *sum += f * h;
            }
        }
        for ((r, s), sum) in group.iter_mut().zip(current).zip(sums) {
            *r = s.wrapping_sub((sum + WHOLE).to_bits() as i32);
        }
    }
    for (r, w) in rest.iter_mut().zip(floats[done..].windows(N + 1)) {
        let sum: f64 = w.iter().zip(&factors).map(|(h, f)| h * f).sum();
        *r = (w[N] - sum.floor()) as i32;
    }
    Some(residual)
}

fn residual_of_any<const N: usize>(
    samples: &[i32],
    factors: &[i32; N],
    shift: u32,
) -> Option<Vec<i32>> {
    let mut fits = true;
    let residual = samples
        .windows(N + 1)
        .map(|w| {
            let products = w.iter().zip(factors).map(|(&h, &f)| i64::from(h) * i64::from(f));
            let r = i64::from(w[N]) - (products.sum::<i64>() >> shift);
            fits &= r.unsigned_abs() < 1 << 31;
            r as i32
        })
        .collect();
    fits.then_some(residual)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autocorrelation_matches_its_definition() {
        let samples: Vec<i32> = (0..100).map(|i| (i * i * 7919) % 201 - 100).collect();
        let window = tukey_window(samples.len(), 0.5);
        let x: Vec<f64> = samples.iter().zip(&window).map(|(&s, w)| f64::from(s) * w).collect();
        for max_lag in [1, 8, 12, 31, 32] {
            let result = autocorrelation(&samples, &window, max_lag, &mut Vec::new());
            for lag in 0..=max_lag {
                let expected: f64 = x[lag..].iter().zip(&x).map(|(a, b)| a * b).sum();
                assert!((result[lag] - expected).abs() < 1e-6, "lag {lag}");
            }
        }
    }

    #[test]
    fn a_sine_is_predicted_by_two_coefficients() {
        let samples: Vec<i32> =
            (0..4096).map(|i| (10000.0 * (f64::from(i) * 0.05).sin()) as i32).collect();
        let window = tukey_window(samples.len(), 0.5);
        let p = find_predictor(&samples, &window, 16, 8, &mut Vec::new()).unwrap();
        let residual = residual(&samples, &p, 16).unwrap();
        assert!(residual.iter().all(|r| r.abs() < 20));
    }

    #[test]
    fn rounding_error_matches_its_definition() {
        let samples: Vec<i32> = (0..200).map(|i| (i * i * 7919) % 201 - 100).collect();
        let window = tukey_window(samples.len(), 0.5);
        let correlation = autocorrelation(&samples, &window, 6, &mut Vec::new());
        let exact = [0.9, -0.35, 0.21, 0.04, -0.11, 0.06];
        let rounded = quantize(&exact, 5).unwrap();
        let scale = f64::from(1 << rounded.shift);
        let changes: Vec<f64> =
            exact.iter().zip(&rounded.coefs).map(|(e, &r)| f64::from(r) / scale - e).collect();
        let mut expected = 0.0;
        for (i, a) in changes.iter().enumerate() {
            for (j, b) in changes.iter().enumerate() {
                expected += a * b * correlation[i.abs_diff(j)];
            }
        }
        let result = rounding_error(&exact, &rounded, &correlation);
        assert!(expected > 0.0 && (result / expected - 1.0).abs() < 1e-9);
    }

    #[test]
    fn longer_predictors_are_no_worse_for_steep_spectra() {
        for seed in 1..=4u32 {
            // Noise with almost nothing left of its high frequencies, as in
            // audio with a high sample rate.
            let mut noise = seed;
            let mut stages = [0.0; 16];
            let samples: Vec<i32> = (0..8192)
                .map(|_| {
                    noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let mut value = f64::from(noise as i32) / 3000.0;
                    for stage in &mut stages {
                        *stage += 0.5 * (value - *stage);
                        value = *stage;
                    }
                    value as i32
                })
                .collect();
            let window = tukey_window(samples.len(), 0.5);
            let size = |max_order| {
                let p = find_predictor(&samples, &window, 24, max_order, &mut Vec::new()).unwrap();
                let residual = residual(&samples, &p, 24).unwrap();
                residual.iter().map(|r| f64::from(r.abs())).sum::<f64>()
            };
            assert!(size(32) < 1.1 * size(12), "{} {}", size(32), size(12));
        }
    }

    #[test]
    fn all_ways_to_compute_a_residual_agree() {
        let mut state = 1u32;
        let mut random = |bits: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state as i32 >> (32 - bits)
        };
        for i in 0..500 {
            let bits = [8, 16, 17, 24, 25, 30, 32][i % 7];
            let precision = 5 + i as u32 % 11;
            let coefs: Vec<i32> = (0..i % 32 + 1).map(|_| random(precision)).collect();
            let samples: Vec<i32> = (0..100 + i % 40).map(|_| random(bits)).collect();
            let shift = i as u32 / 7 % 16;
            let expected: Vec<i64> = (coefs.len()..samples.len())
                .map(|t| {
                    let products = coefs.iter().zip(samples[..t].iter().rev());
                    let sum: i64 = products.map(|(&c, &s)| i64::from(c) * i64::from(s)).sum();
                    i64::from(samples[t]) - (sum >> shift)
                })
                .collect();
            let fits = expected.iter().all(|r| r.unsigned_abs() < 1 << 31);
            let result = residual(&samples, &Predictor { coefs, precision, shift }, bits);
            let result = result.map(|r| r.into_iter().map(i64::from).collect::<Vec<_>>());
            assert_eq!(result, fits.then_some(expected), "case {i}");
        }
    }
}
