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
    // Lags are computed in groups of four, a size that suits vector units.
    let mut sums = [0.0; MAX_ORDER + 4];
    for (group, sums) in sums.chunks_exact_mut(4).enumerate().take(max_lag / 4 + 1) {
        let mut acc = [0.0; 4];
        // For lags `4 * group` to `4 * group + 3`, oldest first.
        let start = (MAX_ORDER).checked_sub(4 * group + 3);
        if let Some(start) = start {
            for (s, past) in newest.iter().zip(windowed[start + unused..].windows(4)) {
                for (a, p) in acc.iter_mut().zip(past) {
                    *a += s * p;
                }
            }
            acc.reverse();
        } else {
            // Only lag 32 is left.
            acc[0] = newest.iter().zip(&windowed[unused..]).map(|(a, b)| a * b).sum();
        }
        sums.copy_from_slice(&acc);
    }
    let mut result = [0.0; MAX_ORDER + 1];
    result.copy_from_slice(&sums[..=MAX_ORDER]);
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

        if let Some(p) = quantize(&coefs, precision) {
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
    let gain: u64 = predictor.coefs.iter().map(|c| u64::from(c.unsigned_abs())).sum();
    let narrow = gain << (bits - 1) <= i32::MAX as u64;
    // Oldest first, like the samples.
    let mut factors = [0; MAX_ORDER];
    for (f, c) in factors.iter_mut().zip(predictor.coefs.iter().rev()) {
        *f = *c;
    }
    macro_rules! by_order {
        ($($n:literal)*) => {
            match predictor.coefs.len() {
                $($n => {
                    let factors = factors.first_chunk::<$n>()?;
                    if narrow {
                        residual_with(samples, factors, |history, factors| {
                            let products = history.iter().zip(factors).map(|(h, f)| h * f);
                            i64::from(products.sum::<i32>() >> predictor.shift)
                        })
                    } else {
                        residual_with(samples, factors, |history, factors| {
                            let products = history.iter().zip(factors);
                            let sum: i64 = products.map(|(&h, &f)| i64::from(h) * i64::from(f)).sum();
                            sum >> predictor.shift
                        })
                    }
                })*
                _ => None,
            }
        };
    }
    by_order!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32)
}

#[inline(always)]
fn residual_with<const N: usize>(
    samples: &[i32],
    factors: &[i32; N],
    predict: impl Fn(&[i32; N], &[i32; N]) -> i64,
) -> Option<Vec<i32>> {
    let mut fits = true;
    let residual = samples
        .windows(N + 1)
        .map(|w| {
            let history = w.first_chunk().unwrap_or(&[0; N]);
            let r = i64::from(w[N]) - predict(history, factors);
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
        // Noise with almost nothing left of its high frequencies, as in audio
        // with a high sample rate.
        let mut noise = 1u32;
        let mut stages = [0.0; 24];
        let samples: Vec<i32> = (0..8192)
            .map(|_| {
                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let mut value = f64::from(noise as i32) / 300.0;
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
