//! Things several tests need.
#![allow(dead_code)]

use flac_tracer::{Error, FlacReader};
use std::io::Read;

/// Small random number generator (SplitMix64), so that tests need no crate and
/// always see the same numbers.
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }
}

/// Interleaved audio that resembles music: tones that fade, related channels
/// and a little noise.
pub fn music(channels: u32, bits: u32, len: usize) -> Vec<i32> {
    let mut random = Random(u64::from(channels * 100 + bits));
    let amplitude = f64::from(1u32 << (bits - 1)) * 0.7;
    let mut samples = Vec::new();
    for i in 0..len {
        let t = i as f64;
        let fade = 1.0 - (i % 9000) as f64 / 9000.0;
        let tone = (t * 0.03).sin() * 0.6 + (t * 0.171).sin() * 0.3 * fade;
        for c in 0..channels {
            let own = (t * 0.05 * f64::from(c + 1)).sin() * 0.1;
            let noise = (random.next() % 1000) as f64 / 1000.0 - 0.5;
            samples.push(((tone + own + noise * 0.002) * amplitude) as i32);
        }
    }
    samples
}

/// Decodes everything, which has to work without errors.
pub fn decode<R: Read>(input: R) -> (Vec<i32>, FlacReader<R>) {
    let mut reader = FlacReader::new(input).unwrap();
    let mut samples = Vec::new();
    let mut position = 0;
    while let Some(frame) = reader.next_frame().unwrap() {
        assert_eq!(frame.first_sample(), position);
        position += frame.len() as u64;
        frame.append_interleaved(&mut samples);
    }
    (samples, reader)
}

/// Decodes what can be decoded. Returns the positions and samples of all
/// frames and the errors in between.
pub fn decode_damaged(input: &[u8]) -> (Vec<(u64, Vec<i32>)>, Vec<Error>) {
    let (mut frames, mut errors) = (Vec::new(), Vec::new());
    let mut reader = match FlacReader::new(input) {
        Ok(reader) => reader,
        Err(e) => return (frames, vec![e]),
    };
    loop {
        match reader.next_frame() {
            Ok(Some(frame)) => {
                let mut samples = Vec::new();
                frame.append_interleaved(&mut samples);
                frames.push((frame.first_sample(), samples));
            }
            Ok(None) => return (frames, errors),
            Err(e) => errors.push(e),
        }
        assert!(errors.len() <= input.len(), "decoding does not end");
    }
}
