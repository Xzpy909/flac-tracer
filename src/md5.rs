//! MD5 (RFC 1321), which FLAC uses as a checksum of the unencoded audio.

const SHIFTS: [[u32; 4]; 4] = [[7, 12, 17, 22], [5, 9, 14, 20], [4, 11, 16, 23], [6, 10, 15, 21]];

#[rustfmt::skip]
const SINES: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

#[derive(Clone)]
pub(crate) struct Md5 {
    state: [u32; 4],
    pending: Vec<u8>,
    length: u64,
}

impl Md5 {
    pub(crate) fn new() -> Self {
        Md5 {
            state: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476],
            pending: Vec::new(),
            length: 0,
        }
    }

    /// Adds samples the way FLAC defines it: interleaved, signed, little
    /// endian, each in as many whole bytes as the bit depth needs.
    pub(crate) fn update_samples(&mut self, channels: &[Vec<i32>], bits_per_sample: u32) {
        match bits_per_sample.div_ceil(8) {
            1 => self.update_with_width::<1>(channels),
            2 => self.update_with_width::<2>(channels),
            3 => self.update_with_width::<3>(channels),
            _ => self.update_with_width::<4>(channels),
        }
    }

    fn update_with_width<const WIDTH: usize>(&mut self, channels: &[Vec<i32>]) {
        let old = self.pending.len();
        let frames = channels.first().map_or(0, Vec::len);
        let stride = WIDTH * channels.len();
        self.pending.resize(old + frames * stride, 0);
        for (c, samples) in channels.iter().enumerate() {
            let slots = self.pending[old..].chunks_exact_mut(stride);
            for (slot, s) in slots.zip(samples) {
                if let Some(slot) = slot[c * WIDTH..].first_chunk_mut::<WIDTH>() {
                    slot.copy_from_slice(&s.to_le_bytes()[..WIDTH]);
                }
            }
        }
        self.length += (frames * stride) as u64;
        self.process();
    }

    fn process(&mut self) {
        let whole = self.pending.len() / 64 * 64;
        for block in self.pending[..whole].chunks_exact(64) {
            compress(&mut self.state, block);
        }
        self.pending.drain(..whole);
    }

    pub(crate) fn finish(mut self) -> [u8; 16] {
        self.pending.push(0x80);
        while self.pending.len() % 64 != 56 {
            self.pending.push(0);
        }
        self.pending.extend((self.length * 8).to_le_bytes());
        self.process();
        let mut digest = [0; 16];
        for (out, word) in digest.chunks_exact_mut(4).zip(self.state) {
            out.copy_from_slice(&word.to_le_bytes());
        }
        digest
    }
}

fn compress(state: &mut [u32; 4], block: &[u8]) {
    let mut words = [0u32; 16];
    for (w, b) in words.iter_mut().zip(block.chunks_exact(4)) {
        *w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    }
    let [mut a, mut b, mut c, mut d] = *state;
    // The steps are written out, so that the compiler knows which word and
    // which constant each one uses.
    macro_rules! step {
        ($mix:expr, $index:expr, $i:expr, $a:ident $b:ident $c:ident $d:ident) => {
            let sum = $a.wrapping_add(SINES[$i]).wrapping_add(words[$index($i) % 16]);
            let sum = $mix(sum, $b, $c, $d).rotate_left(SHIFTS[$i / 16][$i % 4]);
            $a = $b.wrapping_add(sum);
        };
    }
    macro_rules! round {
        ($mix:expr, $index:expr, $($i:literal)*) => {
            $(
                step!($mix, $index, $i, a b c d);
                step!($mix, $index, $i + 1, d a b c);
                step!($mix, $index, $i + 2, c d a b);
                step!($mix, $index, $i + 3, b c d a);
            )*
        };
    }
    // `mix` adds to `sum`. In the second round that goes in two parts, because
    // the first one does not have to wait for the newest value, `b`.
    let mix = |sum: u32, b: u32, c: u32, d: u32| sum.wrapping_add(d ^ (b & (c ^ d)));
    round!(mix, |i: usize| i, 0 4 8 12);
    let mix = |sum: u32, b: u32, c: u32, d: u32| sum.wrapping_add(!d & c).wrapping_add(d & b);
    round!(mix, |i: usize| 5 * i + 1, 16 20 24 28);
    let mix = |sum: u32, b: u32, c: u32, d: u32| sum.wrapping_add(c ^ d ^ b);
    round!(mix, |i: usize| 3 * i + 5, 32 36 40 44);
    let mix = |sum: u32, b: u32, c: u32, d: u32| sum.wrapping_add(c ^ (b | !d));
    round!(mix, |i: usize| 7 * i, 48 52 56 60);
    for (s, v) in state.iter_mut().zip([a, b, c, d]) {
        *s = s.wrapping_add(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(text: &str) -> String {
        let mut md5 = Md5::new();
        let bytes = text.bytes().map(|b| b as i32).collect();
        md5.update_samples(&[bytes], 8);
        md5.finish().iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn rfc_1321_examples() {
        assert_eq!(hex(""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(hex("abc"), "900150983cd24fb0d6963f7d28e17f72");
        let digits = "1234567890".repeat(8);
        assert_eq!(hex(&digits), "57edf4a22be3c955ac49da2e2107b67a");
    }
}
