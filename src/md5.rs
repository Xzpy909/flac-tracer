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
        let width = bits_per_sample.div_ceil(8) as usize;
        let old = self.pending.len();
        let frames = channels.first().map_or(0, Vec::len);
        let stride = width * channels.len();
        self.pending.resize(old + frames * stride, 0);
        for (c, samples) in channels.iter().enumerate() {
            let slots = self.pending[old..].chunks_exact_mut(stride);
            for (slot, s) in slots.zip(samples) {
                slot[c * width..][..width].copy_from_slice(&s.to_le_bytes()[..width]);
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
    macro_rules! round {
        ($n:literal, $mix:expr, $index:expr) => {
            for i in 0..4 {
                for j in 0..4 {
                    let at = 4 * i + j;
                    let sum = a
                        .wrapping_add(words[$index(at) % 16])
                        .wrapping_add(SINES[16 * $n + at])
                        .wrapping_add($mix(b, c, d));
                    a = d;
                    d = c;
                    c = b;
                    b = b.wrapping_add(sum.rotate_left(SHIFTS[$n][j]));
                }
            }
        };
    }
    round!(0, |b: u32, c: u32, d: u32| d ^ (b & (c ^ d)), |i: usize| i);
    round!(1, |b: u32, c: u32, d: u32| (d & b).wrapping_add(!d & c), |i: usize| 5 * i + 1);
    round!(2, |b: u32, c: u32, d: u32| b ^ c ^ d, |i: usize| 3 * i + 5);
    round!(3, |b: u32, c: u32, d: u32| c ^ (b | !d), |i: usize| 7 * i);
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
