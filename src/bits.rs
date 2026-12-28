//! Reading and writing of bit fields, most significant bit first.

use crate::error::{Error, Result};

/// Reads bits from a byte slice.
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// Next byte to load into the cache.
    pos: usize,
    /// Upcoming bits, starting at the most significant one. Bits past `count`
    /// may already be filled in; if so they match the data.
    cache: u64,
    /// Number of bits in the cache that can be used, at most 63.
    count: u32,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0, cache: 0, count: 0 }
    }

    /// Tops the cache up to at least 56 bits, or to all that is left.
    #[inline(always)]
    fn refill(&mut self) {
        if let Some(bytes) = self.data.get(self.pos..).and_then(|d| d.first_chunk::<8>()) {
            self.cache |= u64::from_be_bytes(*bytes) >> self.count;
            self.pos += ((63 - self.count) >> 3) as usize;
            self.count |= 56;
        } else {
            self.refill_at_end();
        }
    }

    #[cold]
    fn refill_at_end(&mut self) {
        while self.count < 56 && self.pos < self.data.len() {
            self.cache |= u64::from(self.data[self.pos]) << (56 - self.count);
            self.pos += 1;
            self.count += 8;
        }
    }

    #[inline(always)]
    fn consume(&mut self, bits: u32) {
        self.cache <<= bits;
        self.count -= bits;
    }

    /// Reads an unsigned number of up to 56 bits.
    #[inline(always)]
    pub(crate) fn read(&mut self, bits: u32) -> Result<u64> {
        debug_assert!(bits <= 56);
        if self.count < bits {
            self.refill();
            if self.count < bits {
                return Err(Error::UnexpectedEnd);
            }
        }
        // Two shifts, because a shift by 64 is not allowed.
        let value = self.cache >> 1 >> (63 - bits);
        self.consume(bits);
        Ok(value)
    }

    /// Reads a two's complement number of up to 56 bits.
    #[inline(always)]
    pub(crate) fn read_signed(&mut self, bits: u32) -> Result<i64> {
        if bits == 0 {
            return Ok(0);
        }
        let unused = 64 - bits;
        Ok((self.read(bits)? << unused) as i64 >> unused)
    }

    /// Counts zero bits up to the next one bit, and skips that one bit too.
    #[inline(always)]
    pub(crate) fn read_unary(&mut self) -> Result<u32> {
        let mut total = 0u32;
        loop {
            let zeros = self.cache.leading_zeros();
            if zeros < self.count {
                self.consume(zeros + 1);
                return Ok(total + zeros);
            }
            // At most 8 * u32::MAX bits would be needed to overflow, and a
            // frame is limited to far less.
            total += self.count;
            let used = self.count;
            self.consume(used);
            self.refill();
            if self.count == 0 {
                return Err(Error::UnexpectedEnd);
            }
        }
    }

    /// Reads a run of Rice codes with parameter `k` into `out`.
    pub(crate) fn read_rice(&mut self, k: u32, out: &mut [i32]) -> Result<()> {
        for slot in out {
            self.refill();
            let zeros = self.cache.leading_zeros();
            let folded = if zeros + 1 + k <= self.count {
                // The whole code is in the cache. `zeros` is below 63 here.
                let rest = self.cache << (zeros + 1);
                let low = rest >> 1 >> (63 - k);
                self.consume(zeros + 1);
                self.consume(k);
                (u64::from(zeros) << k) | low
            } else {
                let high = u64::from(self.read_unary()?);
                (high << k) | self.read(k)?
            };
            // The largest 32-bit value would stand for -2^31, which is forbidden.
            if folded >= u32::MAX.into() {
                return Err(Error::Invalid("residual too large"));
            }
            let folded = folded as u32;
            *slot = (folded >> 1) as i32 ^ -((folded & 1) as i32);
        }
        Ok(())
    }

    /// Skips to the next byte boundary. Returns false if a skipped bit is set.
    pub(crate) fn align(&mut self) -> bool {
        let padding = self.count % 8;
        self.read(padding).is_ok_and(|bits| bits == 0)
    }

    /// Number of whole or started bytes used so far.
    pub(crate) fn byte_position(&self) -> usize {
        self.pos - (self.count / 8) as usize
    }
}

/// Collects bits into a byte vector.
#[derive(Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    /// Bits not written yet, in the lowest `count` positions.
    cache: u64,
    /// Always below 32 between calls.
    count: u32,
}

impl BitWriter {
    /// Writes the lowest `bits` bits of `value`, at most 56.
    #[inline(always)]
    pub(crate) fn write(&mut self, bits: u32, value: u64) {
        debug_assert!(bits <= 56);
        if bits > 32 {
            self.write_short(bits - 32, value >> 32);
            self.write_short(32, value);
        } else {
            self.write_short(bits, value);
        }
    }

    /// The same for at most 32 bits.
    #[inline(always)]
    fn write_short(&mut self, bits: u32, value: u64) {
        let mask = (1u64 << bits) - 1;
        self.cache = (self.cache << bits) | (value & mask);
        self.count += bits;
        if self.count >= 32 {
            self.count -= 32;
            let whole = (self.cache >> self.count) as u32;
            self.bytes.extend_from_slice(&whole.to_be_bytes());
        }
    }

    pub(crate) fn write_signed(&mut self, bits: u32, value: i64) {
        self.write(bits, value as u64);
    }

    /// Writes `zeros` zero bits and a one bit.
    pub(crate) fn write_unary(&mut self, mut zeros: u32) {
        while zeros >= 56 {
            self.write(56, 0);
            zeros -= 56;
        }
        self.write(zeros + 1, 1);
    }

    /// Fills the last byte up with zero bits.
    pub(crate) fn align(&mut self) {
        self.write((32 - self.count) % 8, 0);
    }

    /// Moves all bits out of the cache.
    fn flush(&mut self) {
        debug_assert_eq!(self.count % 8, 0);
        while self.count > 0 {
            self.count -= 8;
            self.bytes.push((self.cache >> self.count) as u8);
        }
    }

    /// Everything written so far. Call it at a byte boundary.
    pub(crate) fn bytes(&mut self) -> &[u8] {
        self.flush();
        &self.bytes
    }

    /// The same, when nothing more is to follow.
    pub(crate) fn into_bytes(mut self) -> Vec<u8> {
        self.flush();
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_fields_read_back() {
        let mut w = BitWriter::default();
        for i in 0..2000u64 {
            let bits = (i * 7 % 57) as u32;
            w.write(bits, i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            w.write_unary((i * 13 % 200) as u32);
            w.write_signed(9, -(i as i64 % 256));
        }
        w.align();
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        for i in 0..2000u64 {
            let bits = (i * 7 % 57) as u32;
            let expected = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) & ((1 << bits) - 1);
            assert_eq!(r.read(bits).unwrap(), expected);
            assert_eq!(r.read_unary().unwrap(), (i * 13 % 200) as u32);
            assert_eq!(r.read_signed(9).unwrap(), -(i as i64 % 256));
        }
        assert!(r.align());
        assert_eq!(r.byte_position(), bytes.len());
        assert!(matches!(r.read(1), Err(Error::UnexpectedEnd)));
        assert!(matches!(r.read_unary(), Err(Error::UnexpectedEnd)));
    }
}
