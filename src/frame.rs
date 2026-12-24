//! Frame headers and the decoding of a single frame.

use crate::bits::BitReader;
use crate::crc::{crc16, crc8};
use crate::error::{Error, Result};
use crate::metadata::StreamInfo;

/// Longest possible frame header: 4 fixed bytes, 7 for the position, 2 for the
/// block size, 2 for the sample rate and 1 for the checksum.
pub(crate) const MAX_HEADER_LEN: usize = 16;

/// Sample rates with a code of their own, starting at code 1.
pub(crate) const SAMPLE_RATES: [u32; 11] =
    [88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000];

/// Bit depths by their code, 0 where the code has no fixed meaning.
pub(crate) const BIT_DEPTHS: [u32; 8] = [0, 8, 12, 0, 16, 20, 24, 32];

/// How the stored channels relate to the real ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChannelMode {
    Independent,
    /// Left, and left minus right.
    LeftSide,
    /// Left minus right, and right.
    SideRight,
    /// The average, and left minus right.
    MidSide,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FrameHeader {
    pub(crate) block_size: u32,
    pub(crate) sample_rate: u32,
    pub(crate) channels: u32,
    pub(crate) mode: ChannelMode,
    pub(crate) bits_per_sample: u32,
    /// Whether the stream is marked as having blocks of different sizes.
    pub(crate) variable: bool,
    /// Number of the frame, or of its first sample if `variable` is set.
    pub(crate) coded_number: u64,
    /// Size of the header in bytes.
    len: usize,
}

impl FrameHeader {
    /// Reads a header. `info` supplies what the header leaves open; without
    /// it, such headers are errors.
    pub(crate) fn parse(data: &[u8], info: Option<&StreamInfo>) -> Result<Self> {
        let mut r = BitReader::new(data);
        if r.read(15)? != 0b111_1111_1111_1100 {
            return Err(Error::Invalid("no frame at the expected position"));
        }
        let variable = r.read(1)? == 1;
        let size_code = r.read(4)? as u32;
        let rate_code = r.read(4)? as usize;
        let channel_code = r.read(4)? as u32;
        let depth_code = r.read(3)? as usize;
        if r.read(1)? != 0 {
            return Err(Error::Invalid("reserved bit set in a frame header"));
        }
        let coded_number = read_coded_number(&mut r)?;
        let block_size = match size_code {
            0 => return Err(Error::Invalid("reserved block size")),
            1 => 192,
            2..=5 => 144 << size_code,
            6 => r.read(8)? as u32 + 1,
            7 => r.read(16)? as u32 + 1,
            _ => 1 << size_code,
        };
        if block_size > 65535 {
            return Err(Error::Invalid("block size of 65536"));
        }
        let missing = Error::Invalid("frame header relies on missing STREAMINFO");
        let sample_rate = match (rate_code, info) {
            (0, Some(info)) => info.sample_rate,
            (0, None) => return Err(missing),
            (1..=11, _) => SAMPLE_RATES[rate_code - 1],
            (12, _) => r.read(8)? as u32 * 1000,
            (13, _) => r.read(16)? as u32,
            (14, _) => r.read(16)? as u32 * 10,
            _ => return Err(Error::Invalid("forbidden sample rate code")),
        };
        let (channels, mode) = match channel_code {
            0..=7 => (channel_code + 1, ChannelMode::Independent),
            8 => (2, ChannelMode::LeftSide),
            9 => (2, ChannelMode::SideRight),
            10 => (2, ChannelMode::MidSide),
            _ => return Err(Error::Invalid("reserved channel layout")),
        };
        let bits_per_sample = match (depth_code, info) {
            (0, Some(info)) => info.bits_per_sample,
            (0, None) => return Err(missing),
            (3, _) => return Err(Error::Invalid("reserved bit depth")),
            _ => BIT_DEPTHS[depth_code],
        };
        let checked = r.byte_position();
        if r.read(8)? != u64::from(crc8(&data[..checked])) {
            return Err(Error::Invalid("wrong checksum of a frame header"));
        }
        Ok(FrameHeader {
            block_size,
            sample_rate,
            channels,
            mode,
            bits_per_sample,
            variable,
            coded_number,
            len: checked + 1,
        })
    }
}

/// Reads a number of up to 36 bits, stored like a character in UTF-8.
fn read_coded_number(r: &mut BitReader) -> Result<u64> {
    let bad = Error::Invalid("malformed position in a frame header");
    let first = r.read(8)? as u8;
    let extra = match first.leading_ones() {
        0 => return Ok(first.into()),
        n @ 2..=7 => n - 1,
        _ => return Err(bad),
    };
    let mut value = u64::from(first) & ((1 << (6 - extra)) - 1);
    for _ in 0..extra {
        if r.read(2)? != 0b10 {
            return Err(bad);
        }
        value = value << 6 | r.read(6)?;
    }
    Ok(value)
}

/// Decoded audio of one frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Frame {
    pub(crate) first_sample: u64,
    pub(crate) sample_rate: u32,
    pub(crate) bits_per_sample: u32,
    pub(crate) channels: Vec<Vec<i32>>,
}

impl Frame {
    /// Position of the first sample in the stream, counted per channel.
    pub fn first_sample(&self) -> u64 {
        self.first_sample
    }

    /// Number of samples in each channel.
    pub fn len(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Whether the frame holds no samples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Samples per second.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Bit depth of the samples.
    pub fn bits_per_sample(&self) -> u32 {
        self.bits_per_sample
    }

    /// The samples of all channels, each as a list of its own. They are signed
    /// and use the lowest [`bits_per_sample`](Self::bits_per_sample) bits.
    pub fn channels(&self) -> &[Vec<i32>] {
        &self.channels
    }

    /// Appends the samples to `out` with the channels interleaved.
    pub fn append_interleaved(&self, out: &mut Vec<i32>) {
        self.append_with(out, |s| s);
    }

    /// Appends the samples to `out` with the channels interleaved, as numbers
    /// from -1 up to but not including 1.
    pub fn append_interleaved_f32(&self, out: &mut Vec<f32>) {
        let scale = 1.0 / (1u64 << (self.bits_per_sample.max(1) - 1)) as f32;
        // Rounding of 32-bit samples may give exactly 1.
        self.append_with(out, |s| (s as f32 * scale).min(1.0 - f32::EPSILON / 2.0));
    }

    fn append_with<T: Clone + Default>(&self, out: &mut Vec<T>, convert: impl Fn(i32) -> T) {
        let old = out.len();
        out.resize(old + self.len() * self.channels.len(), T::default());
        for (c, samples) in self.channels.iter().enumerate() {
            let slots = out[old..].iter_mut().skip(c).step_by(self.channels.len());
            for (slot, &s) in slots.zip(samples) {
                *slot = convert(s);
            }
        }
    }
}

/// Decodes one frame at the start of `data` into `frame`, whose memory is
/// reused. `wide` is scratch space. The caller sets `first_sample`. Returns the size of the frame in bytes.
pub(crate) fn decode_frame(
    data: &[u8],
    header: &FrameHeader,
    frame: &mut Frame,
    wide: &mut Vec<i64>,
) -> Result<usize> {
    let block_size = header.block_size as usize;
    frame.sample_rate = header.sample_rate;
    frame.bits_per_sample = header.bits_per_sample;
    frame.channels.resize_with(header.channels as usize, Vec::new);
    for channel in &mut frame.channels {
        channel.resize(block_size, 0);
    }

    let bits = header.bits_per_sample;
    let body = data.get(header.len..).ok_or(Error::UnexpectedEnd)?;
    let mut r = BitReader::new(body);
    // Only one of the two stereo channels holds a difference. It needs one
    // more bit, which no longer fits in an i32 when the audio has 32 bits.
    let side = match header.mode {
        ChannelMode::Independent => None,
        ChannelMode::SideRight => Some(0),
        ChannelMode::LeftSide | ChannelMode::MidSide => Some(1),
    };
    for (i, channel) in frame.channels.iter_mut().enumerate() {
        if side != Some(i) {
            decode_subframe(&mut r, bits, channel)?;
        } else if bits < 32 {
            decode_subframe(&mut r, bits + 1, channel)?;
        } else {
            wide.resize(block_size, 0);
            decode_subframe(&mut r, bits + 1, wide)?;
        }
    }
    if !r.align() {
        return Err(Error::Invalid("frame padding is not zero"));
    }
    let end = header.len + r.byte_position();
    let stored = data.get(end..end + 2).ok_or(Error::UnexpectedEnd)?;
    if crc16(&data[..end]).to_be_bytes() != stored {
        return Err(Error::Invalid("wrong checksum of a frame"));
    }

    if let [first, second] = &mut frame.channels[..] {
        if side.is_some() && bits == 32 {
            let coded = if side == Some(0) { &mut *second } else { &mut *first };
            // Put the coded channel in `second`'s place while working.
            let coded = std::mem::take(coded);
            restore_wide_stereo(header.mode, &coded, wide, first, second);
        } else {
            restore_stereo(header.mode, first, second);
        }
    }
    let unused = 32 - bits;
    let fits = |s: &i32| s << unused >> unused == *s;
    // Without an early exit this compiles to vector instructions.
    if !frame.channels.iter().all(|c| c.iter().fold(true, |ok, s| ok & fits(s))) {
        return Err(Error::Invalid("sample exceeds the bit depth"));
    }
    Ok(end + 2)
}

/// Turns the stored pair of channels into left and right. The true results fit
/// in 32 bits, so sums that wrap on the way still come out right.
fn restore_stereo(mode: ChannelMode, first: &mut [i32], second: &mut [i32]) {
    let pairs = first.iter_mut().zip(second);
    match mode {
        ChannelMode::Independent => {}
        ChannelMode::LeftSide => pairs.for_each(|(l, s)| *s = l.wrapping_sub(*s)),
        ChannelMode::SideRight => pairs.for_each(|(s, r)| *s = s.wrapping_add(*r)),
        ChannelMode::MidSide => pairs.for_each(|(m, s)| {
            // `m` lost its lowest bit, which equals that of `s`. The rounding
            // of the shift makes up for it.
            let right = m.wrapping_sub(*s >> 1);
            *m = right.wrapping_add(*s);
            *s = right;
        }),
    }
}

/// The same for 32-bit audio, where the difference has 33 bits.
fn restore_wide_stereo(
    mode: ChannelMode,
    coded: &[i32],
    side: &[i64],
    left: &mut Vec<i32>,
    right: &mut Vec<i32>,
) {
    left.resize(coded.len(), 0);
    right.resize(coded.len(), 0);
    let outputs = left.iter_mut().zip(right);
    for ((l, r), (&c, &s)) in outputs.zip(coded.iter().zip(side)) {
        let c = i64::from(c);
        (*l, *r) = match mode {
            ChannelMode::LeftSide => (c as i32, (c - s) as i32),
            ChannelMode::SideRight => ((c + s) as i32, c as i32),
            _ => {
                let right = c - (s >> 1);
                ((right + s) as i32, right as i32)
            }
        };
    }
}

/// A type that can hold the samples of a subframe.
trait Sample: Copy {
    fn from_i64(value: i64) -> Self;
    fn from_i32(value: i32) -> Self;
    fn to_i64(self) -> i64;
    /// The lowest 32 bits.
    fn low(self) -> i32;
    fn wrapping_add(self, other: Self) -> Self;
    fn wrapping_mul(self, factor: i32) -> Self;
    fn shl(self, bits: u32) -> Self;
}

macro_rules! impl_sample {
    ($t:ty) => {
        impl Sample for $t {
            #[inline(always)]
            fn from_i64(value: i64) -> Self {
                value as $t
            }
            #[inline(always)]
            fn from_i32(value: i32) -> Self {
                value as $t
            }
            #[inline(always)]
            fn to_i64(self) -> i64 {
                self as i64
            }
            #[inline(always)]
            fn low(self) -> i32 {
                self as i32
            }
            #[inline(always)]
            fn wrapping_add(self, other: Self) -> Self {
                self.wrapping_add(other)
            }
            #[inline(always)]
            fn wrapping_mul(self, factor: i32) -> Self {
                self.wrapping_mul(factor as $t)
            }
            #[inline(always)]
            fn shl(self, bits: u32) -> Self {
                self << bits
            }
        }
    };
}
impl_sample!(i32);
impl_sample!(i64);

fn decode_subframe<S: Sample>(r: &mut BitReader, bits: u32, out: &mut [S]) -> Result<()> {
    if r.read(1)? != 0 {
        return Err(Error::Invalid("subframe does not start with a zero bit"));
    }
    let kind = r.read(6)? as u32;
    let wasted = if r.read(1)? == 1 { r.read_unary()?.saturating_add(1) } else { 0 };
    if wasted >= bits {
        return Err(Error::Invalid("too many wasted bits"));
    }
    let bits = bits - wasted;
    match kind {
        0 => out.fill(S::from_i64(r.read_signed(bits)?)),
        1 => read_samples(r, bits, out)?,
        8..=12 => {
            let order = kind as usize - 8;
            read_warm_up(r, bits, order, out)?;
            read_residual(r, order, out)?;
            restore_fixed(order, out);
        }
        32..=63 => {
            let order = kind as usize - 31;
            read_warm_up(r, bits, order, out)?;
            let precision = r.read(4)? as u32 + 1;
            if precision == 16 {
                return Err(Error::Invalid("forbidden coefficient precision"));
            }
            let shift = r.read_signed(5)?;
            let Ok(shift) = u32::try_from(shift) else {
                return Err(Error::Invalid("negative predictor shift"));
            };
            let mut coefs = [0; 32];
            for c in &mut coefs[..order] {
                *c = r.read_signed(precision)? as i32;
            }
            read_residual(r, order, out)?;
            restore_lpc(&coefs[..order], shift, bits, out);
        }
        _ => return Err(Error::Invalid("reserved subframe type")),
    }
    if wasted > 0 {
        out.iter_mut().for_each(|s| *s = s.shl(wasted));
    }
    Ok(())
}

fn read_samples<S: Sample>(r: &mut BitReader, bits: u32, out: &mut [S]) -> Result<()> {
    for s in out {
        *s = S::from_i64(r.read_signed(bits)?);
    }
    Ok(())
}

fn read_warm_up<S: Sample>(
    r: &mut BitReader,
    bits: u32,
    order: usize,
    out: &mut [S],
) -> Result<()> {
    let start = out.get_mut(..order).ok_or(Error::Invalid("predictor longer than the block"))?;
    read_samples(r, bits, start)
}

/// Reads the residual into `out`, leaving the first `order` samples alone.
fn read_residual<S: Sample>(r: &mut BitReader, order: usize, out: &mut [S]) -> Result<()> {
    let parameter_bits = match r.read(2)? {
        0 => 4,
        1 => 5,
        _ => return Err(Error::Invalid("reserved residual coding method")),
    };
    let escape = (1 << parameter_bits) - 1;
    let partition_order = r.read(4)? as u32;
    let partition_len = out.len() >> partition_order;
    if partition_len << partition_order != out.len() || partition_len < order {
        return Err(Error::Invalid("block cannot be split into the given partitions"));
    }
    let mut buffer = [0i32; 256];
    let mut start = order;
    for partition in 1..=1usize << partition_order {
        let end = partition * partition_len;
        let parameter = r.read(parameter_bits)? as u32;
        let raw_bits = if parameter == escape { Some(r.read(5)? as u32) } else { None };
        for chunk in out[start..end].chunks_mut(buffer.len()) {
            let residual = &mut buffer[..chunk.len()];
            match raw_bits {
                Some(bits) => read_samples(r, bits, residual)?,
                None => r.read_rice(parameter, residual)?,
            }
            for (s, &e) in chunk.iter_mut().zip(&*residual) {
                *s = S::from_i32(e);
            }
        }
        start = end;
    }
    Ok(())
}

/// Undoes a fixed predictor. There are only whole-number factors, so wrapping
/// sums give the right result whenever that result fits.
fn restore_fixed<S: Sample>(order: usize, out: &mut [S]) {
    match order {
        1 => restore_fixed_with([1], out),
        2 => restore_fixed_with([-1, 2], out),
        3 => restore_fixed_with([1, -3, 3], out),
        4 => restore_fixed_with([-1, 4, -6, 4], out),
        _ => {}
    }
}

/// `factors` start with the one for the oldest sample.
fn restore_fixed_with<S: Sample, const N: usize>(factors: [i32; N], out: &mut [S]) {
    let mut history = [S::from_i32(0); N];
    history.copy_from_slice(&out[..N]);
    for s in &mut out[N..] {
        let mut sum = *s;
        for (h, f) in history.iter().zip(factors) {
            sum = sum.wrapping_add(h.wrapping_mul(f));
        }
        *s = sum;
        history.copy_within(1.., 0);
        history[N - 1] = sum;
    }
}

fn restore_lpc<S: Sample>(coefs: &[i32], shift: u32, bits: u32, out: &mut [S]) {
    // Each sum of products is below 2^(bits - 1) times this.
    let gain: u64 = coefs.iter().map(|c| u64::from(c.unsigned_abs())).sum();
    let narrow = bits <= 32 && gain << (bits - 1) <= i32::MAX as u64;
    // Newest sample first in the stream, but last in memory.
    let mut factors = [0; 32];
    for (f, c) in factors.iter_mut().zip(coefs.iter().rev()) {
        *f = *c;
    }
    // Common sizes get loops of their own, which the compiler can unroll.
    macro_rules! by_order {
        ($($n:literal)*) => {
            match coefs.len() {
                $($n => restore_lpc_with::<S, $n>(factors.first_chunk().unwrap_or(&[0; $n]), shift, narrow, out),)*
                _ => {}
            }
        };
    }
    by_order!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32);
}

fn restore_lpc_with<S: Sample, const N: usize>(
    factors: &[i32; N],
    shift: u32,
    narrow: bool,
    out: &mut [S],
) {
    for i in N..out.len() {
        let (before, rest) = out.split_at_mut(i);
        let Some(history) = before.last_chunk::<N>() else { return };
        let prediction = if narrow {
            let mut sum = 0i32;
            for (h, f) in history.iter().zip(factors) {
                sum = sum.wrapping_add(h.low().wrapping_mul(*f));
            }
            S::from_i32(sum >> shift)
        } else {
            let mut sum = 0i64;
            for (h, f) in history.iter().zip(factors) {
                sum = sum.wrapping_add(h.to_i64().wrapping_mul(i64::from(*f)));
            }
            S::from_i64(sum >> shift)
        };
        rest[0] = rest[0].wrapping_add(prediction);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coded_numbers() {
        let read = |bytes: &[u8]| read_coded_number(&mut BitReader::new(bytes));
        assert_eq!(read(&[0x7F]).unwrap(), 0x7F);
        assert_eq!(read("é".as_bytes()).unwrap(), 'é' as u64);
        assert_eq!(read("€".as_bytes()).unwrap(), '€' as u64);
        assert_eq!(read(&[0xFE, 0xBF, 0xBF, 0xBF, 0xBF, 0xBF, 0xBF]).unwrap(), (1 << 36) - 1);
        assert!(read(&[0xFF]).is_err());
        assert!(read(&[0x80]).is_err());
        assert!(read(&[0xC3, 0x29]).is_err());
    }

    #[test]
    fn stereo_modes_at_the_limits() {
        for (l, r) in [(32767, -32768), (-32768, 32767), (-1, 0), (0, -1), (5, 2), (-5, -2)] {
            let (mid, side) = ((l + r) >> 1, l - r);
            for (mode, a, b) in [
                (ChannelMode::LeftSide, l, side),
                (ChannelMode::SideRight, side, r),
                (ChannelMode::MidSide, mid, side),
            ] {
                let (mut a, mut b) = ([a], [b]);
                restore_stereo(mode, &mut a, &mut b);
                assert_eq!((a[0], b[0]), (l, r), "{mode:?}");
            }
        }
        for (l, r) in [(i32::MAX, i32::MIN), (i32::MIN, i32::MAX), (-1, 0), (7, -4)] {
            let (wl, wr) = (i64::from(l), i64::from(r));
            let side = [wl - wr];
            for (mode, coded) in [
                (ChannelMode::LeftSide, l),
                (ChannelMode::SideRight, r),
                (ChannelMode::MidSide, ((wl + wr) >> 1) as i32),
            ] {
                let (mut a, mut b) = (Vec::new(), Vec::new());
                restore_wide_stereo(mode, &[coded], &side, &mut a, &mut b);
                assert_eq!((a[0], b[0]), (l, r), "{mode:?}");
            }
        }
    }
}
