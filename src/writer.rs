//! Encoding of a whole FLAC stream.

use std::borrow::Cow;
use std::io::{Cursor, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::bits::BitWriter;
use crate::crc::{crc16, crc8};
use crate::error::{Error, Result};
use crate::frame::{ChannelMode, BIT_DEPTHS, SAMPLE_RATES};
use crate::lpc::{tukey_window, MAX_ORDER};
use crate::md5::Md5;
use crate::metadata::{write_blocks, Metadata, SeekPoint, StreamInfo, MAX_BLOCK_LEN};
use crate::subframe::{Effort, FixedOrder, Subframe};

/// Kind of audio to encode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioFormat {
    /// Samples per second, 1 to 1048575.
    pub sample_rate: u32,
    /// Number of channels, 1 to 8.
    pub channels: u32,
    /// Bit depth, 4 to 32.
    pub bits_per_sample: u32,
}

/// How hard to try to make the output small. The audio is the same in any case.
///
/// The presets stay within the part of the format that every player
/// should support, the "streamable subset", as long as the sample rate and the
/// bit depth are common ones.
///
/// More settings may be added, so start from a preset and change what you need:
///
/// ```
/// # use flac_tracer::EncoderOptions;
/// let mut options = EncoderOptions::SMALLEST;
/// options.block_size = 2048;
/// ```
///
/// The same settings can give different files in another version of this crate,
/// though always with the same audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncoderOptions {
    /// Samples per channel in each frame, 16 to 65535. The subset allows up to
    /// 4608 for sample rates up to 48 kHz, and 16384 above.
    pub block_size: u32,
    /// Largest number of coefficients in a linear predictor, 0 to 32. With 0
    /// only fixed predictors are used. The subset allows up to 12 for sample
    /// rates up to 48 kHz.
    pub max_lpc_order: u32,
    /// Limits the parts a block is split into to two to the power of this, 0 to
    /// 15. The subset allows up to 8.
    pub max_partition_order: u32,
    /// Try several predictors for each block instead of one.
    pub exhaustive: bool,
    /// Use blocks of different sizes, to suit the sound. `block_size` is then
    /// the largest, and the smallest is an eighth of it. This takes much more
    /// time. The audio of 16 large blocks is collected before it is written, so
    /// this is not for live streams. Below a `block_size` of 128 it does nothing.
    pub variable_blocks: bool,
    /// Write a seek table with this many entries of 18 bytes, spread evenly.
    /// Some players need one to jump to a position. The `flac` program writes
    /// one for every ten seconds. The presets have 0, which means no table.
    ///
    /// Only [`FlacWriter::finish`] and [`encode`] can fill the table.
    pub seek_points: u32,
}

impl EncoderOptions {
    /// Quick, for somewhat larger files.
    pub const FAST: Self = EncoderOptions {
        block_size: 4096,
        max_lpc_order: 0,
        max_partition_order: 4,
        exhaustive: false,
        variable_blocks: false,
        seek_points: 0,
    };
    /// A good balance. This is the default.
    pub const BALANCED: Self = EncoderOptions {
        block_size: 4096,
        max_lpc_order: 8,
        max_partition_order: 6,
        exhaustive: false,
        variable_blocks: false,
        seek_points: 0,
    };
    /// Slow, for small files.
    pub const SMALLEST: Self = EncoderOptions {
        block_size: 4096,
        max_lpc_order: 12,
        max_partition_order: 8,
        exhaustive: true,
        variable_blocks: false,
        seek_points: 0,
    };
    /// Very slow, for the smallest files. The size of the blocks varies.
    pub const EXTREME: Self = EncoderOptions {
        block_size: 4608,
        max_lpc_order: 12,
        max_partition_order: 8,
        exhaustive: true,
        variable_blocks: true,
        seek_points: 0,
    };

    /// Makes the most of sample rates above 48 kHz, where the subset allows
    /// more: the blocks and the predictors get twice as long. This makes files
    /// smaller for little time. With lower rates nothing changes.
    ///
    /// ```
    /// # use flac_tracer::EncoderOptions;
    /// let options = EncoderOptions::SMALLEST.for_sample_rate(96000);
    /// assert_eq!((options.block_size, options.max_lpc_order), (8192, 24));
    /// ```
    pub fn for_sample_rate(self, sample_rate: u32) -> Self {
        if sample_rate <= 48000 {
            return self;
        }
        EncoderOptions {
            // Settings that are beyond these limits already stay as they are.
            block_size: self.block_size.max(self.block_size.saturating_mul(2).min(16384)),
            max_lpc_order: self.max_lpc_order.max(self.max_lpc_order.saturating_mul(2).min(32)),
            ..self
        }
    }
}

impl Default for EncoderOptions {
    fn default() -> Self {
        Self::BALANCED
    }
}

/// Encodes audio to a FLAC stream.
///
/// ```
/// # fn main() -> flac_tracer::Result<()> {
/// use flac_tracer::{AudioFormat, EncoderOptions, FlacWriter};
///
/// let format = AudioFormat { sample_rate: 48000, channels: 1, bits_per_sample: 24 };
/// let file = std::io::Cursor::new(Vec::new()); // or a `File`
/// let mut writer = FlacWriter::new(file, format, EncoderOptions::default(), &[])?;
/// writer.write_interleaved(&[100, 200, 300])?;
/// writer.write_interleaved(&[400, 500])?;
/// writer.finish()?;
/// # Ok(())
/// # }
/// ```
///
/// Each frame is written in one piece, so the output needs no `BufWriter`.
/// After an error the output is incomplete and the writer should be dropped.
pub struct FlacWriter<W> {
    output: W,
    /// Number of bytes written so far.
    written: u64,
    /// Number of bytes before the first frame.
    header_len: u64,
    info: StreamInfo,
    /// Samples waiting to be encoded, for each channel of each block. All blocks
    /// are encoded together once the last one is complete.
    blocks: Vec<Vec<Vec<i32>>>,
    /// Number of blocks that are complete. The next one is being filled.
    full: usize,
    threads: usize,
    frame_number: u64,
    samples: u64,
    /// Samples per channel in one entry of `blocks`. This is one block of the
    /// stream, or more if their size is variable.
    capacity: usize,
    effort: Effort,
    exhaustive: bool,
    splitter: Option<Splitter>,
    md5: Md5,
    seek_points: SeekPoints,
    /// The length that is in the header already.
    announced: Option<u64>,
}

/// Remembers where frames are, for a seek table.
struct SeekPoints {
    /// Number of entries in the table.
    wanted: usize,
    /// Every so many frames are in the list.
    step: u64,
    list: Vec<SeekPoint>,
}

impl SeekPoints {
    const PLACEHOLDER: SeekPoint = SeekPoint { sample: u64::MAX, offset: 0, samples: 0 };

    fn push(&mut self, frame_number: u64, point: SeekPoint) {
        if self.wanted == 0 || frame_number % self.step != 0 {
            return;
        }
        // More are kept than wanted, because the length is not known yet.
        if self.list.len() >= (8 * self.wanted).max(1024) {
            let mut index = 0;
            self.list.retain(|_| {
                index += 1;
                index % 2 == 1
            });
            self.step *= 2;
            if frame_number % self.step != 0 {
                return;
            }
        }
        self.list.push(point);
    }

    /// The table for audio of this length, filled up with placeholders.
    fn table(&self, total: u64) -> Metadata {
        let wanted = self.wanted as u64;
        let mut table: Vec<SeekPoint> = Vec::with_capacity(self.wanted);
        for i in 0..wanted {
            let target = (u128::from(total) * u128::from(i) / u128::from(wanted)) as u64;
            let index = self.list.partition_point(|p| p.sample <= target);
            table.extend(index.checked_sub(1).map(|i| self.list[i]));
        }
        table.dedup();
        table.resize(self.wanted, Self::PLACEHOLDER);
        Metadata::SeekTable(table)
    }
}

impl<W: Write> FlacWriter<W> {
    /// Checks the settings and writes the metadata, which can be empty. A block
    /// of [`Metadata::Padding`] with 8192 bytes or so leaves room to change tags
    /// later with [`edit_metadata`](crate::edit_metadata).
    pub fn new(
        output: W,
        format: AudioFormat,
        options: EncoderOptions,
        metadata: &[Metadata],
    ) -> Result<Self> {
        Self::start(output, format, options, metadata, None)
    }

    /// Does the same as [`new`](Self::new), but writes the length of the audio
    /// right away, for an output that cannot seek. `samples` counts those of one
    /// channel. [`finish_without_seeking`](Self::finish_without_seeking) then
    /// fails if there were more or fewer.
    pub fn with_length(
        output: W,
        format: AudioFormat,
        options: EncoderOptions,
        metadata: &[Metadata],
        samples: u64,
    ) -> Result<Self> {
        Self::start(output, format, options, metadata, Some(samples))
    }

    fn start(
        mut output: W,
        format: AudioFormat,
        options: EncoderOptions,
        metadata: &[Metadata],
        announced: Option<u64>,
    ) -> Result<Self> {
        let AudioFormat { sample_rate, channels, bits_per_sample } = format;
        if !(1..1 << 20).contains(&sample_rate) {
            return Err(Error::Unsupported("sample rate"));
        }
        if !(1..=8).contains(&channels) {
            return Err(Error::Unsupported("number of channels"));
        }
        if !(4..=32).contains(&bits_per_sample) {
            return Err(Error::Unsupported("bit depth"));
        }
        if !(16..=65535).contains(&options.block_size) {
            return Err(Error::Unsupported("block size"));
        }
        if options.max_lpc_order > MAX_ORDER as u32 {
            return Err(Error::Unsupported("order of the linear predictor"));
        }
        if options.max_partition_order > 15 {
            return Err(Error::Unsupported("partition order"));
        }
        let splitter = options.variable_blocks.then(|| Splitter::new(&options)).flatten();
        let info = StreamInfo {
            // If the sizes vary, these are only bounds.
            min_block_size: splitter.as_ref().map_or(options.block_size, |s| s.step as u32) as u16,
            max_block_size: options.block_size as u16,
            sample_rate,
            channels,
            bits_per_sample,
            total_samples: announced,
            ..Default::default()
        };
        let seek_points =
            SeekPoints { wanted: options.seek_points as usize, step: 1, list: Vec::new() };
        let mut header = Vec::new();
        if seek_points.wanted == 0 {
            write_blocks(&mut header, &info, metadata)?;
        } else if seek_points.wanted > MAX_SEEK_POINTS {
            return Err(Error::Unsupported("number of seek points"));
        } else {
            // It comes first, where `finish` will find it.
            let all: Vec<_> =
                std::iter::once(seek_points.table(0)).chain(metadata.iter().cloned()).collect();
            write_blocks(&mut header, &info, &all)?;
        }
        output.write_all(&header)?;
        let effort = Effort {
            max_lpc_order: options.max_lpc_order as usize,
            max_partition_order: options.max_partition_order,
            windows: windows(options.block_size as usize, options.exhaustive),
            mode_tolerance: MODE_TOLERANCE,
        };
        Ok(FlacWriter {
            output,
            written: header.len() as u64,
            info,
            blocks: vec![vec![Vec::new(); channels as usize]],
            full: 0,
            threads: 1,
            frame_number: 0,
            samples: 0,
            effort,
            exhaustive: options.exhaustive,
            capacity: splitter
                .as_ref()
                .map_or(options.block_size as usize, |s| s.step * Splitter::STEPS),
            splitter,
            md5: Md5::new(),
            header_len: header.len() as u64,
            seek_points,
            announced,
        })
    }

    /// Encodes with this many threads instead of one. The output stays the same.
    ///
    /// Several blocks are then collected before they are written together, so
    /// this is not for live streams. `std::thread::available_parallelism` tells
    /// how many threads make sense.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        // Enough blocks for each thread to make up for starting it.
        let each = if self.splitter.is_some() { 2 } else { 8 };
        let blocks = if self.threads == 1 { 1 } else { self.threads.saturating_mul(each) };
        let channels = self.info.channels as usize;
        self.blocks.resize_with(blocks.max(self.full + 1), || vec![Vec::new(); channels]);
        self
    }

    /// Encodes samples that alternate between the channels. The length has to
    /// be a multiple of the number of channels.
    pub fn write_interleaved(&mut self, samples: &[i32]) -> Result<()> {
        let channels = self.info.channels as usize;
        if samples.len() % channels != 0 {
            return Err(Error::Unsupported("samples for only some of the channels"));
        }
        self.check_range(samples)?;
        let mut rest = samples;
        while !rest.is_empty() {
            let (now, later) = rest.split_at(rest.len().min(self.room() * channels));
            for (c, block) in self.blocks[self.full].iter_mut().enumerate() {
                block.extend(now.iter().skip(c).step_by(channels));
            }
            self.finish_full_block()?;
            rest = later;
        }
        Ok(())
    }

    /// Encodes samples that are given for each channel on its own, for example
    /// those from [`Frame::channels`](crate::Frame::channels).
    pub fn write_channels(&mut self, channels: &[impl AsRef<[i32]>]) -> Result<()> {
        let len = channels.first().map_or(0, |c| c.as_ref().len());
        if channels.len() != self.info.channels as usize
            || channels.iter().any(|c| c.as_ref().len() != len)
        {
            return Err(Error::Unsupported("samples for only some of the channels"));
        }
        for channel in channels {
            self.check_range(channel.as_ref())?;
        }
        let mut start = 0;
        while start < len {
            let end = len.min(start + self.room());
            for (block, channel) in self.blocks[self.full].iter_mut().zip(channels) {
                block.extend(&channel.as_ref()[start..end]);
            }
            self.finish_full_block()?;
            start = end;
        }
        Ok(())
    }

    /// Writes what is left, for an output that cannot seek. The length of the
    /// audio and its checksum are then missing from the stream, unless the
    /// length was given to [`with_length`](Self::with_length). Use
    /// [`finish`](Self::finish) wherever possible.
    pub fn finish_without_seeking(mut self) -> Result<W> {
        self.write_last_block()?;
        if self.announced.is_some_and(|n| n != self.samples) {
            return Err(Error::Unsupported("audio that is not as long as announced"));
        }
        Ok(self.output)
    }

    fn check_range(&self, samples: &[i32]) -> Result<()> {
        let unused = 32 - self.info.bits_per_sample;
        if samples.iter().any(|s| s << unused >> unused != *s) {
            return Err(Error::Unsupported("sample exceeds the bit depth"));
        }
        Ok(())
    }

    /// Number of samples per channel that still fit in the current block.
    fn room(&self) -> usize {
        self.capacity - self.blocks[self.full][0].len()
    }

    fn finish_full_block(&mut self) -> Result<()> {
        if self.room() == 0 {
            self.full += 1;
            if self.full == self.blocks.len() {
                self.write_full_blocks()?;
            }
        }
        Ok(())
    }

    fn write_last_block(&mut self) -> Result<()> {
        let mut last = std::mem::take(&mut self.blocks[self.full]);
        self.write_full_blocks()?;
        let len = last[0].len();
        if len > 0 {
            if self.splitter.is_none() {
                self.effort.windows = windows(len, self.exhaustive);
            }
            std::mem::swap(&mut self.blocks[0], &mut last);
            self.full = 1;
            self.write_full_blocks()?;
        }
        self.output.flush()?;
        Ok(())
    }

    /// Encodes the first `full` blocks and empties them.
    fn write_full_blocks(&mut self) -> Result<()> {
        let blocks = &self.blocks[..self.full];
        if self.frame_number + blocks.len() as u64 > 1 << 31 {
            return Err(Error::Unsupported("more than 2^31 frames"));
        }
        let (info, effort, md5) = (&self.info, &self.effort, &mut self.md5);
        let (first_frame, first_sample) = (self.frame_number, self.samples);
        let (capacity, splitter) = (self.capacity as u64, &self.splitter);
        let encode = |i: usize| match splitter {
            None => {
                let frame = encode_frame(&blocks[i], first_frame + i as u64, info, effort);
                vec![(frame, blocks[i][0].len())]
            }
            Some(s) => s.encode(&blocks[i], first_sample + i as u64 * capacity, info),
        };
        let update_md5 = || blocks.iter().for_each(|b| md5.update_samples(b, info.bits_per_sample));
        let frames = in_parallel(self.threads, blocks.len(), encode, update_md5);

        for (frames, block) in frames.iter().zip(&mut self.blocks) {
            let mut sample = self.samples;
            for (frame, len) in frames {
                let offset = self.written - self.header_len;
                let point = SeekPoint { sample, offset, samples: *len as u16 };
                self.seek_points.push(self.frame_number, point);
                sample += *len as u64;
                self.output.write_all(frame)?;
                let size = frame.len() as u32;
                let info = &mut self.info;
                info.max_frame_size = info.max_frame_size.max(size);
                info.min_frame_size =
                    if self.frame_number == 0 { size } else { info.min_frame_size.min(size) };
                self.written += u64::from(size);
                self.frame_number += 1;
            }
            self.samples += block[0].len() as u64;
            block.iter_mut().for_each(Vec::clear);
        }
        self.full = 0;
        Ok(())
    }
}

/// As many as fit in a block.
const MAX_SEEK_POINTS: usize = MAX_BLOCK_LEN / 18;

/// Calls `job` with all numbers below `count` and returns the results in order.
/// This thread does `other` first and then helps.
fn in_parallel<T: Send>(
    threads: usize,
    count: usize,
    job: impl Fn(usize) -> T + Sync,
    other: impl FnOnce(),
) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let work = || {
        let numbers = std::iter::repeat_with(|| next.fetch_add(1, Ordering::Relaxed));
        numbers.take_while(|&i| i < count).map(|i| (i, job(i))).collect::<Vec<_>>()
    };
    let mut results = thread::scope(|scope| {
        // If a thread cannot be started, the others do its share.
        let helpers: Vec<_> = (1..threads.min(count))
            .map_while(|_| thread::Builder::new().spawn_scoped(scope, work).ok())
            .collect();
        other();
        let mut results = work();
        for helper in helpers {
            match helper.join() {
                Ok(more) => results.extend(more),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        results
    });
    results.sort_unstable_by_key(|r| r.0);
    results.into_iter().map(|r| r.1).collect()
}

impl<W: Write + Seek> FlacWriter<W> {
    /// Writes what is left and adds the length and the checksum of the audio at
    /// the start of the stream. Returns the output, positioned at its end.
    pub fn finish(mut self) -> Result<W> {
        self.write_last_block()?;
        self.info.total_samples = Some(self.samples);
        self.info.md5 = Some(self.md5.finish());
        let end = self.output.stream_position()?;
        // The body of STREAMINFO follows the marker and the block's header.
        let start = end.checked_sub(self.written).ok_or(Error::Unsupported("moved output"))? + 8;
        self.output.seek(SeekFrom::Start(start))?;
        self.output.write_all(&self.info.body())?;
        if self.seek_points.wanted > 0 {
            let (_, table) = self.seek_points.table(self.samples).to_block()?;
            // Behind the header of that block.
            self.output.seek(SeekFrom::Current(4))?;
            self.output.write_all(&table)?;
        }
        self.output.seek(SeekFrom::Start(end))?;
        self.output.flush()?;
        Ok(self.output)
    }
}

/// Encodes interleaved samples to a complete FLAC file in memory.
pub fn encode(format: AudioFormat, options: EncoderOptions, samples: &[i32]) -> Result<Vec<u8>> {
    let mut writer = FlacWriter::new(Cursor::new(Vec::new()), format, options, &[])?;
    writer.write_interleaved(samples)?;
    Ok(writer.finish()?.into_inner())
}

fn windows(len: usize, exhaustive: bool) -> Vec<Vec<f64>> {
    let mut windows = vec![tukey_window(len, 0.5)];
    if exhaustive {
        windows.push(tukey_window(len, 0.1));
        windows.push(tukey_window(len, 1.0));
        // Only one half of the block each, in case the sound changes.
        for start in [0, len / 2] {
            let mut window = vec![0.0; len];
            let half = tukey_window(len / 2, 0.5);
            window[start..start + half.len()].copy_from_slice(&half);
            windows.push(window);
        }
    }
    windows
}

/// Splits audio into blocks of different sizes.
struct Splitter {
    /// All blocks start at a multiple of this.
    step: usize,
    /// Settings for each of the `SIZES`.
    efforts: Vec<SplitEffort>,
    options: EncoderOptions,
}

struct SplitEffort {
    /// Quick settings to compare the sizes with.
    compare: Effort,
    /// The settings for the output.
    output: Effort,
}

impl Splitter {
    /// Sizes to try, in steps. Those left out would add little.
    const SIZES: [usize; 6] = [1, 2, 3, 4, 6, 8];
    const LARGEST: usize = 8;
    /// How many steps are split together.
    const STEPS: usize = 16 * Self::LARGEST;

    /// Returns `None` if the blocks are too small to be split.
    fn new(options: &EncoderOptions) -> Option<Self> {
        let step = options.block_size as usize / Self::LARGEST;
        let efforts = Self::SIZES.iter().map(|size| Self::effort(options, size * step)).collect();
        (step >= 16).then_some(Splitter { step, efforts, options: *options })
    }

    /// Settings for a block of `len` samples.
    fn effort(options: &EncoderOptions, len: usize) -> SplitEffort {
        let effort =
            |max_order: u32, max_partition_order: u32, exhaustive, mode_tolerance| Effort {
                mode_tolerance,
                max_lpc_order: options.max_lpc_order.min(max_order) as usize,
                max_partition_order: options.max_partition_order.min(max_partition_order),
                windows: windows(len, exhaustive),
            };
        SplitEffort {
            compare: effort(8, 5, false, 0.05),
            output: effort(32, 15, options.exhaustive, MODE_TOLERANCE),
        }
    }

    /// Encodes samples that start at `first_sample` in the stream. Returns the
    /// frames and their numbers of samples.
    fn encode(
        &self,
        samples: &[Vec<i32>],
        first_sample: u64,
        info: &StreamInfo,
    ) -> Vec<(Vec<u8>, usize)> {
        let len = samples[0].len();
        let block = |start: usize, end: usize| -> Vec<&[i32]> {
            samples.iter().map(|c| &c[start..end]).collect()
        };
        // Only the last block of the stream can end between two steps.
        let steps = len.div_ceil(self.step);
        let range = |start: usize, end: usize| (start * self.step, len.min(end * self.step));

        // For everything up to each step, the smallest size and where the last
        // block starts then.
        let mut best = vec![(u64::MAX, 0); steps + 1];
        best[0].0 = 0;
        for start in 0..steps {
            for (size, effort) in Self::SIZES.iter().zip(&self.efforts) {
                let end = start + size;
                if end > steps {
                    break;
                }
                let (from, to) = range(start, end);
                let shorter =
                    (to - from < size * self.step).then(|| Self::effort(&self.options, to - from));
                let effort = &shorter.as_ref().unwrap_or(effort).compare;
                let (_, subframes) = choose_subframes(&block(from, to), info, effort);
                let cost = subframes.iter().map(|s| s.cost).sum::<u64>() + FRAME_OVERHEAD;
                if best[start].0 + cost < best[end].0 {
                    best[end] = (best[start].0 + cost, start);
                }
            }
        }

        let mut frames = Vec::new();
        let mut end = steps;
        while end > 0 {
            let start = best[end].1;
            let (from, to) = range(start, end);
            let index = Self::SIZES.iter().position(|size| *size == end - start);
            let effort = index.filter(|_| to == end * self.step).map(|i| &self.efforts[i]);
            let shorter = effort.is_none().then(|| Self::effort(&self.options, to - from));
            if let Some(effort) = effort.or(shorter.as_ref()) {
                let number = first_sample + from as u64;
                let frame = encode_frame(&block(from, to), number, info, &effort.output);
                frames.push((frame, to - from));
            }
            end = start;
        }
        frames.reverse();
        frames
    }
}

/// A default for [`Effort::mode_tolerance`] that hardly ever misses the best.
const MODE_TOLERANCE: f64 = 0.3;

/// About the size of a frame without its subframes, in bits.
const FRAME_OVERHEAD: u64 = 14 * 8;

/// Finds the best way to store the channels of a frame.
fn choose_subframes(
    block: &[impl AsRef<[i32]>],
    info: &StreamInfo,
    effort: &Effort,
) -> (ChannelMode, Vec<Subframe>) {
    let bits = info.bits_per_sample;
    let mut channels: Vec<Cow<[i32]>> = block.iter().map(|c| c.as_ref().into()).collect();
    let mut modes = vec![(ChannelMode::Independent, (0..channels.len()).collect::<Vec<_>>())];
    if let [left, right] = block {
        let pairs = || left.as_ref().iter().zip(right.as_ref());
        let side: Option<Vec<i32>> = if bits < 32 {
            Some(pairs().map(|(l, r)| l - r).collect())
        } else {
            // This can take 33 bits. Then the channels have so little in common
            // that it would not help.
            pairs().map(|(l, r)| l.checked_sub(*r)).collect()
        };
        if let Some(side) = side {
            let middle = pairs().map(|(l, r)| ((i64::from(*l) + i64::from(*r)) >> 1) as i32);
            channels.push(middle.collect());
            channels.push(side.into());
            modes.push((ChannelMode::LeftSide, vec![0, 3]));
            modes.push((ChannelMode::SideRight, vec![3, 1]));
            modes.push((ChannelMode::MidSide, vec![2, 3]));
        }
    }
    let stereo = modes.len() > 1;
    let bits = |i: usize| if stereo && i == 3 { bits + 1 } else { bits };

    // Fixed predictors are quick and already show which modes are far off.
    let fixed: Vec<_> =
        channels.iter().enumerate().map(|(i, c)| FixedOrder::find(c, bits(i))).collect();
    let len = channels[0].len() as f64;
    let expected = |used: &[usize]| -> f64 {
        // Rice codes take about one bit more, plain numbers do not.
        let size = |i: usize| (1.0 + fixed[i].sum as f64 / len).log2() + 1.5;
        used.iter().map(|&i| size(i).min(bits(i).into())).sum()
    };
    let best = modes.iter().map(|(_, used)| expected(used)).fold(f64::INFINITY, f64::min);
    modes.retain(|(_, used)| expected(used) <= best + effort.mode_tolerance);

    let is_used = |modes: &[(ChannelMode, Vec<usize>)], i: usize| {
        modes.iter().any(|(_, used)| used.contains(&i))
    };
    let mut subframes: Vec<_> = channels
        .iter()
        .zip(&fixed)
        .enumerate()
        .map(|(i, (c, fixed))| {
            is_used(&modes, i).then(|| Subframe::new(c, bits(i), *fixed, effort))
        })
        .collect();
    let cost = |subframes: &[Option<Subframe>], used: &[usize]| -> u64 {
        used.iter().map(|&i| subframes[i].as_ref().map_or(0, |s| s.cost)).sum()
    };

    if effort.windows.len() > 1 {
        // More effort is only worth it for channels that may be used.
        let best = modes.iter().map(|(_, used)| cost(&subframes, used)).min().unwrap_or(0);
        modes.retain(|(_, used)| cost(&subframes, used) <= best + best / 64);
        for (i, (subframe, samples)) in subframes.iter_mut().zip(&channels).enumerate() {
            if is_used(&modes, i) {
                subframe.iter_mut().for_each(|s| s.improve(samples, effort));
            }
        }
    }
    let best = modes.iter().min_by_key(|(_, used)| cost(&subframes, used));
    let (mode, used) = best.unwrap_or(&modes[0]);
    let used = used.iter().filter_map(|&i| subframes[i].take()).collect();
    (*mode, used)
}

fn encode_frame(
    block: &[impl AsRef<[i32]>],
    number: u64,
    info: &StreamInfo,
    effort: &Effort,
) -> Vec<u8> {
    let (mode, mut subframes) = choose_subframes(block, info, effort);
    subframes.iter_mut().for_each(|s| s.finish(effort));
    let mut out = BitWriter::default();
    write_header(&mut out, block[0].as_ref().len() as u32, mode, number, info);
    for subframe in &subframes {
        subframe.write(&mut out);
    }
    out.align();
    let crc = crc16(out.bytes());
    out.write(16, crc.into());
    out.into_bytes()
}

fn write_header(
    out: &mut BitWriter,
    block_size: u32,
    mode: ChannelMode,
    number: u64,
    info: &StreamInfo,
) {
    // Sync code, and whether the size of the blocks is variable.
    out.write(15, 0x7FFC);
    out.write(1, u64::from(info.min_block_size != info.max_block_size));
    let size_code = match block_size {
        192 => 1,
        576 | 1152 | 2304 | 4608 => (block_size / 144).trailing_zeros(),
        256..=32768 if block_size.is_power_of_two() => block_size.trailing_zeros(),
        ..=255 => 6,
        _ => 7,
    };
    out.write(4, size_code.into());
    let rate = info.sample_rate;
    let rate_code = match SAMPLE_RATES.iter().position(|&r| r == rate) {
        Some(i) => i as u64 + 1,
        None if rate % 1000 == 0 && rate / 1000 < 1 << 8 => 12,
        None if rate < 1 << 16 => 13,
        None if rate % 10 == 0 && rate / 10 < 1 << 16 => 14,
        // Only found in STREAMINFO.
        None => 0,
    };
    out.write(4, rate_code);
    let channel_code = match mode {
        ChannelMode::Independent => info.channels - 1,
        ChannelMode::LeftSide => 8,
        ChannelMode::SideRight => 9,
        ChannelMode::MidSide => 10,
    };
    out.write(4, channel_code.into());
    let depth_code = BIT_DEPTHS.iter().position(|&b| b == info.bits_per_sample).unwrap_or(0);
    out.write(3, depth_code as u64);
    out.write(1, 0);
    write_coded_number(out, number);
    match size_code {
        6 => out.write(8, u64::from(block_size - 1)),
        7 => out.write(16, u64::from(block_size - 1)),
        _ => {}
    }
    match rate_code {
        12 => out.write(8, u64::from(rate / 1000)),
        13 => out.write(16, rate.into()),
        14 => out.write(16, u64::from(rate / 10)),
        _ => {}
    }
    let crc = crc8(out.bytes());
    out.write(8, crc.into());
}

/// Writes a number of up to 36 bits in the way UTF-8 stores characters.
pub(crate) fn write_coded_number(out: &mut BitWriter, number: u64) {
    if number < 0x80 {
        return out.write(8, number);
    }
    // With n further bytes there is room for 6n bits there and 6 - n here.
    let extra = (1..=6).find(|n| number < 1 << (5 * n + 6)).unwrap_or(6);
    let marker = 0xFF << (7 - extra) & 0xFF;
    out.write(8, marker | number >> (6 * extra));
    for i in (0..extra).rev() {
        out.write(8, 0x80 | (number >> (6 * i) & 0x3F));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::FrameHeader;

    #[test]
    fn headers_read_back() {
        let sizes = [1, 16, 192, 255, 256, 257, 576, 1024, 4096, 4608, 32768, 65535];
        let rates = [1, 8000, 11025, 44100, 48000, 255_000, 384_000, 655_350, 768_000, 1_048_575];
        let numbers = [0, 127, 128, 2047, 2048, 65535, 65536, (1 << 21) - 1, 1 << 21, 1 << 26];
        let modes = [ChannelMode::Independent, ChannelMode::MidSide, ChannelMode::SideRight];
        for i in 0..1000 {
            let info = StreamInfo {
                sample_rate: rates[i / 3 % rates.len()],
                channels: 2,
                bits_per_sample: [8, 15, 16, 24, 32][i % 5],
                ..Default::default()
            };
            let (size, number) = (sizes[i % 12], numbers[i / 7 % 10] | (i as u64 % 2));
            let mode = modes[i % 3];
            let mut out = BitWriter::default();
            write_header(&mut out, size, mode, number, &info);
            let header = FrameHeader::parse(out.bytes(), Some(&info)).unwrap();
            assert_eq!(header.block_size, size);
            assert_eq!(header.sample_rate, info.sample_rate);
            assert_eq!(header.bits_per_sample, info.bits_per_sample);
            assert_eq!((header.mode, header.channels), (mode, 2));
            assert_eq!(header.coded_number, number);
        }
    }
}
