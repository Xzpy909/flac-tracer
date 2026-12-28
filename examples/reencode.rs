//! Decodes a FLAC file and encodes it again, keeping its metadata. Adds a new
//! seek table, and room for later changes. If the file holds several streams, the
//! new ones are joined in the same way.
//!
//! `cargo run --release --example reencode -- input.flac output.flac [fast|balanced|smallest|extreme] [threads]`

use std::fs::File;
use std::time::Instant;

use flac_tracer::{AudioFormat, EncoderOptions, FlacReader, FlacWriter, Metadata};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str =
        "usage: reencode input.flac output.flac [fast|balanced|smallest|extreme] [threads]";
    let mut args = std::env::args_os().skip(1);
    let input = args.next().ok_or(USAGE)?;
    let output = args.next().ok_or(USAGE)?;
    let options = match args.next().as_ref().map(|a| a.to_str()) {
        None | Some(Some("balanced")) => EncoderOptions::BALANCED,
        Some(Some("fast")) => EncoderOptions::FAST,
        Some(Some("smallest")) => EncoderOptions::SMALLEST,
        Some(Some("extreme")) => EncoderOptions::EXTREME,
        _ => return Err(USAGE.into()),
    };

    let threads = match args.next() {
        None => 1,
        Some(n) => n.to_str().and_then(|n| n.parse().ok()).ok_or(USAGE)?,
    };

    let start = Instant::now();
    let mut reader = FlacReader::new_seekable(File::open(input)?)?;
    let mut output = File::create_new(output)?;
    let mut seconds = 0.0;
    loop {
        output = reencode(&mut reader, output, options, threads, &mut seconds)?;
        if !reader.next_stream()? {
            break;
        }
    }
    println!("{seconds:.2} s of audio, {:.0}x", seconds / start.elapsed().as_secs_f64());
    Ok(())
}

/// Encodes the current stream and adds its length to `seconds`.
fn reencode(
    reader: &mut FlacReader<File>,
    output: File,
    options: EncoderOptions,
    threads: usize,
    seconds: &mut f64,
) -> Result<File, Box<dyn std::error::Error>> {
    let info = reader.stream_info();
    let format = AudioFormat {
        sample_rate: info.sample_rate,
        channels: info.channels,
        bits_per_sample: info.bits_per_sample,
    };
    // Frames get new positions, which makes an old seek table wrong.
    let mut metadata = reader.metadata().to_vec();
    metadata.retain(|m| !matches!(m, Metadata::SeekTable(_)));
    if !metadata.iter().any(|m| matches!(m, Metadata::Padding(_))) {
        metadata.push(Metadata::Padding(8192));
    }

    let mut options = options.for_sample_rate(format.sample_rate);
    // One for every ten seconds.
    let length = info.total_samples.map_or(3600, |n| n / u64::from(format.sample_rate.max(1)));
    options.seek_points = (length / 10 + 1).min(10_000) as u32;
    let writer = FlacWriter::new(output, format, options, &metadata)?;
    let mut writer = writer.with_threads(threads);
    let mut samples = 0;
    while let Some(frame) = reader.next_frame()? {
        if (frame.sample_rate(), frame.bits_per_sample())
            != (format.sample_rate, format.bits_per_sample)
        {
            return Err("the audio format changes within the file".into());
        }
        samples += frame.len();
        writer.write_channels(frame.channels())?;
    }
    *seconds += samples as f64 / f64::from(format.sample_rate);
    Ok(writer.finish()?)
}
