//! Decodes a FLAC file to raw interleaved samples, little endian and signed,
//! each in as many whole bytes as its bit depth needs. Without an output file
//! it only checks the FLAC file and reports the speed. If the file holds several
//! streams, they are decoded one after the other.
//!
//! `cargo run --release --example decode -- input.flac [output.raw]`

use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use flac_tracer::{Error, FlacReader};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().ok_or("usage: decode input.flac [output.raw]")?;
    let mut output = args.next().map(File::create).transpose()?.map(BufWriter::new);

    let start = Instant::now();
    let mut reader = FlacReader::new_seekable(File::open(input)?)?;
    let mut interleaved = Vec::new();
    let mut seconds = 0.0;
    let mut errors = 0;
    let mut checksums = Vec::new();
    loop {
        let frame = match reader.next_frame() {
            Ok(Some(frame)) => frame,
            Ok(None) => {
                checksums.push(match reader.md5_matches() {
                    Some(true) => "matches",
                    Some(false) => "DOES NOT MATCH",
                    None => "not available",
                });
                if reader.next_stream()? {
                    continue;
                }
                break;
            }
            Err(Error::Io(e)) => return Err(e.into()),
            Err(e) => {
                eprintln!("{e}");
                errors += 1;
                continue;
            }
        };
        seconds += frame.len() as f64 / f64::from(frame.sample_rate().max(1));
        if let Some(output) = &mut output {
            interleaved.clear();
            frame.append_interleaved(&mut interleaved);
            let width = frame.bits_per_sample().div_ceil(8) as usize;
            for s in &interleaved {
                output.write_all(&s.to_le_bytes()[..width])?;
            }
        }
    }
    if let Some(mut output) = output {
        output.flush()?;
    }
    let checksums = checksums.join(", ");
    let speed = seconds / start.elapsed().as_secs_f64();
    println!("{seconds:.2} s of audio, {errors} errors, checksum {checksums}, {speed:.0}x");
    Ok(())
}
