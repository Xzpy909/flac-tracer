//! Changing the metadata of a FLAC file without touching the audio.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::metadata::{
    check_blocks, end_of_input, read_block, write_block, Metadata, MAX_BLOCK_LEN, PADDING,
    STREAM_INFO,
};

/// Room for later changes in a file that has to be written again.
const NEW_PADDING: u32 = 8192;

/// Changes tags, pictures and other metadata of a FLAC file. The audio stays
/// exactly as it is.
///
/// ```no_run
/// # fn main() -> flac_tracer::Result<()> {
/// use flac_tracer::{edit_metadata, VorbisComment};
///
/// edit_metadata("whiplash.flac", |metadata| {
///     let tags = VorbisComment::find_or_add(metadata);
///     tags.set("TITLE", "Whiplash");
///     tags.remove("COMMENT");
/// })?;
/// # Ok(())
/// # }
/// ```
///
/// `edit` gets all blocks except for STREAMINFO. If the result fits into the
/// space that the old blocks took up, padding included, only the start of the
/// file is written. Otherwise a new file with some more padding is written next
/// to the old one and then takes its place, so nothing is lost if that fails.
/// The size of padding in the list makes no difference.
///
/// Blocks that `edit` leaves alone are kept byte by byte. Works only for FLAC
/// files, not for Ogg, Matroska and MP4. If several were joined, this changes
/// the first one.
pub fn edit_metadata(path: impl AsRef<Path>, edit: impl FnOnce(&mut Vec<Metadata>)) -> Result<()> {
    // Replacing a link would leave the real file as it was.
    let path = fs::canonicalize(path)?;
    let mut file = OpenOptions::new().read(true).write(true).open(&path)?;
    skip_to_marker(&mut file, &mut io::sink())?;
    let mut metadata = Original::read(&mut file)?.parsed;
    edit(&mut metadata);
    file.rewind()?;
    if replace_metadata(&mut file, &metadata)? {
        return Ok(());
    }

    metadata.retain(|m| !matches!(m, Metadata::Padding(_)));
    metadata.push(Metadata::Padding(NEW_PADDING));
    file.rewind()?;
    let (temporary, output) = create_next_to(&path)?;
    let written = write_copy(file, output, &metadata);
    let moved = written.and_then(|()| Ok(fs::rename(&temporary, &path)?));
    if moved.is_err() {
        // The first error says more than one from here would.
        let _ = fs::remove_file(&temporary);
    }
    moved
}

/// Writes a copy of `file` that is safely on the disk, and closes both.
fn write_copy(mut file: File, output: File, metadata: &[Metadata]) -> Result<()> {
    output.set_permissions(file.metadata()?.permissions())?;
    let mut output = BufWriter::new(output);
    copy_with_metadata(&mut file, &mut output, metadata)?;
    output.into_inner().map_err(io::IntoInnerError::into_error)?.sync_all()?;
    Ok(())
}

fn create_next_to(path: &Path) -> Result<(PathBuf, File)> {
    let name = path.file_name().unwrap_or_default();
    let mut number = 0;
    loop {
        let mut temporary = name.to_os_string();
        temporary.push(format!(".{number}.tmp"));
        let temporary = path.with_file_name(temporary);
        match OpenOptions::new().write(true).create_new(true).open(&temporary) {
            Ok(file) => return Ok((temporary, file)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists && number < 100 => number += 1,
            Err(e) => return Err(e.into()),
        }
    }
}

/// Replaces all metadata except for STREAMINFO if it fits into the space of the
/// old one, padding included. Otherwise returns `false` and changes nothing;
/// [`copy_with_metadata`] always works.
///
/// The FLAC file has to start at the current position. What is left of the
/// space becomes padding at the end, whatever padding `metadata` has. The
/// position is undefined afterwards. [`edit_metadata`] is easier for files.
pub fn replace_metadata<F: Read + Write + Seek>(
    file: &mut F,
    metadata: &[Metadata],
) -> Result<bool> {
    skip_to_marker(file, &mut io::sink())?;
    let start = file.stream_position()?;
    let original = Original::read(file)?;
    let others = metadata.iter().filter(|m| !matches!(m, Metadata::Padding(_)));
    let mut blocks = original.encode(&others.cloned().collect::<Vec<_>>())?;
    let used: usize = blocks.iter().map(|b| 4 + b.1.len()).sum();
    let Some(mut left) = original.space.checked_sub(used) else { return Ok(false) };
    while left > 0 {
        // A block takes at least four bytes, and the next one needs them too.
        let Some(len) = left.checked_sub(4) else { return Ok(false) };
        let len = if len > MAX_BLOCK_LEN { len.min(MAX_BLOCK_LEN + 4) - 4 } else { len };
        blocks.push((PADDING, vec![0; len]));
        left -= 4 + len;
    }
    let mut data = Vec::with_capacity(original.space + 38);
    original.write(&mut data, &blocks)?;
    file.seek(SeekFrom::Start(start))?;
    file.write_all(&data)?;
    file.flush()?;
    Ok(true)
}

/// Copies a FLAC file, but with this metadata instead of its own. STREAMINFO
/// stays, and so does everything else in the file.
pub fn copy_with_metadata(
    mut input: impl Read,
    mut output: impl Write,
    metadata: &[Metadata],
) -> Result<()> {
    skip_to_marker(&mut input, &mut output)?;
    let original = Original::read(&mut input)?;
    let blocks = original.encode(metadata)?;
    output.write_all(b"fLaC")?;
    original.write(&mut output, &blocks)?;
    io::copy(&mut input, &mut output)?;
    output.flush()?;
    Ok(())
}

/// A type of block and its body.
type RawBlock = (u8, Vec<u8>);

/// The metadata that a file has.
struct Original {
    stream_info: Vec<u8>,
    /// All other blocks, as they are and with their meaning.
    raw: Vec<RawBlock>,
    parsed: Vec<Metadata>,
    /// Number of bytes behind STREAMINFO.
    space: usize,
}

impl Original {
    /// Reads everything between the marker and the audio.
    fn read(input: &mut impl Read) -> Result<Self> {
        let bad = Error::Invalid("damaged metadata, which cannot be changed");
        let (mut raw, mut space, mut stream_info) = (Vec::new(), 0, None);
        loop {
            let Ok(block) = read_block(input)? else { return Err(bad) };
            if stream_info.is_none() {
                if block.block_type != STREAM_INFO || block.data.len() != 34 {
                    return Err(bad);
                }
                stream_info = Some(block.data);
            } else {
                space += 4 + block.data.len();
                // There should not be a second STREAMINFO.
                if block.block_type != STREAM_INFO {
                    raw.push((block.block_type, block.data));
                }
            }
            if block.last {
                break;
            }
        }
        let parsed = raw.iter().map(|(t, data)| Metadata::parse(*t, data.clone())).collect();
        Ok(Original { stream_info: stream_info.unwrap_or_default(), raw, parsed, space })
    }

    /// Encodes new metadata. What is unchanged stays as it is, even if this
    /// crate would write it differently.
    fn encode(&self, metadata: &[Metadata]) -> Result<Vec<RawBlock>> {
        check_blocks(metadata, &self.parsed)?;
        let encode = |m: &Metadata| match self.parsed.iter().position(|p| p == m) {
            Some(i) => Ok(self.raw[i].clone()),
            None => m.to_block(),
        };
        metadata.iter().map(encode).collect()
    }

    fn write(&self, output: &mut impl Write, blocks: &[RawBlock]) -> Result<()> {
        write_block(output, STREAM_INFO, blocks.is_empty(), &self.stream_info)?;
        for (i, (block_type, body)) in blocks.iter().enumerate() {
            write_block(output, *block_type, i + 1 == blocks.len(), body)?;
        }
        Ok(())
    }
}

/// Reads up to the end of the `fLaC` marker. ID3v2 tags that come before it
/// are copied to `output`.
fn skip_to_marker(input: &mut impl Read, output: &mut impl Write) -> Result<()> {
    let container = Error::Unsupported("changing metadata in Ogg, Matroska or MP4");
    loop {
        let start = read_four(input)?;
        match &start {
            b"fLaC" => return Ok(()),
            b"OggS" | b"\x1A\x45\xDF\xA3" => return Err(container),
            b"ID3\x02" | b"ID3\x03" | b"ID3\x04" => {
                let mut rest = [0; 6];
                input.read_exact(&mut rest).map_err(end_of_input)?;
                let [_, flags, size @ ..] = rest;
                let size = size.iter().fold(0, |n, &b| n << 7 | u64::from(b & 0x7F));
                let footer = if flags & 0x10 != 0 { 10 } else { 0 };
                output.write_all(&start)?;
                output.write_all(&rest)?;
                io::copy(&mut input.by_ref().take(size + footer), output)?;
            }
            _ if &read_four(input)? == b"ftyp" => return Err(container),
            _ => return Err(Error::NotFlac),
        }
    }
}

fn read_four(input: &mut impl Read) -> Result<[u8; 4]> {
    let mut bytes = [0; 4];
    match input.read_exact(&mut bytes) {
        Ok(()) => Ok(bytes),
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => Err(Error::NotFlac),
        Err(e) => Err(e.into()),
    }
}
