//! Tags that a container keeps by itself, in the form FLAC has them.

use crate::metadata::{Blocks, Metadata, VorbisComment};

/// Names that differ from those usual in FLAC. Many come from ffmpeg.
const RENAMED: [(&str, &str); 10] = [
    ("ALBUM_ARTIST", "ALBUMARTIST"),
    ("TRACK", "TRACKNUMBER"),
    ("PART_NUMBER", "TRACKNUMBER"),
    ("DISC", "DISCNUMBER"),
    ("DISK", "DISCNUMBER"),
    ("LEAD_PERFORMER", "PERFORMER"),
    ("DATE_RELEASED", "DATE"),
    ("DATE_RECORDED", "DATE"),
    ("YEAR", "DATE"),
    ("TOTAL_PARTS", "TRACKTOTAL"),
];

/// Starts of names that describe the file and not the music.
const TECHNICAL: [&str; 9] = [
    "DURATION",
    "BPS",
    "NUMBER_OF_BYTES",
    "NUMBER_OF_FRAMES",
    "_STATISTICS",
    "MAJOR_BRAND",
    "MINOR_VERSION",
    "COMPATIBLE_BRANDS",
    "ITUN",
];

/// Collects tags.
#[derive(Default)]
pub(crate) struct Tags(Vec<String>);

impl Tags {
    pub(crate) fn push(&mut self, name: &str, value: &str) {
        let name = name.trim_end_matches('\0').to_ascii_uppercase();
        let value = value.trim_end_matches('\0');
        let allowed = name.bytes().all(|b| (0x20..0x7E).contains(&b) && b != b'=');
        if name.is_empty() || value.is_empty() || !allowed {
            return;
        }
        if TECHNICAL.iter().any(|t| name.starts_with(t)) {
            return;
        }
        let name = RENAMED.iter().find(|r| r.0 == name).map_or(&name[..], |r| r.1);
        let tag = format!("{name}={value}");
        if !self.0.contains(&tag) {
            self.0.push(tag);
        }
    }

    pub(crate) fn has(&self, name: &str) -> bool {
        self.0.iter().any(|t| t.strip_prefix(name).is_some_and(|rest| rest.starts_with('=')))
    }

    /// Adds the tags to the metadata, unless the FLAC stream has its own.
    pub(crate) fn add_to(self, blocks: &mut Blocks) {
        if self.0.is_empty() || has_tags(blocks) {
            return;
        }
        // There must not be two blocks of this type.
        blocks.others.retain(|m| !matches!(m, Metadata::VorbisComment(_)));
        let tags = VorbisComment { vendor: String::new(), comments: self.0 };
        blocks.others.insert(0, Metadata::VorbisComment(tags));
    }
}

/// Whether the FLAC stream has tags, other than an empty list.
pub(crate) fn has_tags(blocks: &Blocks) -> bool {
    let has_some =
        |m: &Metadata| matches!(m, Metadata::VorbisComment(tags) if !tags.comments.is_empty());
    blocks.others.iter().any(has_some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_as_in_flac() {
        let mut tags = Tags::default();
        for (name, value) in [
            ("title", "Whiplash\0"),
            ("album_artist", "Moonforge"),
            ("TITLE", "Whiplash"),
            ("ARTIST", "Moonforge"),
            ("ARTIST", "Calypso"),
            ("BPS-eng", "900"),
            ("BPM", "140"),
            ("a=b", "c"),
            ("GENRE", ""),
        ] {
            tags.push(name, value);
        }
        assert_eq!(
            tags.0,
            [
                "TITLE=Whiplash",
                "ALBUMARTIST=Moonforge",
                "ARTIST=Moonforge",
                "ARTIST=Calypso",
                "BPM=140"
            ]
        );
        assert!(tags.has("TITLE") && !tags.has("TIT"));
    }
}
