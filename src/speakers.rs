//! Which channel belongs to which speaker.

use crate::error::{Error, Result};
use crate::metadata::{Metadata, VorbisComment};

/// Tag for layouts other than the usual one. Its value is a hexadecimal number
/// with a bit for each speaker, as in WAV files.
const MASK_TAG: &str = "WAVEFORMATEXTENSIBLE_CHANNEL_MASK";

/// A place for a speaker, numbered as in WAV files.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[allow(missing_docs)]
pub enum Speaker {
    FrontLeft,
    FrontRight,
    FrontCenter,
    /// For low frequencies, the ".1" in names such as 5.1.
    Subwoofer,
    BackLeft,
    BackRight,
    FrontLeftOfCenter,
    FrontRightOfCenter,
    BackCenter,
    SideLeft,
    SideRight,
    TopCenter,
    TopFrontLeft,
    TopFrontCenter,
    TopFrontRight,
    TopBackLeft,
    TopBackCenter,
    TopBackRight,
}

use Speaker::*;

const ALL: [Speaker; 18] = [
    FrontLeft,
    FrontRight,
    FrontCenter,
    Subwoofer,
    BackLeft,
    BackRight,
    FrontLeftOfCenter,
    FrontRightOfCenter,
    BackCenter,
    SideLeft,
    SideRight,
    TopCenter,
    TopFrontLeft,
    TopFrontCenter,
    TopFrontRight,
    TopBackLeft,
    TopBackCenter,
    TopBackRight,
];

/// What FLAC specifies for each number of channels.
const USUAL: [&[Speaker]; 8] = [
    &[FrontCenter],
    &[FrontLeft, FrontRight],
    &[FrontLeft, FrontRight, FrontCenter],
    &[FrontLeft, FrontRight, BackLeft, BackRight],
    &[FrontLeft, FrontRight, FrontCenter, BackLeft, BackRight],
    &[FrontLeft, FrontRight, FrontCenter, Subwoofer, BackLeft, BackRight],
    &[FrontLeft, FrontRight, FrontCenter, Subwoofer, BackCenter, SideLeft, SideRight],
    &[FrontLeft, FrontRight, FrontCenter, Subwoofer, BackLeft, BackRight, SideLeft, SideRight],
];

impl Speaker {
    /// Returns the speaker for each channel of a stream, `None` for channels that
    /// belong to no speaker. This follows the tag for unusual layouts if there
    /// is one. [`FlacReader::speakers`](crate::FlacReader::speakers) does the
    /// same for an open file.
    pub fn of_channels(channels: u32, metadata: &[Metadata]) -> Vec<Option<Speaker>> {
        let count = channels as usize;
        let mut speakers: Vec<_> = match find_mask(metadata) {
            // Channels are in the order of the bits.
            Some(mask) => {
                let used = |i: &usize| mask >> i & 1 == 1;
                (0..32).filter(used).map(|i| ALL.get(i).copied()).collect()
            }
            None => {
                let usual = count.checked_sub(1).and_then(|i| USUAL.get(i));
                usual.map_or(Vec::new(), |s| s.iter().copied().map(Some).collect())
            }
        };
        speakers.resize(count, None);
        speakers
    }
}

fn find_mask(metadata: &[Metadata]) -> Option<u32> {
    let value = metadata.iter().find_map(|m| match m {
        Metadata::VorbisComment(tags) => tags.get(MASK_TAG),
        _ => None,
    })?;
    let value = value.trim();
    let digits = value.strip_prefix("0x").or(value.strip_prefix("0X"))?;
    u32::from_str_radix(digits, 16).ok()
}

impl VorbisComment {
    /// Stores which speaker each channel is for. The usual layouts need no tag,
    /// so an old one is only removed then.
    ///
    /// Channels have to be in the order of [`Speaker`], each at most once. FLAC
    /// has no way to store another order.
    pub fn set_speakers(&mut self, speakers: &[Speaker]) -> Result<()> {
        if !(1..=8).contains(&speakers.len()) {
            return Err(Error::Unsupported("number of channels"));
        }
        if speakers.windows(2).any(|s| s[0] >= s[1]) {
            return Err(Error::Unsupported("order of the speakers"));
        }
        if USUAL[speakers.len() - 1] == speakers {
            self.remove(MASK_TAG);
        } else {
            let mask = speakers.iter().fold(0, |mask, &s| mask | 1u32 << s as u32);
            self.set(MASK_TAG, &format!("0x{mask:04X}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_mask(mask: &str) -> Vec<Metadata> {
        let mut metadata = Vec::new();
        VorbisComment::find_or_add(&mut metadata).set(&MASK_TAG.to_lowercase(), mask);
        metadata
    }

    #[test]
    fn numbers_match_the_order() {
        assert!(ALL.iter().enumerate().all(|(i, &s)| s as usize == i));
        assert!(USUAL.iter().enumerate().all(|(i, s)| s.len() == i + 1 && s.is_sorted()));
    }

    #[test]
    fn usual_and_unusual_layouts() {
        assert_eq!(Speaker::of_channels(1, &[]), [Some(FrontCenter)]);
        assert_eq!(Speaker::of_channels(2, &[]), [Some(FrontLeft), Some(FrontRight)]);
        let mask = |channels, mask| Speaker::of_channels(channels, &with_mask(mask));
        assert_eq!(mask(2, "0x0600"), [Some(SideLeft), Some(SideRight)]);
        assert_eq!(mask(2, "0X000c "), [Some(FrontCenter), Some(Subwoofer)]);
        // Fewer speakers than channels, or more, and a bit without a meaning.
        assert_eq!(mask(3, "0x4"), [Some(FrontCenter), None, None]);
        assert_eq!(mask(2, "0x0"), [None, None]);
        assert_eq!(mask(1, "0x3"), [Some(FrontLeft)]);
        assert_eq!(mask(2, "0x80000001"), [Some(FrontLeft), None]);
        // No number.
        assert_eq!(mask(1, "stereo"), [Some(FrontCenter)]);
        assert_eq!(mask(1, "0x123456789"), [Some(FrontCenter)]);
    }

    #[test]
    fn layouts_survive_a_round_trip() {
        let mut metadata = Vec::new();
        for speakers in USUAL.into_iter().chain([&[BackCenter][..], &[FrontLeft, TopBackRight]]) {
            VorbisComment::find_or_add(&mut metadata).set_speakers(speakers).unwrap();
            let found = Speaker::of_channels(speakers.len() as u32, &metadata);
            assert_eq!(found, speakers.iter().copied().map(Some).collect::<Vec<_>>());
        }
        let tags = VorbisComment::find_or_add(&mut metadata);
        assert_eq!(tags.get(MASK_TAG), Some("0x20001"));
        tags.set_speakers(&[FrontLeft, FrontRight]).unwrap();
        assert!(tags.comments.is_empty());
        assert!(tags.set_speakers(&[FrontRight, FrontLeft]).is_err());
        assert!(tags.set_speakers(&[FrontLeft, FrontLeft]).is_err());
        assert!(tags.set_speakers(&[]).is_err());
        assert!(tags.set_speakers(&ALL[..9]).is_err());
    }
}
