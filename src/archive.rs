//! Reads single small files out of a ZIP archive through random access, so that the weights of a voicebank, hundreds of
//! megabytes, never come into the memory of the plugin. Paths follow `renderer/src/zip.ts`.
use crate::state::SmallStr;
use miniz_oxide::inflate::{
    core::{decompress, inflate_flags, DecompressorOxide},
    TINFLStatus,
};

/// The longest path inside an archive that can be found.
const MOST_PATH: usize = 512;
/// The end of an archive: 22 bytes and a comment of up to 65,535.
const MOST_END: u64 = 22 + 65535;
const WINDOW: usize = 4096;
/// The longest directory that is looked through, as every search reads all of it. It has room for about 10,000 files.
const MOST_DIRECTORY: u64 = 1 << 20;

pub type Path = SmallStr<MOST_PATH>;

pub trait RandomRead {
    fn size(&self) -> Option<u64>;
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Option<usize>;
}

impl RandomRead for &[u8] {
    fn size(&self) -> Option<u64> {
        Some(self.len() as u64)
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Option<usize> {
        let from = self.get(usize::try_from(offset).ok()?..).unwrap_or_default();
        let n = dst.len().min(from.len());
        dst[..n].copy_from_slice(&from[..n]);
        Some(n)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The file could not be read, or is too large to look through. It may still be good.
    Unread,
    NotZip,
    /// Encrypted, or compressed in a way that the renderer does not read.
    Unsupported,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    deflated: bool,
    packed: u64,
    size: u64,
    /// Place of its header, which also tells entries apart.
    header: u64,
}

pub struct Archive<'r, R> {
    reader: &'r R,
    directory: u64,
    count: usize,
    /// Bytes of the one folder that has everything, with its `/`.
    root: usize,
}

fn u16_at(b: &[u8], at: usize) -> usize {
    u16::from_le_bytes([b[at], b[at + 1]]) as usize
}

fn u32_at(b: &[u8], at: usize) -> u64 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as u64
}

pub fn ends_with_ci(path: &[u8], end: &str) -> bool {
    path.len() >= end.len() && path[path.len() - end.len()..].eq_ignore_ascii_case(end.as_bytes())
}

/// Bytes that are no UTF-8 become U+FFFD, as in the renderer.
pub fn chars(path: &[u8]) -> impl Iterator<Item = char> + '_ {
    path.utf8_chunks().flat_map(|c| c.valid().chars().chain((!c.invalid().is_empty()).then_some('\u{fffd}')))
}

/// Turns `into[..len]` into text, with U+FFFD for what is no UTF-8. None when that does not fit.
fn as_text(into: &mut [u8], mut len: usize) -> Option<&str> {
    const MARK: &[u8] = "\u{fffd}".as_bytes();
    let mut at = 0;
    while let Err(e) = core::str::from_utf8(&into[at..len]) {
        at += e.valid_up_to();
        let bad = e.error_len().unwrap_or(len - at);
        let next = len - bad + MARK.len();
        if next > into.len() {
            return None;
        }
        into.copy_within(at + bad..len, at + MARK.len());
        into[at..at + MARK.len()].copy_from_slice(MARK);
        (at, len) = (at + MARK.len(), next);
    }
    core::str::from_utf8(&into[..len]).ok()
}

/// `path` seen from `folder`, without `.`, `..` and empty parts. None when it is too long.
pub fn join(folder: &str, path: &str) -> Option<Path> {
    let mut out = Path::empty();
    for part in folder.split(['/', '\\']).chain(path.split(['/', '\\'])) {
        match part {
            "" | "." => {}
            ".." => out.truncate(out.as_str().rfind('/').unwrap_or(0)),
            _ => {
                if !out.is_empty() {
                    out.push('/')?;
                }
                out.push_str(part)?;
            }
        }
    }
    Some(out)
}

impl<'r, R: RandomRead> Archive<'r, R> {
    pub fn open(reader: &'r R) -> Result<Self, Fault> {
        let total = reader.size().ok_or(Fault::Unread)?;
        let mut buffer = [0u8; WINDOW];
        let mut end = total;
        let (count, size, directory) = loop {
            let from = end.saturating_sub(WINDOW as u64);
            let window = &mut buffer[..(end - from) as usize];
            if window.len() < 22 || total - end > MOST_END {
                return Err(Fault::NotZip);
            }
            if reader.read_at(from, window).ok_or(Fault::Unread)? != window.len() {
                return Err(Fault::Unread);
            }
            if let Some(at) = (0..=window.len() - 22).rev().find(|at| window[*at..].starts_with(b"PK\x05\x06")) {
                break (u16_at(window, at + 10), u32_at(window, at + 12), u32_at(window, at + 16));
            }
            if from == 0 {
                return Err(Fault::NotZip);
            }
            // The mark may lie across two windows.
            end = from + 21;
        };
        if directory + size > total {
            return Err(Fault::NotZip);
        }
        if size > MOST_DIRECTORY {
            return Err(Fault::Unread);
        }
        let mut archive = Self { reader, directory, count, root: 0 };
        // The name of a folder can be in any encoding, so it is compared byte by byte.
        let mut root = [0u8; MOST_PATH];
        let mut length = None;
        let (mut alike, mut supported, mut long) = (true, true, false);
        archive.each(|path, entry| {
            supported &= entry.is_some();
            let folder = path.iter().position(|b| *b == b'/').map_or(&[][..], |n| &path[..n + 1]);
            match (length, root.get_mut(..folder.len())) {
                (Some(n), _) => alike &= root[..n] == *folder,
                (None, Some(place)) => {
                    place.copy_from_slice(folder);
                    length = Some(folder.len());
                }
                (None, None) => long = true,
            }
            // A path without a folder, of which the end is not seen.
            long |= folder.is_empty() && path.len() >= MOST_PATH;
            supported && !long
        })?;
        if !supported {
            return Err(Fault::Unsupported);
        }
        if long {
            return Err(Fault::Unread);
        }
        archive.root = length.filter(|_| alike).unwrap_or(0);
        Ok(archive)
    }

    /// Gives the files one by one while `f` returns true. An entry that the renderer cannot read is None.
    fn each(&self, mut f: impl FnMut(&[u8], Option<Entry>) -> bool) -> Result<(), Fault> {
        let mut buffer = [0u8; WINDOW];
        let (mut start, mut filled, mut at) = (self.directory, 0, 0);
        for _ in 0..self.count {
            // The head of an entry and the longest path that is looked at.
            if filled == 0 || filled == WINDOW && filled - at < 46 + MOST_PATH {
                start += at as u64;
                at = 0;
                filled = self.reader.read_at(start, &mut buffer).ok_or(Fault::Unread)?;
            }
            let b = &mut buffer[at..filled];
            if b.len() < 46 || !b.starts_with(b"PK\x01\x02") {
                return Err(Fault::NotZip);
            }
            let (flags, method, name) = (u16_at(b, 8), u16_at(b, 10), u16_at(b, 28));
            let entry = Entry { deflated: method == 8, packed: u32_at(b, 20), size: u32_at(b, 24), header: u32_at(b, 42) };
            let next = 46 + name + u16_at(b, 30) + u16_at(b, 32);
            // A longer path is none that is asked for, but it has a folder and an end.
            let path = &mut b[46..];
            let path = if name <= path.len() { &mut path[..name] } else { path };
            path.iter_mut().filter(|c| **c == b'\\').for_each(|c| *c = b'/');
            let path = &path[path.iter().take_while(|c| **c == b'/').count()..];
            if !path.is_empty() && !path.ends_with(b"/") && !path.starts_with(b"__MACOSX/") && !f(path, (flags & 1 == 0 && matches!(method, 0 | 8)).then_some(entry)) {
                return Ok(());
            }
            if at + next > filled {
                start += (at + next) as u64;
                (at, filled) = (0, 0);
            } else {
                at += next;
            }
        }
        Ok(())
    }

    /// Whether there is a file for which `is` holds, by its path in the voicebank.
    pub fn any(&self, is: impl Fn(&[u8]) -> bool) -> bool {
        let mut found = false;
        let read = self.each(|path, _| {
            found = is(&path[self.root..]);
            !found
        });
        found && read.is_ok()
    }

    /// A file by its path, and the path that it has in the archive. Letter case counts only where two paths differ by
    /// nothing else. The last one of a path counts.
    pub fn find(&self, path: &str) -> Option<(Entry, Path)> {
        let own = |p: &[u8]| {
            let mut out = Path::empty();
            chars(p).try_for_each(|c| out.push(c)).map(|()| out)
        };
        let (mut exact, mut alike) = (None, None);
        self.each(|p, entry| {
            let p = &p[self.root..];
            if chars(p).eq(path.chars()) {
                exact = entry.zip(own(p));
            } else if exact.is_none() && chars(p).flat_map(char::to_lowercase).eq(path.chars().flat_map(char::to_lowercase)) {
                alike = entry.zip(own(p));
            }
            true
        })
        .ok()?;
        exact.or(alike)
    }

    /// The text of a file. None when it cannot be read or does not fit in `into`.
    #[inline(never)]
    pub fn text<'b>(&self, entry: Entry, into: &'b mut [u8]) -> Option<&'b str> {
        let size = usize::try_from(entry.size).ok()?;
        let place = into.get_mut(..size)?;
        let mut head = [0u8; 30];
        if self.reader.read_at(entry.header, &mut head)? != 30 || !head.starts_with(b"PK\x03\x04") {
            return None;
        }
        let mut at = entry.header + 30 + (u16_at(&head, 26) + u16_at(&head, 28)) as u64;
        if !entry.deflated {
            return if self.reader.read_at(at, place)? == size { as_text(into, size) } else { None };
        }
        let end = at + entry.packed;
        let mut state = DecompressorOxide::new();
        let mut buffer = [0u8; WINDOW];
        let mut done = 0;
        loop {
            let want = (end - at).min(WINDOW as u64) as usize;
            let got = self.reader.read_at(at, &mut buffer[..want])?;
            if got == 0 {
                return None;
            }
            at += got as u64;
            let more = if at < end { inflate_flags::TINFL_FLAG_HAS_MORE_INPUT } else { 0 };
            let (status, _, written) = decompress(&mut state, &buffer[..got], place, done, more | inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF);
            done += written;
            match status {
                TINFLStatus::Done => break,
                TINFLStatus::NeedsMoreInput => {}
                _ => return None,
            }
        }
        as_text(into, done)
    }
}
