//! Append-only binary vote log: 16 little-endian bytes per vote.
//!
//! ```text
//! u32 a | u32 b | f32 share_a | u32 round
//! ```
//!
//! `share_a` is item `a`'s share of the pair in `(0, 1)`; `b` gets
//! `1 - share_a`. The file is the single source of truth for a run: the
//! sorter appends to it and resumes from it, and the visualizer tails it
//! with HTTP range requests and hands the bytes straight to wasm.

pub const RECORD: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vote {
    pub a: u32,
    pub b: u32,
    pub share_a: f32,
    pub round: u32,
}

impl Vote {
    pub fn encode(&self) -> [u8; RECORD] {
        let mut out = [0u8; RECORD];
        out[0..4].copy_from_slice(&self.a.to_le_bytes());
        out[4..8].copy_from_slice(&self.b.to_le_bytes());
        out[8..12].copy_from_slice(&self.share_a.to_le_bytes());
        out[12..16].copy_from_slice(&self.round.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Vote {
        let u = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        Vote {
            a: u(0),
            b: u(4),
            share_a: f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            round: u(12),
        }
    }
}

/// Decode every whole record in `bytes`; a trailing partial record (a
/// write caught mid-flight) is ignored.
pub fn decode_all(bytes: &[u8]) -> Vec<Vote> {
    bytes.chunks_exact(RECORD).map(Vote::decode).collect()
}

/// Canonical unordered pair key.
pub fn pair_key(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    ((lo as u64) << 32) | hi as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_partial_tail() {
        let v = Vote { a: 7, b: 4_000_000, share_a: 0.83, round: 12 };
        let mut bytes = v.encode().to_vec();
        bytes.extend_from_slice(&[1, 2, 3]);
        assert_eq!(decode_all(&bytes), vec![v]);
        assert_eq!(pair_key(9, 2), pair_key(2, 9));
    }
}
