//! Batch pair dealer.
//!
//! `~/programming/resume/src/pair.rs` deals one pair at a time with an
//! O(n^2) scan: fine for a dozen resume entries, hopeless for the ~8,000
//! sentences of a novel judged in parallel. This keeps its three rules —
//! bridge components first, lowest degree first, never re-deal a voted
//! pair — and deals a whole *round* at once.
//!
//! A round is a matching: every item appears in at most one pair, so all
//! pairs in a round are independent and can be judged concurrently, in
//! any order, packed many-per-request.
//!
//! - **Bridging first.** While the vote graph is disconnected, an item
//!   looks for a partner in a different component, sampled uniformly.
//!   Scores are not comparable across components, so there is nothing
//!   smarter to do than connect them. Uniform random matchings connect
//!   the graph in about three rounds.
//! - **Then neighbours in the current ranking.** Once an item cannot
//!   bridge, it is paired with an item within `window` places of it in
//!   the current rank-centrality order. Close contests carry the most
//!   information; the window shrinks round by round (the caller's
//!   schedule), so the tournament resolves coarse order first and fine
//!   order last, while the wide early rounds leave long-range edges that
//!   keep the walk mixing fast.
//! - **Lowest degree first.** Items with the fewest opponents choose
//!   first, so nobody is starved and nobody is starred.

use crate::ranking::Ranker;
use crate::rng::Rng;

const TRIES: usize = 12;

/// Deal one round of disjoint, never-voted pairs. `window` is the
/// maximum rank distance for non-bridging pairs. Returned pairs are in
/// random left/right orientation (so the judge sees no position signal).
///
/// `excluded[i]` (when the slice is non-empty) keeps item `i` out of the
/// round entirely — for items the judge refuses to look at.
pub fn deal_round(ranker: &Ranker, window: usize, excluded: &[bool], rng: &mut Rng) -> Vec<(u32, u32)> {
    let n = ranker.n();
    if n < 2 {
        return Vec::new();
    }
    let window = window.clamp(1, n - 1);
    let order = ranker.order();
    let mut pos = vec![0u32; n];
    for (p, &item) in order.iter().enumerate() {
        pos[item as usize] = p as u32;
    }
    let (comp, n_comp) = ranker.components();
    let degree = ranker.degree();

    // Priority: lowest degree first, random within a degree.
    let mut queue: Vec<u32> = (0..n as u32).collect();
    rng.shuffle(&mut queue);
    queue.sort_by_key(|&i| degree[i as usize]);

    // An excluded item is simply never free.
    let mut matched: Vec<bool> = (0..n).map(|i| excluded.get(i).copied().unwrap_or(false)).collect();
    let mut pairs = Vec::with_capacity(n / 2);
    let mut take = |a: u32, b: u32, matched: &mut Vec<bool>, rng: &mut Rng| {
        matched[a as usize] = true;
        matched[b as usize] = true;
        pairs.push(if rng.coin() { (a, b) } else { (b, a) });
    };

    for &i in &queue {
        if matched[i as usize] {
            continue;
        }
        let free = |j: u32, matched: &Vec<bool>| j != i && !matched[j as usize] && !ranker.has_pair(i, j);

        // 1. bridge to another component
        if n_comp > 1 {
            let mut found = None;
            for _ in 0..TRIES {
                let j = rng.below(n) as u32;
                if comp[j as usize] != comp[i as usize] && free(j, &matched) {
                    found = Some(j);
                    break;
                }
            }
            if let Some(j) = found {
                take(i, j, &mut matched, rng);
                continue;
            }
        }

        // 2. a neighbour within the rank window
        let p = pos[i as usize] as i64;
        let mut found = None;
        for _ in 0..TRIES {
            let d = 1 + rng.below(window) as i64;
            let q = if rng.coin() { p + d } else { p - d };
            if q < 0 || q >= n as i64 {
                continue;
            }
            let j = order[q as usize];
            if free(j, &matched) {
                found = Some(j);
                break;
            }
        }
        // 3. nearest free item in rank order, however far
        if found.is_none() {
            for d in 1..n as i64 {
                let (lo, hi) = (p - d, p + d);
                if lo < 0 && hi >= n as i64 {
                    break;
                }
                let (first, second) = if rng.coin() { (lo, hi) } else { (hi, lo) };
                for q in [first, second] {
                    if q >= 0 && q < n as i64 && free(order[q as usize], &matched) {
                        found = Some(order[q as usize]);
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
            }
        }
        if let Some(j) = found {
            take(i, j, &mut matched, rng);
        }
    }
    pairs
}

/// Window schedule: the full list for the first round, shrinking
/// geometrically to a floor.
pub fn window_for_round(n: usize, round: u32, shrink: f64, floor: usize) -> usize {
    let w = n as f64 * shrink.powi(round as i32);
    (w as usize).max(floor).min(n.saturating_sub(1)).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::votelog::Vote;
    use std::collections::HashSet;

    fn play(n: usize, rounds: u32) -> (Ranker, Vec<usize>) {
        // Ground truth: lower index is better, judged noiselessly-ish.
        let mut r = Ranker::new(n);
        let mut rng = Rng::new(1);
        let mut comps = Vec::new();
        for round in 0..rounds {
            let w = window_for_round(n, round, 0.65, 8);
            let pairs = deal_round(&r, w, &[], &mut rng);
            let mut seen = HashSet::new();
            for &(a, b) in &pairs {
                assert!(a != b);
                assert!(seen.insert(a) && seen.insert(b), "round is not a matching");
                assert!(!r.has_pair(a, b), "re-dealt a voted pair");
            }
            for (a, b) in pairs {
                let share_a = if a < b { 0.8 } else { 0.2 };
                r.add_vote(Vote { a, b, share_a, round });
            }
            r.solve(2000, 1e-6);
            comps.push(r.components().1);
        }
        (r, comps)
    }

    #[test]
    fn rounds_are_matchings_and_connect_fast() {
        let (r, comps) = play(500, 4);
        assert_eq!(comps[0], 250, "first round pairs everyone");
        assert_eq!(*comps.last().unwrap(), 1, "connected within four rounds: {comps:?}");
        assert!(r.degree().iter().all(|&d| d == 4), "nobody starved or starred");
    }

    #[test]
    fn tournament_recovers_the_order() {
        let n = 300;
        let (r, _) = play(n, 14);
        let order = r.order();
        let mean_err: f64 =
            order.iter().enumerate().map(|(p, &i)| (p as f64 - i as f64).abs()).sum::<f64>() / n as f64;
        assert!(mean_err < n as f64 * 0.05, "mean rank error {mean_err}");
    }

    #[test]
    fn stops_when_every_pair_is_voted() {
        let (r, _) = play(6, 20);
        assert_eq!(r.pair_count(), 15);
        assert!(deal_round(&r, 5, &[], &mut Rng::new(3)).is_empty());
    }

    #[test]
    fn excluded_items_are_never_dealt() {
        let r = Ranker::new(10);
        let mut excluded = vec![false; 10];
        excluded[3] = true;
        excluded[7] = true;
        let pairs = deal_round(&r, 9, &excluded, &mut Rng::new(5));
        assert_eq!(pairs.len(), 4);
        assert!(pairs.iter().all(|&(a, b)| ![a, b].contains(&3) && ![a, b].contains(&7)));
    }
}
