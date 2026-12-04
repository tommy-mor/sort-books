//! Rank centrality: the normalized pairwise random walk from
//! `~/programming/resume/src/ranking.rs` (itself from muse-tricks),
//! rebuilt to scale to a whole book.
//!
//! Semantics are unchanged. A vote for A over B with shares `(0.9, 0.1)`
//! contributes a directed edge B -> A of weight 0.9 and A -> B of weight
//! 0.1 (mass flows loser -> winner). Repeated votes on a pair accumulate
//! and are normalized per pair, `w_ij / (w_ij + w_ji)`. The walk's
//! stationary distribution is the score vector.
//!
//! What changed for scale:
//! - sparse CSR adjacency instead of hash maps, rebuilt lazily;
//! - **incremental**: votes are appended and the walk warm-starts from
//!   the previous scores, so a new batch costs a few sweeps, not a cold
//!   solve;
//! - the lazy-walk constant is the largest out-weight (times a small
//!   margin for aperiodicity) rather than the max degree. Any uniform
//!   constant gives the same stationary distribution — the balance
//!   equations `pi_i * sum_j w_ij = sum_j pi_j * w_ji` do not contain it —
//!   but the tighter one mixes about twice as fast;
//! - convergence is judged on *relative* change per item, because with
//!   thousands of items the tail scores are far below any absolute L1
//!   tolerance and their order would otherwise never settle.
//!
//! Disconnected graphs need no special casing: the walk conserves mass
//! per component, so starting uniform each component keeps mass
//! proportional to its size and is ranked on its own induced subgraph —
//! the same thing `rank_groups` computed explicitly.

use crate::votelog::{pair_key, Vote};
use std::collections::HashMap;

pub struct Ranker {
    n: usize,
    /// pair key -> index into `pairs`
    index: HashMap<u64, u32>,
    /// (lo, hi, summed share of lo, summed share of hi)
    pairs: Vec<(u32, u32, f32, f32)>,
    degree: Vec<u32>,
    scores: Vec<f64>,
    next: Vec<f64>,
    // CSR over directed normalized edges
    dirty: bool,
    row: Vec<u32>,
    col: Vec<u32>,
    w: Vec<f32>,
    out_sum: Vec<f32>,
    scale: f64,
}

impl Ranker {
    pub fn new(n: usize) -> Self {
        Ranker {
            n,
            index: HashMap::new(),
            pairs: Vec::new(),
            degree: vec![0; n],
            scores: vec![1.0 / n.max(1) as f64; n],
            next: vec![0.0; n],
            dirty: true,
            row: vec![0; n + 1],
            col: Vec::new(),
            w: Vec::new(),
            out_sum: vec![0.0; n],
            scale: 1.0,
        }
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn pair_count(&self) -> usize {
        self.pairs.len()
    }

    pub fn has_pair(&self, a: u32, b: u32) -> bool {
        self.index.contains_key(&pair_key(a, b))
    }

    /// Distinct opponents each item has faced.
    pub fn degree(&self) -> &[u32] {
        &self.degree
    }

    pub fn scores(&self) -> &[f64] {
        &self.scores
    }

    /// Record one vote. Out-of-range or self votes are ignored.
    pub fn add_vote(&mut self, v: Vote) {
        let (a, b) = (v.a as usize, v.b as usize);
        if a >= self.n || b >= self.n || a == b || !v.share_a.is_finite() {
            return;
        }
        let sa = v.share_a.clamp(0.0, 1.0);
        let sb = 1.0 - sa;
        let (lo, hi, slo, shi) = if v.a < v.b { (v.a, v.b, sa, sb) } else { (v.b, v.a, sb, sa) };
        match self.index.get(&pair_key(lo, hi)) {
            Some(&i) => {
                let p = &mut self.pairs[i as usize];
                p.2 += slo;
                p.3 += shi;
            }
            None => {
                self.index.insert(pair_key(lo, hi), self.pairs.len() as u32);
                self.pairs.push((lo, hi, slo, shi));
                self.degree[lo as usize] += 1;
                self.degree[hi as usize] += 1;
            }
        }
        self.dirty = true;
    }

    fn rebuild(&mut self) {
        let n = self.n;
        let mut count = vec![0u32; n + 1];
        for &(lo, hi, slo, shi) in &self.pairs {
            // edge hi -> lo carries lo's share, lo -> hi carries hi's.
            if slo > 0.0 {
                count[hi as usize + 1] += 1;
            }
            if shi > 0.0 {
                count[lo as usize + 1] += 1;
            }
        }
        for i in 0..n {
            count[i + 1] += count[i];
        }
        let m = count[n] as usize;
        self.row.clone_from(&count);
        self.col.clear();
        self.col.resize(m, 0);
        self.w.clear();
        self.w.resize(m, 0.0);
        self.out_sum.iter_mut().for_each(|x| *x = 0.0);
        let mut cur = count;
        for &(lo, hi, slo, shi) in &self.pairs {
            let total = slo + shi;
            if total <= 0.0 {
                continue;
            }
            if slo > 0.0 {
                let k = cur[hi as usize] as usize;
                cur[hi as usize] += 1;
                self.col[k] = lo;
                self.w[k] = slo / total;
                self.out_sum[hi as usize] += slo / total;
            }
            if shi > 0.0 {
                let k = cur[lo as usize] as usize;
                cur[lo as usize] += 1;
                self.col[k] = hi;
                self.w[k] = shi / total;
                self.out_sum[lo as usize] += shi / total;
            }
        }
        let max_out = self.out_sum.iter().copied().fold(0.0f32, f32::max);
        // 5% slack keeps a self-loop on every node, so the chain is aperiodic.
        self.scale = (max_out as f64 * 1.05).max(1e-9);
        self.dirty = false;
    }

    /// Run the walk from the current scores until the largest relative
    /// per-item change over a sweep drops below `rel_tol`, or `max_iters`
    /// sweeps. Returns the number of sweeps run.
    pub fn solve(&mut self, max_iters: usize, rel_tol: f64) -> usize {
        if self.n < 2 || self.pairs.is_empty() {
            return 0;
        }
        if self.dirty {
            self.rebuild();
        }
        let n = self.n;
        let inv = 1.0 / self.scale;
        let mut iters = 0;
        while iters < max_iters {
            iters += 1;
            let next = &mut self.next;
            for i in 0..n {
                next[i] = self.scores[i] * (1.0 - self.out_sum[i] as f64 * inv);
            }
            for i in 0..n {
                let s = self.scores[i] * inv;
                let (lo, hi) = (self.row[i] as usize, self.row[i + 1] as usize);
                for k in lo..hi {
                    next[self.col[k] as usize] += s * self.w[k] as f64;
                }
            }
            let mut worst = 0.0f64;
            for i in 0..n {
                let (old, new) = (self.scores[i], next[i]);
                let rel = (new - old).abs() / old.max(1e-300);
                if rel > worst {
                    worst = rel;
                }
            }
            std::mem::swap(&mut self.scores, &mut self.next);
            if worst < rel_tol {
                break;
            }
        }
        let sum: f64 = self.scores.iter().sum();
        if sum.is_finite() && sum > 0.0 {
            for s in &mut self.scores {
                *s /= sum;
            }
        }
        iters
    }

    /// Item indices best-first (ties broken by index).
    pub fn order(&self) -> Vec<u32> {
        let mut o: Vec<u32> = (0..self.n as u32).collect();
        o.sort_by(|&a, &b| {
            self.scores[b as usize]
                .partial_cmp(&self.scores[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        o
    }

    /// Connected-component id per item (voted pairs only; unvoted items
    /// are singletons) and the number of components.
    pub fn components(&self) -> (Vec<u32>, usize) {
        let n = self.n;
        let mut parent: Vec<u32> = (0..n as u32).collect();
        fn find(p: &mut [u32], mut x: u32) -> u32 {
            while p[x as usize] != x {
                p[x as usize] = p[p[x as usize] as usize];
                x = p[x as usize];
            }
            x
        }
        for &(lo, hi, _, _) in &self.pairs {
            let (ra, rb) = (find(&mut parent, lo), find(&mut parent, hi));
            if ra != rb {
                parent[ra.max(rb) as usize] = ra.min(rb);
            }
        }
        let mut ids = vec![u32::MAX; n];
        let mut count = 0u32;
        let mut out = vec![0u32; n];
        for i in 0..n as u32 {
            let r = find(&mut parent, i) as usize;
            if ids[r] == u32::MAX {
                ids[r] = count;
                count += 1;
            }
            out[i as usize] = ids[r];
        }
        (out, count as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vote(a: u32, b: u32, share_a: f32) -> Vote {
        Vote { a, b, share_a, round: 0 }
    }

    #[test]
    fn winner_ranks_first() {
        let mut r = Ranker::new(2);
        r.add_vote(vote(0, 1, 0.9));
        r.solve(10_000, 1e-10);
        assert_eq!(r.order(), vec![0, 1]);
        // stationary distribution of the two-state chain is exactly the shares
        assert!((r.scores()[0] - 0.9).abs() < 1e-6, "{:?}", r.scores());
    }

    #[test]
    fn three_way_chain_orders_correctly() {
        let mut r = Ranker::new(3);
        r.add_vote(vote(1, 0, 0.67));
        r.add_vote(vote(2, 1, 0.67));
        r.solve(10_000, 1e-10);
        assert_eq!(r.order(), vec![2, 1, 0]);
    }

    #[test]
    fn components_keep_their_own_mass() {
        let mut r = Ranker::new(5);
        r.add_vote(vote(0, 1, 0.75));
        r.add_vote(vote(2, 3, 0.75));
        r.solve(10_000, 1e-10);
        let (_, k) = r.components();
        assert_eq!(k, 3);
        let s = r.scores();
        assert!((s[0] + s[1] - 0.4).abs() < 1e-9);
        assert!((s[4] - 0.2).abs() < 1e-9);
        assert!(s[0] > s[1] && s[2] > s[3]);
    }

    #[test]
    fn incremental_matches_cold_solve() {
        let votes = [vote(0, 1, 0.8), vote(1, 2, 0.6), vote(2, 3, 0.7), vote(3, 0, 0.2), vote(0, 2, 0.9)];
        let mut warm = Ranker::new(4);
        for v in votes {
            warm.add_vote(v);
            warm.solve(10_000, 1e-12);
        }
        let mut cold = Ranker::new(4);
        for v in votes {
            cold.add_vote(v);
        }
        cold.solve(10_000, 1e-12);
        for i in 0..4 {
            assert!((warm.scores()[i] - cold.scores()[i]).abs() < 1e-8);
        }
    }

    #[test]
    fn recovers_btl_weights_on_a_dense_graph() {
        // Exact BTL shares on every pair => stationary distribution is the weights.
        let wts = [8.0f64, 4.0, 2.0, 1.0, 1.0];
        let mut r = Ranker::new(5);
        for a in 0..5u32 {
            for b in (a + 1)..5 {
                let s = wts[a as usize] / (wts[a as usize] + wts[b as usize]);
                r.add_vote(vote(a, b, s as f32));
            }
        }
        r.solve(100_000, 1e-12);
        let total: f64 = wts.iter().sum();
        for i in 0..5 {
            assert!((r.scores()[i] - wts[i] / total).abs() < 1e-5, "{:?}", r.scores());
        }
    }
}
