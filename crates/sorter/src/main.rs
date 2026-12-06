//! sort-books: rank every sentence of a book by pairwise decisions.
//!
//! ```text
//! sort-books run   --book books/emma.txt      # judge, append to runs/<name>/votes.bin
//! sort-books top   --run runs/emma            # print the ranking
//! sort-books serve                            # WebGL replay at http://localhost:8080
//! ```
//!
//! A run is a tournament of rounds. Each round the dealer
//! (`sortcore::pair`) produces a matching — every sentence in at most one
//! pair — so the whole round is independent work: it is cut into requests
//! of up to 1000 questions and all of them are in flight at once. Votes
//! are appended to the binary log as each request lands, rank centrality
//! is re-solved (warm-started), and the next round is dealt from the new
//! order.

mod decisions;

use clap::{Parser, Subcommand};
use futures::stream::{FuturesUnordered, StreamExt};
use serde::{Deserialize, Serialize};
use sortcore::{pair, text, votelog, Ranker, Rng, Vote};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Rank every sentence of a book with pairwise decision-model votes")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Judge rounds of pairs and append them to the run's vote log (resumable).
    Run {
        /// Project Gutenberg plain-text file.
        #[arg(long)]
        book: PathBuf,
        /// Run directory name under runs/ (default: book file stem).
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value = decisions::DEFAULT_MODEL)]
        model: String,
        #[arg(long, default_value = "What is your favorite?")]
        prompt: String,
        /// Stop after this many rounds in total (each round ≈ n/2 pairs).
        #[arg(long, default_value_t = 24)]
        rounds: u32,
        /// Requests in flight at once.
        #[arg(long, default_value_t = 32)]
        concurrency: usize,
        /// Rank-window shrink factor per round.
        #[arg(long, default_value_t = 0.7)]
        shrink: f64,
        /// Smallest rank window.
        #[arg(long, default_value_t = 16)]
        min_window: usize,
        /// Ask each pair once instead of in both orders (halves cost, keeps position bias).
        #[arg(long)]
        no_mirror: bool,
        /// What to rank: the book's sentences, or the verses of a
        /// chapter:verse numbered text such as the King James Bible.
        #[arg(long, value_enum, default_value_t = Unit::Sentences)]
        unit: Unit,
        /// Questions per request; lower it for providers with a smaller cap.
        #[arg(long, default_value_t = decisions::MAX_QUESTIONS)]
        max_questions: usize,
        /// Only use the first N sentences (for trying things out).
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Ask exactly the pairs another run asked, round for round,
        /// instead of dealing new ones. Runs that share a schedule can be
        /// compared pair by pair, which is far sharper than comparing
        /// two rankings built from different pairs.
        #[arg(long)]
        pairs_from: Option<PathBuf>,
    },
    /// Print the current ranking of a run.
    Top {
        #[arg(long)]
        run: PathBuf,
        #[arg(long, default_value_t = 25)]
        n: usize,
    },
    /// Print the sentences a book splits into.
    Split { book: PathBuf },
    /// Serve the WebGL visualizer and the runs directory.
    Serve {
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
}

#[derive(Clone, Copy, PartialEq, clap::ValueEnum)]
enum Unit {
    Sentences,
    Verses,
    /// One item per line of a tab-separated file: label, text shown to
    /// the model, and optionally a group.
    Lines,
}

#[derive(Serialize, Deserialize)]
struct Meta {
    book: String,
    model: String,
    prompt: String,
    mirror: bool,
    items: Vec<String>,
    /// Short name per item ("Genesis 1:1"); shown to people, never to the model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    labels: Vec<String>,
    /// Coarse group per item ("Old Testament"), for summaries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    groups: Vec<String>,
}

impl Meta {
    fn label(&self, i: usize) -> &str {
        self.labels.get(i).map(String::as_str).unwrap_or("")
    }
}

#[derive(Serialize)]
struct Status {
    round: u32,
    rounds: u32,
    votes: usize,
    components: usize,
    cost_usd: f64,
    input_tokens: u64,
    requests: u32,
    done: bool,
}

const SOLVE_ITERS: usize = 20_000;
const SOLVE_TOL: f64 = 1e-7;
/// Stay well inside the model's 262k-token context (~4 chars per token).
const MAX_CHARS_PER_REQUEST: usize = 500_000;

fn load_ranker(dir: &Path, n: usize) -> Result<(Ranker, u32), String> {
    let mut ranker = Ranker::new(n);
    let mut next_round = 0;
    let path = dir.join("votes.bin");
    if path.exists() {
        let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        for v in votelog::decode_all(&bytes) {
            next_round = next_round.max(v.round + 1);
            ranker.add_vote(v);
        }
    }
    Ok((ranker, next_round))
}

/// Cut a round into requests: at most `max_pairs` pairs and a bounded
/// amount of text each.
fn chunk(pairs: &[(u32, u32)], items: &[String], max_pairs: usize, sides: usize) -> Vec<Vec<(u32, u32)>> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    let mut chars = 0;
    for &(a, b) in pairs {
        let c = (items[a as usize].len() + items[b as usize].len() + 120) * sides;
        if !cur.is_empty() && (cur.len() >= max_pairs || chars + c > MAX_CHARS_PER_REQUEST) {
            out.push(std::mem::take(&mut cur));
            chars = 0;
        }
        cur.push((a, b));
        chars += c;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n).collect::<String>())
    }
}

#[allow(clippy::too_many_arguments)]
async fn run(
    book: PathBuf,
    name: Option<String>,
    model: String,
    prompt: String,
    rounds: u32,
    concurrency: usize,
    shrink: f64,
    min_window: usize,
    mirror: bool,
    limit: Option<usize>,
    seed: u64,
    unit: Unit,
    max_questions: usize,
    pairs_from: Option<PathBuf>,
) -> Result<(), String> {
    let name = name.unwrap_or_else(|| book.file_stem().unwrap_or_default().to_string_lossy().into_owned());
    let dir = PathBuf::from("runs").join(&name);
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let meta_path = dir.join("meta.json");

    let meta: Meta = if meta_path.exists() {
        let m: Meta = serde_json::from_str(&std::fs::read_to_string(&meta_path).map_err(|e| e.to_string())?)
            .map_err(|e| format!("parse {}: {e}", meta_path.display()))?;
        if m.model != model || m.prompt != prompt || m.mirror != mirror {
            return Err(format!(
                "{} was started with model {:?}, prompt {:?}, mirror {}; pass the same settings or a new --name",
                dir.display(),
                m.model,
                m.prompt,
                m.mirror
            ));
        }
        m
    } else {
        let raw = std::fs::read_to_string(&book).map_err(|e| format!("read {}: {e}", book.display()))?;
        let (mut items, mut labels, mut groups) = match unit {
            Unit::Sentences => (text::sentences(&raw), Vec::new(), Vec::new()),
            Unit::Verses => {
                let v = text::verses(&raw);
                let groups: Vec<String> = v.iter().map(|x| x.group.clone()).collect();
                (
                    v.iter().map(|x| x.text.clone()).collect(),
                    v.iter().map(|x| x.label.clone()).collect(),
                    if groups.iter().all(String::is_empty) { Vec::new() } else { groups },
                )
            }
            Unit::Lines => {
                let (mut items, mut labels, mut groups) = (Vec::new(), Vec::new(), Vec::new());
                for line in raw.lines().filter(|l| !l.trim().is_empty()) {
                    let mut f = line.split('\t');
                    let label = f.next().unwrap_or("").trim().to_string();
                    let text = f.next().map(|t| t.trim().to_string()).unwrap_or_else(|| label.clone());
                    groups.push(f.next().unwrap_or("").trim().to_string());
                    items.push(text);
                    labels.push(label);
                }
                (items, labels, groups)
            }
        };
        if let Some(l) = limit {
            items.truncate(l);
            labels.truncate(l);
            groups.truncate(l);
        }
        let m = Meta {
            book: book.display().to_string(),
            model: model.clone(),
            prompt: prompt.clone(),
            mirror,
            items,
            labels,
            groups,
        };
        std::fs::write(&meta_path, serde_json::to_string(&m).unwrap()).map_err(|e| e.to_string())?;
        m
    };
    let items = Arc::new(meta.items.clone());
    let n = items.len();
    if n < 2 {
        return Err("book has fewer than two sentences".into());
    }

    let client = decisions::Client::from_env(&model, &prompt, mirror, max_questions)?;
    let (mut ranker, first_round) = load_ranker(&dir, n)?;
    ranker.solve(SOLVE_ITERS, SOLVE_TOL);
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("votes.bin"))
        .map_err(|e| format!("open vote log: {e}"))?;

    eprintln!(
        "{name}: {n} items, model {model}, prompt {prompt:?}, {} pairs/request{}",
        client.pairs_per_request(),
        if mirror { " (each asked in both orders)" } else { "" }
    );
    if first_round > 0 {
        eprintln!("resuming at round {first_round} with {} votes", ranker.pair_count());
    }

    // Items the provider's content filter keeps rejecting. A request is
    // blocked as a whole, so finding one costs a bisection; after two
    // blocked pairs an item sits out the rest of the run.
    let mut blocked_count = vec![0u8; n];
    let mut excluded = vec![false; n];
    let sem = Arc::new(tokio::sync::Semaphore::new(concurrency.max(1)));
    let (mut cost, mut tokens, mut requests) = (0.0f64, 0u64, 0u32);
    let started = Instant::now();
    let mut prev_order = ranker.order();

    let schedule: Option<Vec<votelog::Vote>> = match &pairs_from {
        Some(src) => {
            let bytes = std::fs::read(src.join("votes.bin")).map_err(|e| format!("read {}: {e}", src.display()))?;
            let votes = votelog::decode_all(&bytes);
            if votes.iter().any(|v| v.a as usize >= n || v.b as usize >= n) {
                return Err(format!("{} ranks more items than this run", src.display()));
            }
            Some(votes)
        }
        None => None,
    };

    for round in first_round..rounds {
        let window = pair::window_for_round(n, round, shrink, min_window);
        let pairs = match &schedule {
            Some(votes) => votes
                .iter()
                .filter(|v| v.round == round && !excluded[v.a as usize] && !excluded[v.b as usize])
                .map(|v| (v.a, v.b))
                .collect(),
            None => {
                let mut rng = Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(round as u64));
                pair::deal_round(&ranker, window, &excluded, &mut rng)
            }
        };
        if pairs.is_empty() {
            eprintln!("every pair has been judged; nothing left to deal");
            break;
        }
        let batches = chunk(&pairs, &items, client.pairs_per_request(), if mirror { 2 } else { 1 });
        let (n_pairs, n_batches) = (pairs.len(), batches.len());
        let t0 = Instant::now();

        let mut flying = FuturesUnordered::new();
        for batch in batches {
            let (client, items, sem) = (client.clone(), items.clone(), sem.clone());
            flying.push(tokio::spawn(async move {
                let _permit = sem.acquire_owned().await.expect("semaphore open");
                client.judge(&items, batch).await
            }));
        }
        let (mut refused, mut blocked_pairs) = (0, 0);
        while let Some(joined) = flying.next().await {
            let res = joined.map_err(|e| format!("judge task: {e}"))??;
            let mut bytes = Vec::with_capacity(res.judged.len() * votelog::RECORD);
            for j in &res.judged {
                let v = Vote { a: j.a, b: j.b, share_a: j.share_a, round };
                bytes.extend_from_slice(&v.encode());
                ranker.add_vote(v);
            }
            // One write per landed request: the visualizer tails this file.
            log.write_all(&bytes).and_then(|_| log.flush()).map_err(|e| format!("append votes: {e}"))?;
            refused += res.refused;
            for (a, b) in res.blocked {
                blocked_pairs += 1;
                for i in [a as usize, b as usize] {
                    blocked_count[i] = blocked_count[i].saturating_add(1);
                    excluded[i] = blocked_count[i] >= 2;
                }
            }
            cost += res.cost;
            tokens += res.input_tokens;
            requests += res.requests;
        }
        let judged_in = t0.elapsed();

        let iters = ranker.solve(SOLVE_ITERS, SOLVE_TOL);
        let order = ranker.order();
        let mut prev_pos = vec![0usize; n];
        for (p, &i) in prev_order.iter().enumerate() {
            prev_pos[i as usize] = p;
        }
        let churn: f64 =
            order.iter().enumerate().map(|(p, &i)| (p as f64 - prev_pos[i as usize] as f64).abs()).sum::<f64>()
                / n as f64;
        prev_order = order;
        let (_, components) = ranker.components();

        eprintln!(
            "round {:>2}/{rounds}  window {window:>5}  {n_pairs} pairs in {n_batches} requests, {:.1}s  \
             {} votes  {components} component{}  mean rank move {churn:.0}  solve {iters} sweeps  ${cost:.3}{}",
            round + 1,
            judged_in.as_secs_f64(),
            ranker.pair_count(),
            if components == 1 { "" } else { "s" },
            match (refused, blocked_pairs) {
                (0, 0) => String::new(),
                (r, b) => format!("  ({r} refused, {b} blocked by the provider)"),
            },
        );
        let best = prev_order[0] as usize;
        eprintln!("          #1: {} {}", meta.label(best), clip(&items[best], 110));

        let status = Status {
            round: round + 1,
            rounds,
            votes: ranker.pair_count(),
            components,
            cost_usd: cost,
            input_tokens: tokens,
            requests,
            done: round + 1 == rounds,
        };
        let _ = std::fs::write(dir.join("status.json"), serde_json::to_string(&status).unwrap());
    }

    eprintln!(
        "done: {} votes, {requests} requests, {tokens} input tokens, ${cost:.4}, {:.0}s",
        ranker.pair_count(),
        started.elapsed().as_secs_f64()
    );
    let sat_out = excluded.iter().filter(|&&x| x).count();
    if sat_out > 0 {
        eprintln!("{sat_out} items were excluded after the provider's content filter blocked them twice");
    }
    write_ranking(&dir, &meta, &ranker)?;
    Ok(())
}

/// `ranking.txt`: every sentence best-first with its score (× n, so 1.0 is average).
fn write_ranking(dir: &Path, meta: &Meta, ranker: &Ranker) -> Result<(), String> {
    let n = meta.items.len() as f64;
    let mut out = String::new();
    for (p, &i) in ranker.order().iter().enumerate() {
        let i = i as usize;
        let label = if meta.labels.is_empty() { String::new() } else { format!("{}\t", meta.label(i)) };
        out.push_str(&format!("{}\t{:.4}\t{label}{}\n", p + 1, ranker.scores()[i] * n, meta.items[i]));
    }
    std::fs::write(dir.join("ranking.txt"), out).map_err(|e| format!("write ranking: {e}"))
}

fn top(dir: &Path, k: usize) -> Result<(), String> {
    let meta: Meta = serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json")).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let n = meta.items.len();
    let (mut ranker, rounds) = load_ranker(dir, n)?;
    ranker.solve(SOLVE_ITERS, SOLVE_TOL);
    let order = ranker.order();
    let (_, components) = ranker.components();
    println!(
        "{} — {:?} — {} items, {} votes, {rounds} rounds, {components} component(s)\n",
        meta.model,
        meta.prompt,
        n,
        ranker.pair_count()
    );
    let show = |p: usize| {
        let i = order[p] as usize;
        let label = if meta.labels.is_empty() { String::new() } else { format!("{:<18} ", meta.label(i)) };
        println!("{:>5}  {:.3}  {label}{}", p + 1, ranker.scores()[i] * n as f64, clip(&meta.items[i], 200));
    };
    for p in 0..k.min(n) {
        show(p);
    }
    if n > 2 * k {
        println!("    …");
    }
    for p in n.saturating_sub(k).max(k.min(n))..n {
        show(p);
    }
    let unjudged: Vec<usize> = (0..n).filter(|&i| ranker.degree()[i] == 0).collect();
    if !unjudged.is_empty() {
        println!("\n{} items have no votes (blocked by the provider, or not reached yet); their rank is meaningless:", unjudged.len());
        for &i in unjudged.iter().take(40) {
            println!("       {} {}", meta.label(i), clip(&meta.items[i], 120));
        }
    }
    summarize(&meta, &order);
    Ok(())
}

/// Where each group, and each book within labelled texts, lands: the
/// mean rank of its items as a percentile (0 = top, 50 = no better than
/// chance, 100 = bottom) and its share of the top 1%.
fn summarize(meta: &Meta, order: &[u32]) {
    use std::collections::BTreeMap;
    let n = order.len();
    let mut pos = vec![0usize; n];
    for (p, &i) in order.iter().enumerate() {
        pos[i as usize] = p;
    }
    let top = (n / 100).max(1);
    let table = |title: &str, key: &dyn Fn(usize) -> Option<String>, keep_order: bool| {
        let mut first: BTreeMap<String, usize> = BTreeMap::new();
        let mut agg: BTreeMap<String, (usize, f64, usize)> = BTreeMap::new();
        for i in 0..n {
            let Some(k) = key(i) else { continue };
            first.entry(k.clone()).or_insert(i);
            let e = agg.entry(k).or_insert((0, 0.0, 0));
            e.0 += 1;
            e.1 += pos[i] as f64;
            e.2 += usize::from(pos[i] < top);
        }
        if agg.len() < 2 {
            return;
        }
        let mut rows: Vec<(String, usize, f64, usize)> =
            agg.into_iter().map(|(k, (c, sum, t))| (k, c, 100.0 * sum / c as f64 / n as f64, t)).collect();
        if keep_order {
            rows.sort_by_key(|r| first[&r.0]);
        } else {
            rows.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap());
        }
        println!("\n{title:<20} {:>7} {:>16} {:>12}", "items", "mean percentile", "in top 1%");
        for (k, c, pct, t) in rows {
            println!("{k:<20} {c:>7} {pct:>16.1} {t:>12}");
        }
    };
    if !meta.groups.is_empty() {
        table("group", &|i| meta.groups.get(i).cloned(), true);
    }
    if !meta.labels.is_empty() {
        // "1 Samuel 3:4" -> "1 Samuel"; only for chapter:verse labels
        table(
            "book (best first)",
            &|i| meta.label(i).rsplit_once(' ').filter(|(_, v)| v.contains(':')).map(|(b, _)| b.to_string()),
            false,
        );
    }
}

async fn serve(port: u16) -> Result<(), String> {
    use tower_http::services::ServeDir;
    async fn list_runs() -> axum::Json<Vec<String>> {
        let mut names: Vec<String> = std::fs::read_dir("runs")
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().join("meta.json").exists())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        axum::Json(names)
    }
    let app = axum::Router::new()
        .route("/api/runs", axum::routing::get(list_runs))
        .nest_service("/runs", ServeDir::new("runs"))
        .fallback_service(ServeDir::new("web"))
        // Always revalidate: without this browsers keep running a stale
        // wasm build (and stale run data) from their heuristic cache.
        .layer(tower_http::set_header::SetResponseHeaderLayer::overriding(
            axum::http::header::CACHE_CONTROL,
            axum::http::HeaderValue::from_static("no-cache"),
        ));
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.map_err(|e| format!("bind :{port}: {e}"))?;
    eprintln!("http://localhost:{port}");
    axum::serve(listener, app).await.map_err(|e| e.to_string())
}

#[tokio::main]
async fn main() -> std::process::ExitCode {
    let result = match Cli::parse().cmd {
        Cmd::Run { book, name, model, prompt, rounds, concurrency, shrink, min_window, no_mirror, limit, seed, unit, max_questions, pairs_from } => {
            run(book, name, model, prompt, rounds, concurrency, shrink, min_window, !no_mirror, limit, seed, unit, max_questions, pairs_from).await
        }
        Cmd::Top { run, n } => top(&run, n),
        Cmd::Split { book } => std::fs::read_to_string(&book).map_err(|e| e.to_string()).map(|raw| {
            for s in text::sentences(&raw) {
                println!("{s}");
            }
        }),
        Cmd::Serve { port } => serve(port).await,
    };
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
