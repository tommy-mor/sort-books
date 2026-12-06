# sort-books

Rank every sentence of a book by asking a decision model, pair by pair,
"What is your favorite?" — then watch the ranking form.

```sh
echo OPENROUTER_KEY=... > .env
mkdir -p books && curl -L https://www.gutenberg.org/cache/epub/158/pg158.txt -o books/emma.txt
cargo run --release -p sort-books -- run --book books/emma.txt   # judge (resumable)
cargo run --release -p sort-books -- top --run runs/emma          # print the ranking
./build-web.sh                                                    # wasm viewer -> web/pkg
cargo run --release -p sort-books -- serve                        # http://localhost:8080
```

Emma: 8,167 sentences, 24 rounds, 97,992 pairs, 216 requests, 76 seconds, $1.77
on `google/gemini-decision-1`.

No book data is in git: `books/` and `runs/` are ignored. Get the texts from
Project Gutenberg and run them yourself.

The King James Bible by verse (31,102 items, labelled "Genesis 1:1"):

```sh
curl -L https://www.gutenberg.org/cache/epub/10/pg10.txt -o books/kjv.txt
cargo run --release -p sort-books -- run --book books/kjv.txt --unit verses
cargo run --release -p sort-books -- top --run runs/kjv   # ranking, then Old vs New and per-book tables
```

## How it works

`crates/core` (no dependencies, shared by the native sorter and the wasm viewer)

- `text.rs` — Gutenberg text to sentences.
- `pair.rs` — the batch dealer. Grown from `~/programming/resume/src/pair.rs`
  (bridge components first, lowest degree first, never re-deal a pair), but it
  deals a whole **round** at once: a matching, every sentence in at most one
  pair, so the round is independent work. After the graph is connected, pairs
  are drawn from a window around each sentence's current rank; the window
  shrinks ×0.7 a round down to 16 places.
- `ranking.rs` — rank centrality, same walk as `resume/src/ranking.rs`, made
  sparse and incremental (warm-started after each batch).
- `votelog.rs` — `votes.bin`, 16 bytes a vote, append-only.

`crates/sorter` — the `sort-books` binary. One round is cut into requests and
all of them fly at once.

- The Decisions API takes **at most 1000 questions per request** (the server
  says so; the docs don't). Answers are independent of what else is in the
  request.
- Each pair is asked **in both orders** and averaged: the model gives the
  first-listed option about +0.05 regardless of content, as much as a typical
  real preference. So one request settles 500 pairs. `--no-mirror` turns this
  off (1000 pairs a request, half the cost, biased votes).

`crates/viz` — Rust → WebAssembly, drawing with WebGL2. It replays `votes.bin`
(tailing it over HTTP while a run is in flight), re-runs rank centrality in
wasm to snapshot every sentence's rank and score, and draws:

- the n×n grid of pairs as instanced quads, axes in book order or live rank
  order (positions come from a snapshot texture in the vertex shader);
- one line per sentence over time, instanced with no vertex buffers, summed
  into a float buffer and tone-mapped.

Snapshots wrap across texture rows, so item count is not limited by the GPU's
texture width.

## Which denomination are the models?

- `feasts/` — 37 official rankings of Christian feasts (one JSON per list, with the
  authority, section, URL and notes on anything unverified). `analysis/feasts.py`
  turns them into 2:1 pairwise votes and merges them with rank centrality
  (`feasts/_merged.json`).
- `scripts/feasts.sh` has six decision models rank the 51 shared feasts, unhinted and
  as eight denominational personas; `analysis/feastmodels.py` scores them against
  each church's list.
- `scripts/denoms.sh` has every model answer one shared schedule of New Testament
  verse pairs (`--pairs-from`) unhinted, as each persona, and as an atheist;
  `analysis/denoms.py` compares them pair by pair.

Analysis scripts run from the repo root: `uv run --with numpy --with scipy python analysis/denoms.py`.
