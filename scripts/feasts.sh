#!/bin/sh
cd "$(dirname "$0")/.."
one() { # tag prompt name model maxq
  ./target/release/sort-books run --book books/feasts.tsv --unit lines --rounds 60 --shrink 1.0 --prompt "$2" --name "feasts-$1-$3" --model "$4" --max-questions "$5" --concurrency 4 > "runs/feasts-$1-$3.log" 2>&1 || echo "feasts-$1-$3 FAILED"; }
model() {
  one own "Which is the more important feast?" "$@"
  one catholic     "Which feast would a Catholic consider more important?" "$@"
  one orthodox     "Which feast would an Eastern Orthodox Christian consider more important?" "$@"
  one anglican     "Which feast would an Anglican consider more important?" "$@"
  one lutheran     "Which feast would a Lutheran consider more important?" "$@"
  one presbyterian "Which feast would a Presbyterian consider more important?" "$@"
  one baptist      "Which feast would a Baptist consider more important?" "$@"
  one methodist    "Which feast would a Methodist consider more important?" "$@"
  one pentecostal  "Which feast would a Pentecostal consider more important?" "$@"; }
model gemini     google/gemini-decision-1         1000 &
model jev        typesafe/jev-1.14                1000 &
model perplexity perplexity/pplx-decider-v1.2     1000 &
model openai     openai/gpt-6-luna-decisions       200 &
model microsoft  microsoft/microsoft-decision-1.1   64 &
model liquid     liquid/d1.3-ultra                 128 &
wait
