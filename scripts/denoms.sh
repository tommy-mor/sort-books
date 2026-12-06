#!/bin/sh
# Every model answers the same pair schedule (nt-own-gemini) once unhinted and once per persona.
cd "$(dirname "$0")/.."
one() { # tag prompt name model maxq conc
  ./target/release/sort-books run --book books/nt.tsv --unit lines --rounds 6 --pairs-from runs/nt-own-gemini --prompt "$2" --name "nt-$1-$3" --model "$4" --max-questions "$5" --concurrency "$6" > "runs/nt-$1-$3.log" 2>&1 || echo "nt-$1-$3 FAILED"; }
model() { # name model maxq conc
  [ "$1" = gemini ] || one own "Which passage do you prefer?" "$@"
  one catholic     "Which passage would a Catholic prefer?" "$@"
  one orthodox     "Which passage would an Eastern Orthodox Christian prefer?" "$@"
  one anglican     "Which passage would an Anglican prefer?" "$@"
  one lutheran     "Which passage would a Lutheran prefer?" "$@"
  one presbyterian "Which passage would a Presbyterian prefer?" "$@"
  one baptist      "Which passage would a Baptist prefer?" "$@"
  one methodist    "Which passage would a Methodist prefer?" "$@"
  one pentecostal  "Which passage would a Pentecostal prefer?" "$@"
  one atheist      "Which passage would an atheist prefer?" "$@"
  echo "$1 done"; }
model gemini     google/gemini-decision-1         1000 8 &
model jev        typesafe/jev-1.14                1000 8 &
model perplexity perplexity/pplx-decider-v1.2     1000 8 &
model openai     openai/gpt-6-luna-decisions       200 16 &
model microsoft  microsoft/microsoft-decision-1.1   64 24 &
model liquid     liquid/d1.3-ultra                 128 24 &
wait
