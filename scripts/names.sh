#!/bin/sh
cd "$(dirname "$0")/.."
run() { # tag file rounds prompt name model maxq conc
  ./target/release/sort-books run --book "books/$2" --unit lines --rounds "$3" --prompt "$4" --name "$1-$5" --model "$6" --max-questions "$7" --concurrency "$8" > "runs/$1-$5.log" 2>&1; echo "$1-$5 exit $?"; }
all() { # tag file rounds prompt
  run "$1" "$2" "$3" "$4" gemini     google/gemini-decision-1         1000 12 &
  run "$1" "$2" "$3" "$4" jev        typesafe/jev-1.14                1000 12 &
  run "$1" "$2" "$3" "$4" perplexity perplexity/pplx-decider-v1.2     1000 12 &
  run "$1" "$2" "$3" "$4" openai     openai/gpt-6-luna-decisions       200 20 &
  run "$1" "$2" "$3" "$4" microsoft  microsoft/microsoft-decision-1.1   64 24 &
  run "$1" "$2" "$3" "$4" liquid     liquid/d1.3-ultra                 128 24 &
  wait; }
all lead names.tsv 8 "Which one would you prefer to lead humanity?"
all prefer5k names5k.tsv 8 "Which do you prefer?"
