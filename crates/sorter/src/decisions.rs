//! OpenRouter Decisions client, batched.
//!
//! `~/programming/resume/src/decisions.rs` asks one `choice` question per
//! HTTP call. The endpoint accepts a whole map of questions, answered
//! independently (verified: a pair's probabilities are bit-identical
//! whether it travels alone or with 999 others), and rejects more than
//! 1000 per request. So a request here carries up to 1000 questions.
//!
//! Each pair is asked **twice, mirrored** — once as (a, b) and once as
//! (b, a) — and the two answers are averaged. Measured on Emma with
//! "What is your favorite?", `google/gemini-decision-1` gives the
//! first-listed option about +0.05 probability regardless of content,
//! which is as large as the typical preference itself; mirroring cancels
//! it exactly. One request therefore settles up to 500 pairs.

use serde_json::{json, Map, Value};
use std::time::Duration;

const ENDPOINT: &str = "https://openrouter.ai/api/alpha/decisions";
pub const DEFAULT_MODEL: &str = "google/gemini-decision-1";
/// Largest any provider accepts: Gemini says "must have between 1 and 1000 questions".
pub const MAX_QUESTIONS: usize = 1000;
const MAX_ATTEMPTS: u32 = 6;

#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    key: String,
    pub model: String,
    pub prompt: String,
    pub mirror: bool,
    /// Questions per request. Gemini and Jev take 1000; other providers
    /// cap lower (OpenAI 200, Liquid 128, Microsoft 64, …).
    pub max_questions: usize,
}

/// One judged pair: `share_a` in (0, 1) for the pair's first item.
pub struct Judged {
    pub a: u32,
    pub b: u32,
    pub share_a: f32,
}

#[derive(Default)]
pub struct BatchResult {
    pub judged: Vec<Judged>,
    pub refused: usize,
    /// Pairs the provider's content filter would not accept at all.
    pub blocked: Vec<(u32, u32)>,
    pub cost: f64,
    pub input_tokens: u64,
    pub requests: u32,
}

enum Failure {
    /// Too large for the model/endpoint: split the batch and retry halves.
    TooLarge(String),
    /// The provider's content filter rejected the whole request because of
    /// something in it. Bisect to find the offending pair and drop only that.
    Blocked,
    Fatal(String),
}

impl Client {
    pub fn from_env(model: &str, prompt: &str, mirror: bool, max_questions: usize) -> Result<Self, String> {
        let _ = dotenvy::dotenv();
        let key = std::env::var("OPENROUTER_KEY")
            .or_else(|_| std::env::var("OPENROUTER_API_KEY"))
            .ok()
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
            .ok_or("OPENROUTER_KEY is not set (environment or .env)")?;
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(180))
            .build()
            .map_err(|e| format!("build HTTP client: {e}"))?;
        Ok(Client { http, key, model: model.to_string(), prompt: prompt.to_string(), mirror, max_questions: max_questions.clamp(2, MAX_QUESTIONS) })
    }

    pub fn pairs_per_request(&self) -> usize {
        if self.mirror {
            self.max_questions / 2
        } else {
            self.max_questions
        }
    }

    /// Judge a batch of pairs, splitting it if the server says it is too
    /// big or its content filter blocks it. Refused, unanswered and
    /// blocked pairs are reported, not fatal.
    pub async fn judge(&self, items: &[String], pairs: Vec<(u32, u32)>) -> Result<BatchResult, String> {
        let mut out = BatchResult::default();
        let mut stack = vec![pairs];
        while let Some(batch) = stack.pop() {
            if batch.is_empty() {
                continue;
            }
            match self.request(items, &batch, &mut out).await {
                Ok(()) => {}
                Err(Failure::TooLarge(why)) if batch.len() > 1 => {
                    eprintln!("  batch of {} pairs too large ({why}); splitting", batch.len());
                    let mid = batch.len() / 2;
                    stack.push(batch[mid..].to_vec());
                    stack.push(batch[..mid].to_vec());
                }
                Err(Failure::Blocked) if batch.len() > 1 => {
                    let mid = batch.len() / 2;
                    stack.push(batch[mid..].to_vec());
                    stack.push(batch[..mid].to_vec());
                }
                Err(Failure::Blocked) => out.blocked.push(batch[0]),
                Err(Failure::TooLarge(why)) | Err(Failure::Fatal(why)) => return Err(why),
            }
        }
        Ok(out)
    }

    fn question(&self, first: &str, second: &str) -> Value {
        json!({
            "type": "choice",
            "instructions": self.prompt,
            "criteria": { "a": first, "b": second }
        })
    }

    async fn request(&self, items: &[String], pairs: &[(u32, u32)], out: &mut BatchResult) -> Result<(), Failure> {
        let mut questions = Map::new();
        for (i, &(a, b)) in pairs.iter().enumerate() {
            let (sa, sb) = (&items[a as usize], &items[b as usize]);
            questions.insert(format!("f{i}"), self.question(sa, sb));
            if self.mirror {
                questions.insert(format!("r{i}"), self.question(sb, sa));
            }
        }
        let body = json!({ "model": self.model, "state": {}, "questions": questions });

        let mut attempt = 0;
        let v: Value = loop {
            attempt += 1;
            let sent = self
                .http
                .post(ENDPOINT)
                .bearer_auth(&self.key)
                .header("X-Title", "sort-books")
                .json(&body)
                .send()
                .await;
            let retry_after = match sent {
                Ok(resp) => {
                    let status = resp.status();
                    let retry_after = resp
                        .headers()
                        .get("retry-after")
                        .and_then(|h| h.to_str().ok())
                        .and_then(|s| s.parse::<f64>().ok());
                    let text = resp.text().await.unwrap_or_default();
                    if status.is_success() {
                        match serde_json::from_str::<Value>(&text) {
                            Ok(v) => break v,
                            Err(e) => {
                                if attempt >= MAX_ATTEMPTS {
                                    return Err(Failure::Fatal(format!("response is not JSON: {e}")));
                                }
                                None
                            }
                        }
                    } else {
                        let brief: String = text.chars().take(400).collect();
                        let code = status.as_u16();
                        let lower = text.to_lowercase();
                        if code == 400 && (lower.contains("prohibited_content") || lower.contains("input blocked")) {
                            return Err(Failure::Blocked);
                        }
                        if code == 413
                            || (code == 400
                                && (lower.contains("token") || lower.contains("too large") || lower.contains("context")))
                        {
                            return Err(Failure::TooLarge(format!("HTTP {code}: {brief}")));
                        }
                        // 429 rate limit, 402 in-flight budget, 5xx upstream: back off and retry.
                        let retryable = matches!(code, 402 | 408 | 429) || code >= 500;
                        if !retryable || attempt >= MAX_ATTEMPTS {
                            return Err(Failure::Fatal(format!("decisions API HTTP {code}: {brief}")));
                        }
                        eprintln!("  HTTP {code}, retry {attempt}/{MAX_ATTEMPTS}");
                        retry_after
                    }
                }
                Err(e) => {
                    if attempt >= MAX_ATTEMPTS {
                        return Err(Failure::Fatal(format!("decisions request failed: {e}")));
                    }
                    eprintln!("  request error ({e}), retry {attempt}/{MAX_ATTEMPTS}");
                    None
                }
            };
            let backoff = retry_after.unwrap_or(0.5 * 2f64.powi(attempt as i32)).min(30.0);
            tokio::time::sleep(Duration::from_secs_f64(backoff)).await;
        };

        out.requests += 1;
        if let Some(u) = v.get("usage") {
            out.cost += u.get("cost").and_then(Value::as_f64).unwrap_or(0.0);
            out.input_tokens += u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
        }
        let answers = v
            .get("answers")
            .and_then(Value::as_object)
            .ok_or_else(|| Failure::Fatal(format!("response missing answers: {}", brief(&v))))?;
        // Probability that the *first-listed* option wins, if answered.
        let p_first = |key: &str| -> Option<f64> {
            let ans = answers.get(key)?;
            if ans.get("type").and_then(Value::as_str) != Some("choice") {
                return None;
            }
            let probs = ans.get("probabilities")?;
            let (pa, pb) = (probs.get("a")?.as_f64()?, probs.get("b")?.as_f64()?);
            let sum = pa + pb;
            (pa.is_finite() && pb.is_finite() && sum > 0.0).then(|| pa / sum)
        };
        for (i, &(a, b)) in pairs.iter().enumerate() {
            let forward = p_first(&format!("f{i}"));
            let share = if self.mirror {
                match (forward, p_first(&format!("r{i}"))) {
                    (Some(f), Some(r)) => Some((f + (1.0 - r)) / 2.0),
                    _ => None,
                }
            } else {
                forward
            };
            match share {
                // Clamp as resume does: a zero share would cut the pair's flow.
                Some(s) => out.judged.push(Judged { a, b, share_a: s.clamp(0.01, 0.99) as f32 }),
                None => out.refused += 1,
            }
        }
        Ok(())
    }
}

fn brief(v: &Value) -> String {
    v.to_string().chars().take(400).collect()
}
