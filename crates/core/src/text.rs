//! Turn a Project Gutenberg plain-text book into a list of sentences.

const ABBREV: &[&str] = &[
    "Mr", "Mrs", "Ms", "Dr", "St", "Col", "Capt", "Messrs", "Esq", "No", "Rev", "Hon", "Lt", "Gen", "Jr", "Sr",
    "vs", "etc", "viz", "Mme", "Mlle", "Prof", "Sergt", "Maj",
];

/// The book body between the Gutenberg START/END markers (or everything,
/// when there are none).
fn body(raw: &str) -> &str {
    let start = raw
        .find("*** START OF")
        .and_then(|i| raw[i..].find('\n').map(|j| i + j + 1))
        .unwrap_or(0);
    let end = raw[start..].find("*** END OF").map(|i| start + i).unwrap_or(raw.len());
    &raw[start..end]
}

fn is_heading_line(line: &str) -> bool {
    let t = line.trim();
    let upper = t.to_uppercase();
    ["CHAPTER", "VOLUME", "BOOK ", "PART ", "CONTENTS", "FINIS", "THE END"].iter().any(|h| upper.starts_with(h))
}

/// Headings, title lines, the table of contents: every line is a heading
/// keyword, or the whole paragraph is short with no sentence punctuation.
fn is_heading_paragraph(lines: &[&str]) -> bool {
    if lines.iter().all(|l| is_heading_line(l)) {
        return true;
    }
    let joined: String = lines.join(" ");
    let t = joined.trim();
    let ends_like_sentence =
        t.trim_end_matches(['”', '’', '"', '\'', ')', '_']).ends_with(['.', '!', '?', '—', ',', ';', ':']);
    t.chars().count() < 60 && !ends_like_sentence
}

/// Paragraphs of running prose, each joined onto one line.
pub fn paragraphs(raw: &str) -> Vec<String> {
    let text = body(raw).replace("\r\n", "\n");
    let mut out = Vec::new();
    let mut cur: Vec<&str> = Vec::new();
    let mut flush = |cur: &mut Vec<&str>| {
        if !cur.is_empty() {
            if !is_heading_paragraph(cur) {
                let joined = cur.iter().map(|l| l.trim()).collect::<Vec<_>>().join(" ");
                out.push(joined.replace('_', ""));
            }
            cur.clear();
        }
    };
    for line in text.lines() {
        if line.trim().is_empty() {
            flush(&mut cur);
        } else {
            cur.push(line);
        }
    }
    flush(&mut cur);
    out
}

fn is_closer(c: char) -> bool {
    matches!(c, '”' | '’' | '"' | '\'' | ')' | ']')
}

fn starts_sentence(c: char) -> bool {
    c.is_uppercase() || c.is_ascii_digit() || matches!(c, '“' | '‘' | '"' | '(' | '[')
}

/// Split one paragraph into sentences. A sentence ends at `.`, `!` or
/// `?` (plus any closing quotes) when what follows is whitespace and
/// then a capital, digit or opening quote — or an em-dash and a capital,
/// Austen's ".—Miss Taylor married." Abbreviations (Mr. Mrs. …) and
/// single initials do not end a sentence; neither does "Oh! yes".
pub fn split_paragraph(p: &str) -> Vec<String> {
    let chars: Vec<char> = p.chars().collect();
    let mut out = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if matches!(c, '.' | '!' | '?') {
            // swallow runs like "?!" or "..." and closing quotes
            let mut j = i + 1;
            while j < chars.len() && matches!(chars[j], '.' | '!' | '?') {
                j += 1;
            }
            while j < chars.len() && is_closer(chars[j]) {
                j += 1;
            }
            let mut k = j;
            while k < chars.len() && chars[k].is_whitespace() {
                k += 1;
            }
            let spaced = k > j;
            let dash = !spaced && k < chars.len() && chars[k] == '—';
            let after = if dash { k + 1 } else { k };
            let boundary = if after >= chars.len() {
                k >= chars.len()
            } else {
                (spaced || dash) && starts_sentence(chars[after]) && !(dash && !chars[after].is_uppercase())
            };
            let abbrev = c == '.' && {
                let mut s = i;
                while s > start && chars[s - 1].is_alphabetic() {
                    s -= 1;
                }
                let word: String = chars[s..i].iter().collect();
                ABBREV.contains(&word.as_str()) || (word.chars().count() == 1 && word.chars().all(|ch| ch.is_uppercase()) && word != "I")
            };
            if boundary && !abbrev {
                push(&mut out, &chars[start..j]);
                start = after.min(chars.len());
                i = start;
                continue;
            }
            i = j;
            continue;
        }
        i += 1;
    }
    push(&mut out, &chars[start..]);
    out
}

fn push(out: &mut Vec<String>, chars: &[char]) {
    let s: String = chars.iter().collect();
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if s.chars().any(|c| c.is_alphabetic()) {
        out.push(s);
    }
}

/// Every distinct sentence of the book, in book order (exact repeats
/// such as a second “Yes.” keep only their first occurrence, so each
/// item being ranked is unique).
pub fn sentences(raw: &str) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for p in paragraphs(raw) {
        for s in split_paragraph(&p) {
            if seen.insert(s.clone()) {
                out.push(s);
            }
        }
    }
    out
}

const BIBLE_BOOKS: [&str; 66] = [
    "Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua", "Judges", "Ruth", "1 Samuel", "2 Samuel",
    "1 Kings", "2 Kings", "1 Chronicles", "2 Chronicles", "Ezra", "Nehemiah", "Esther", "Job", "Psalms", "Proverbs",
    "Ecclesiastes", "Song of Solomon", "Isaiah", "Jeremiah", "Lamentations", "Ezekiel", "Daniel", "Hosea", "Joel",
    "Amos", "Obadiah", "Jonah", "Micah", "Nahum", "Habakkuk", "Zephaniah", "Haggai", "Zechariah", "Malachi",
    "Matthew", "Mark", "Luke", "John", "Acts", "Romans", "1 Corinthians", "2 Corinthians", "Galatians", "Ephesians",
    "Philippians", "Colossians", "1 Thessalonians", "2 Thessalonians", "1 Timothy", "2 Timothy", "Titus", "Philemon",
    "Hebrews", "James", "1 Peter", "2 Peter", "1 John", "2 John", "3 John", "Jude", "Revelation",
];

/// One verse of a chapter:verse numbered text.
#[derive(Debug, Clone, PartialEq)]
pub struct Verse {
    /// "Genesis 1:1"
    pub label: String,
    /// "Old Testament" / "New Testament" (empty when the text is not a 66-book Bible)
    pub group: String,
    pub text: String,
}

/// Parse a "chapter:verse text" book — the layout of Project Gutenberg's
/// King James Bible — into verses. Markers may sit mid-line. A new book
/// begins wherever the numbering returns to 1:1; with exactly 66 books
/// they get their usual names and a testament, otherwise "Book N".
pub fn verses(raw: &str) -> Vec<Verse> {
    let text = body(raw).replace("\r\n", "\n");
    let chars: Vec<char> = text.chars().collect();
    // (chapter, verse, start of text, start of marker)
    let mut marks: Vec<(u32, u32, usize, usize)> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let at_word_start = i == 0 || !chars[i - 1].is_alphanumeric() && chars[i - 1] != ':';
        if at_word_start && chars[i].is_ascii_digit() {
            let mut j = i;
            while j < chars.len() && chars[j].is_ascii_digit() {
                j += 1;
            }
            if j < chars.len() && chars[j] == ':' {
                let mut k = j + 1;
                while k < chars.len() && chars[k].is_ascii_digit() {
                    k += 1;
                }
                if k > j + 1 && k < chars.len() && chars[k].is_whitespace() {
                    let num = |a: usize, b: usize| chars[a..b].iter().collect::<String>().parse::<u32>().unwrap_or(0);
                    // chapters and verses count from 1; "3:00" is a time, not a marker
                    if num(i, j) > 0 && num(j + 1, k) > 0 {
                        marks.push((num(i, j), num(j + 1, k), k, i));
                        i = k;
                        continue;
                    }
                }
            }
            i = j.max(i + 1);
            continue;
        }
        i += 1;
    }
    let mut out = Vec::new();
    let mut book = 0usize;
    let mut books_of: Vec<usize> = Vec::new();
    for (m, &(ch, vs, start, _)) in marks.iter().enumerate() {
        if ch == 1 && vs == 1 {
            book += 1;
        }
        let end = marks.get(m + 1).map(|n| n.3).unwrap_or(chars.len());
        let mut body: String = chars[start..end].iter().collect();
        // A book's last verse runs into the next book's heading: stop at the paragraph break.
        if let Some(cut) = body.find("\n\n") {
            body.truncate(cut);
        }
        let body = body.split_whitespace().collect::<Vec<_>>().join(" ");
        if body.is_empty() {
            continue;
        }
        books_of.push(book.max(1) - 1);
        out.push(Verse { label: format!("{ch}:{vs}"), group: String::new(), text: body });
    }
    let bible = book == BIBLE_BOOKS.len();
    for (v, &b) in out.iter_mut().zip(&books_of) {
        if bible {
            v.label = format!("{} {}", BIBLE_BOOKS[b], v.label);
            v.group = if b < 39 { "Old Testament" } else { "New Testament" }.to_string();
        } else {
            v.label = format!("Book {} {}", b + 1, v.label);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_abbreviations_and_interjections_together() {
        let s = split_paragraph("Mr. Weston was a man of character. “Oh! yes,” said Emma. Was it so? It was.");
        assert_eq!(
            s,
            vec!["Mr. Weston was a man of character.", "“Oh! yes,” said Emma.", "Was it so?", "It was."]
        );
    }

    #[test]
    fn splits_at_period_dash() {
        let s = split_paragraph("but not at all disagreeable.—Miss Taylor married. It was her loss.");
        assert_eq!(s, vec!["but not at all disagreeable.", "Miss Taylor married.", "It was her loss."]);
    }

    #[test]
    fn quotes_close_with_the_sentence() {
        let s = split_paragraph("“I do not know.” “But I do,” said he.");
        assert_eq!(s, vec!["“I do not know.”", "“But I do,” said he."]);
    }

    #[test]
    fn parses_verses_with_midline_markers_and_book_breaks() {
        let raw = "*** START OF X ***\n\nThe First Book\n\n1:1 In the beginning\nGod created. 1:2 And the earth\nwas void.\n\n2:1 Thus.\n\n\nThe Second Book\n\n1:1 Now these are the names: at 3:00 exactly.\n\n*** END OF X ***";
        let v = verses(raw);
        let got: Vec<(&str, &str)> = v.iter().map(|x| (x.label.as_str(), x.text.as_str())).collect();
        assert_eq!(
            got,
            vec![
                ("Book 1 1:1", "In the beginning God created."),
                ("Book 1 1:2", "And the earth was void."),
                ("Book 1 2:1", "Thus."),
                ("Book 2 1:1", "Now these are the names: at 3:00 exactly."),
            ]
        );
    }

    #[test]
    fn drops_headings_and_gutenberg_frame() {
        let raw = "junk\n*** START OF THE PROJECT GUTENBERG EBOOK 1 ***\n\nEmma\n\nby Jane Austen\n\nContents\n\n CHAPTER I\n CHAPTER II\n\nCHAPTER I\n\nEmma Woodhouse, handsome, clever,\nand rich. She was _happy_.\n\n“Yes.”\n\n“Yes.”\n\nFINIS\n\n*** END OF THE PROJECT GUTENBERG EBOOK 1 ***\nlicense";
        assert_eq!(sentences(raw), vec!["Emma Woodhouse, handsome, clever, and rich.", "She was happy.", "“Yes.”"]);
    }
}
