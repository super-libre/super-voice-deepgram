// SPDX-License-Identifier: GPL-3.0-only
//! Deepgram speech-to-text backend targeting the `super-engine:realtime` world.
//!
//! The component exports both halves of that world:
//!
//! * `wasi:http/incoming-handler` — the Super Voice `/v1` contract
//!   (`docs/protocol/backend/contract.md`), dispatching on method + path. The
//!   component is stateless: the daemon injects the API key as the
//!   `x-voice-secret-deepgram_api_key` request header and the model as
//!   `x-voice-model`, and the component forwards a recording to Deepgram's
//!   transcription API over `wasi:http/outgoing-handler`.
//! * `super-engine:realtime/ws-server` — the realtime WebSocket session
//!   handler. It bridges a consumer WebSocket to Deepgram's live audio API
//!   over the daemon-implemented `super-engine:realtime/ws` import, for live
//!   transcription with previews.
//!
//! The `wit-bindgen` handlers compile only for `wasm32`, in [`mod@component`];
//! the pure helpers build for the host too, so they are unit-tested natively
//! while the component as a whole is exercised by the wasmtime harness in
//! `tests/`.

// Casts are intentional in audio/WAV encoding; doc lint trips on brand names.
#![allow(clippy::cast_possible_truncation, clippy::doc_markdown)]

use std::fmt::Write as _;

// ── pure helpers (host-testable) ────────────────────────────────────────────
// `pub` so the non-test host build that backs the integration harness does not
// flag them as dead code (the wasm handler that calls them is cfg'd out there).

/// Case-insensitive header lookup over `Fields::entries()`.
///
/// `want` is the Super Voice name, `x-voice-…`. A request without it is looked
/// up under its Super STT name, `x-stt-…`: a Super Voice daemon sends every
/// header under both, and a Super STT daemon only under the old one.
#[must_use]
pub fn header(entries: &[(String, Vec<u8>)], want: &str) -> Option<String> {
    let find = |name: &str| {
        entries
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| String::from_utf8_lossy(v).into_owned())
    };
    find(want).or_else(|| {
        let rest = want.strip_prefix("x-voice-")?;
        find(&format!("x-stt-{rest}"))
    })
}

/// The most vocabulary terms sent as keyterms, the number Deepgram's keyterm
/// guide names.
pub const MAX_KEYTERMS: usize = 100;

/// The most UTF-8 bytes of term text sent as keyterms.
///
/// Deepgram's limit is 500 tokens across all keyterms, counted by its own
/// tokenizer, which a client cannot run, so this is measured against it
/// instead. Made-up nine-letter names, the hardest text for it short of
/// strings with no vowels, reached 500 tokens at 76 terms and 684 bytes. At
/// 600 bytes Deepgram took made-up names of six to twelve letters, accented
/// European and Vietnamese names, and Chinese and Japanese names. A hundred
/// real proper nouns and tool names, 772 bytes, also fit, so the budget gives
/// up a little of a long ordinary vocabulary to keep a hard one from being
/// refused.
///
/// The protocol asks a backend to truncate rather than let the request fail,
/// and this is that truncation: a vocabulary past the budget loses its last
/// terms, not all of them.
pub const MAX_KEYTERM_BYTES: usize = 600;

/// The user's vocabulary as Deepgram keyterms.
///
/// `raw_vocabulary` is `x-voice-vocabulary`, a JSON array of strings that the
/// daemon escapes to pure ASCII, so `serde_json` is the whole decode. A
/// keyterm may be a phrase, so each term keeps its words together, with its
/// whitespace collapsed; empty and repeated terms are dropped. The list stops
/// at the first term past [`MAX_KEYTERMS`] or [`MAX_KEYTERM_BYTES`], keeping
/// the user's order. A header that will not parse gives no keyterms rather
/// than failing the request: losing the vocabulary should not lose the
/// recording.
#[must_use]
pub fn keyterms(raw_vocabulary: Option<&str>) -> Vec<String> {
    let terms: Vec<String> = raw_vocabulary
        .and_then(|raw| serde_json::from_str(raw).ok())
        .unwrap_or_default();
    let mut out: Vec<String> = Vec::new();
    let mut bytes = 0;
    for term in &terms {
        let term = term.split_whitespace().collect::<Vec<_>>().join(" ");
        if term.is_empty() || out.contains(&term) {
            continue;
        }
        if out.len() == MAX_KEYTERMS || bytes + term.len() > MAX_KEYTERM_BYTES {
            break;
        }
        bytes += term.len();
        out.push(term);
    }
    out
}

/// Percent-encode a query value: every byte but RFC 3986's unreserved
/// characters, so a space is `%20` and a non-ASCII letter its UTF-8 bytes.
#[must_use]
pub fn query_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for b in value.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(b));
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// The `/v1/listen` path and query for one request.
///
/// The daemon's reserved `auto` language means "detect"; Deepgram's
/// equivalent is its multilingual code-switching mode, `multi`. Other tags,
/// region variants like `es-419` among them, pass through. Each keyterm is a
/// `keyterm` parameter of its own: Deepgram reads a comma inside one as part
/// of the term.
#[must_use]
pub fn listen_path(model: &str, language: Option<&str>, keyterms: &[String]) -> String {
    let mut path = format!("/v1/listen?model={}&smart_format=true", query_escape(model));
    if let Some(lang) = language {
        let lang = if lang == "auto" { "multi" } else { lang };
        let _ = write!(path, "&language={}", query_escape(lang));
    }
    for term in keyterms {
        let _ = write!(path, "&keyterm={}", query_escape(term));
    }
    path
}

/// Split a base URL into `(is_https, authority)` where authority is
/// `host[:port]`. A bare host (no scheme) is treated as HTTPS.
#[must_use]
pub fn parse_base(base: &str) -> (bool, String) {
    if let Some(rest) = base.strip_prefix("https://") {
        (true, rest.trim_end_matches('/').to_string())
    } else if let Some(rest) = base.strip_prefix("http://") {
        (false, rest.trim_end_matches('/').to_string())
    } else {
        (true, base.trim_end_matches('/').to_string())
    }
}

/// Extract the transcript from a Deepgram listen response
/// (`results.channels[0].alternatives[0].transcript`).
///
/// # Errors
/// Returns an error string if the body is not valid JSON or lacks the field.
pub fn parse_transcript(bytes: &[u8]) -> Result<String, String> {
    parse_result(bytes, false).map(|(text, _)| text)
}

/// Extract the transcript from a Deepgram listen response and, when
/// `want_words`, its words lined up with it (see [`align_words`]).
///
/// The words are advisory: a response whose words cannot be lined up with
/// its transcript still gives the transcript, with no words.
///
/// # Errors
/// Returns an error string if the body is not valid JSON or lacks the
/// transcript.
pub fn parse_result(bytes: &[u8], want_words: bool) -> Result<(String, Option<Vec<Word>>), String> {
    let json: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| format!("parse: {e}"))?;
    let alternative = json["results"]["channels"]
        .get(0)
        .and_then(|ch| ch["alternatives"].get(0));
    let text = alternative
        .and_then(|alt| alt["transcript"].as_str())
        .map(String::from)
        .ok_or_else(|| "no_transcript_field".to_string())?;
    let words = if want_words {
        alternative.and_then(|alt| align_words(&text, &alt["words"]))
    } else {
        None
    };
    Ok((text, words))
}

// ── word confidence ─────────────────────────────────────────────────────────

/// Whether a request asks for words: `options.words` on `/v1/transcribe`, or
/// `words` on a realtime `start` frame. Only `true` does. Absent, `false` and
/// anything else do not.
#[must_use]
pub fn wants_words(value: Option<&serde_json::Value>) -> bool {
    matches!(value, Some(serde_json::Value::Bool(true)))
}

/// One word of a transcript, as the Super Voice contract sends it.
///
/// Deepgram gives no per-word alternatives, so a word never carries any.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    /// The word exactly as it appears in the transcript, punctuation attached.
    pub text: String,
    /// Deepgram's own `confidence`, clamped to `[0, 1]`.
    pub confidence: f64,
}

impl Word {
    /// The contract's JSON form: `{text, confidence}`.
    #[must_use]
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({ "text": self.text, "confidence": self.confidence })
    }
}

/// Words as the contract's `words` array.
#[must_use]
pub fn words_json(words: &[Word]) -> serde_json::Value {
    serde_json::Value::Array(words.iter().map(Word::to_json).collect())
}

/// Whether `c` belongs to a script written without spaces between words.
/// A whitespace token of such a transcript is a clause, not a word, and the
/// contract sends no words for it.
fn is_unspaced_script(c: char) -> bool {
    matches!(u32::from(c),
        0x0E00..=0x0EFF   // Thai, Lao
        | 0x1000..=0x109F // Myanmar
        | 0x1780..=0x17FF // Khmer
        | 0x3040..=0x30FF // Hiragana, Katakana
        | 0x3400..=0x4DBF // CJK extension A
        | 0x4E00..=0x9FFF // CJK unified ideographs
        | 0xF900..=0xFAFF // CJK compatibility ideographs
        | 0x20000..=0x3FFFF) // CJK extensions B and on
}

/// Line Deepgram's `words` up with its `transcript`, the way the contract
/// requires: the returned words' texts, in order, are exactly
/// `transcript.split_whitespace()`.
///
/// Each Deepgram word reads as its `punctuated_word` (its `word` when there is
/// none), so punctuation and casing match the transcript. Smart formatting can
/// make the two differ in how they cut the text, and both directions are
/// followed rather than guessed:
///
/// * several Deepgram words whose forms, run together, make one transcript
///   token (`$` and `50` for `$50`) become one word with the **lowest** of
///   their confidences;
/// * one Deepgram word whose form holds a space becomes one word per piece,
///   each with that word's confidence.
///
/// Anything else, such as a transcript token that matches no run of Deepgram
/// words, a missing or non-numeric confidence, or Deepgram words left over,
/// gives `None`: no words for this response, never a guess. A transcript in a
/// script written without spaces (Chinese, Japanese, Thai and their
/// neighbours) also gives `None`. An empty transcript gives no words, `[]`.
#[must_use]
pub fn align_words(transcript: &str, words: &serde_json::Value) -> Option<Vec<Word>> {
    if transcript.chars().any(is_unspaced_script) {
        return None;
    }
    // Every Deepgram word, cut at whitespace into the pieces the transcript
    // could show.
    let mut pieces: Vec<(&str, f64)> = Vec::new();
    for word in words.as_array()? {
        let form = word["punctuated_word"]
            .as_str()
            .or_else(|| word["word"].as_str())?;
        let confidence = word["confidence"].as_f64()?;
        if !confidence.is_finite() {
            return None;
        }
        let confidence = confidence.clamp(0.0, 1.0);
        pieces.extend(form.split_whitespace().map(|piece| (piece, confidence)));
    }

    let mut pieces = pieces.into_iter();
    let mut out = Vec::new();
    for token in transcript.split_whitespace() {
        let mut joined = String::new();
        let mut confidence = 1.0_f64;
        while joined.len() < token.len() {
            let (piece, piece_confidence) = pieces.next()?;
            joined.push_str(piece);
            if !token.starts_with(joined.as_str()) {
                return None;
            }
            confidence = confidence.min(piece_confidence);
        }
        out.push(Word {
            text: token.to_string(),
            confidence,
        });
    }
    // Words the transcript never showed mean the two disagree.
    if pieces.next().is_some() {
        return None;
    }
    Some(out)
}

/// Encode f32 samples as a 16-bit PCM mono WAV.
#[must_use]
pub fn encode_wav(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let bytes_per_sample: u32 = 2;
    let data_len = samples.len() as u32 * bytes_per_sample;
    let mut buf = Vec::with_capacity(44 + data_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_len).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // audio format = PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // channels = mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * bytes_per_sample).to_le_bytes()); // byte rate
    buf.extend_from_slice(&(bytes_per_sample as u16).to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

// ── realtime helpers (pure; host-compiled + unit-tested) ────────────────────

/// What a realtime model's name ends in. Deepgram has one `nova-3` for
/// recordings and live audio alike, so the manifest names its live form
/// `nova-3-realtime` and the upstream is sent the name without the suffix.
pub const REALTIME_SUFFIX: &str = "-realtime";

/// The model name Deepgram knows: the manifest's, less [`REALTIME_SUFFIX`].
#[must_use]
pub fn upstream_model(model: &str) -> &str {
    model.strip_suffix(REALTIME_SUFFIX).unwrap_or(model)
}

/// The live-audio WebSocket URL for one session.
///
/// The batch [`listen_path`] plus what a stream needs: interim results, which
/// are the previews, and the format of the raw audio, PCM16 mono at the
/// session's rate. The consumer contract spells "detect the language" as an
/// absent `language`, so no language is Deepgram's `multi`, as the reserved
/// `auto` is. An `http://` base becomes `ws://`; anything else is `wss://`.
#[must_use]
pub fn stream_url(
    base_url: &str,
    model: &str,
    language: Option<&str>,
    sample_rate: u32,
    keyterms: &[String],
) -> String {
    let (https, authority) = parse_base(base_url);
    let scheme = if https { "wss" } else { "ws" };
    let path = listen_path(model, Some(language.unwrap_or("auto")), keyterms);
    format!(
        "{scheme}://{authority}{path}&interim_results=true&encoding=linear16&sample_rate={sample_rate}&channels=1"
    )
}

/// The message that ends a Deepgram stream: it transcribes the audio it still
/// holds, sends those results and a `Metadata`, and closes.
pub const CLOSE_STREAM: &str = r#"{"type":"CloseStream"}"#;

/// Whether a WebSocket close code ends a session as expected: `1000`, a
/// normal close, or `1005`, a close that carried no code.
#[must_use]
pub fn is_normal_close(code: u16) -> bool {
    matches!(code, 1000 | 1005)
}

/// What the consumer's `start` frame asks for.
#[derive(Debug, PartialEq, Eq)]
pub struct Start {
    /// The rate of the PCM16 audio that follows.
    pub sample_rate: u32,
    /// The language, or none to detect it.
    pub language: Option<String>,
    /// Whether the `done` frame should carry `words`.
    pub words: bool,
}

/// Parse the consumer's `start` frame: `{"type":"start","sample_rate":N,
/// "language":"xx","words":true}`. Requires `type == "start"`;
/// `sample_rate` defaults to 16000; `language` and `words` are optional (see
/// [`wants_words`]).
///
/// # Errors
/// Returns an error string when the JSON is invalid or `type != "start"`.
pub fn parse_start(s: &str) -> Result<Start, String> {
    let v: serde_json::Value =
        serde_json::from_str(s).map_err(|_| "invalid start frame".to_string())?;
    if v.get("type").and_then(serde_json::Value::as_str) != Some("start") {
        return Err("invalid start frame".to_string());
    }
    let sample_rate = v
        .get("sample_rate")
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n > 0)
        .unwrap_or(16000);
    let language = v
        .get("language")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    Ok(Start {
        sample_rate,
        language,
        words: wants_words(v.get("words")),
    })
}

/// `true` if `s` is a JSON object with `type == "stop"`.
#[must_use]
pub fn is_stop(s: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(s)
        .ok()
        .and_then(|v| v.get("type").and_then(|t| t.as_str().map(|t| t == "stop")))
        .unwrap_or(false)
}

/// Consumer `preview` frame: the transcript so far.
#[must_use]
pub fn preview_json(text: &str) -> String {
    serde_json::json!({ "type": "preview", "text": text }).to_string()
}

/// Consumer `done` frame: the final transcript, and its words when the
/// session asked for words and has them.
#[must_use]
pub fn done_json(text: &str, words: Option<&[Word]>) -> String {
    let mut done = serde_json::json!({ "type": "done", "transcription": text });
    if let Some(words) = words {
        done["words"] = words_json(words);
    }
    done.to_string()
}

/// Consumer `error` frame.
#[must_use]
pub fn error_json(msg: &str) -> String {
    serde_json::json!({ "type": "error", "message": msg }).to_string()
}

/// What one message from Deepgram's live audio API means to the session.
///
/// Pure classification, kept here rather than in the wasm-only bridge so the
/// protocol reading is unit-tested on the host. The bridge decides what to
/// send the consumer; this only says what arrived.
#[derive(Debug, PartialEq)]
pub enum UpstreamEvent {
    /// Deepgram's current guess at the audio since the last final result. The
    /// next interim or final result for that audio replaces it.
    Interim(String),
    /// Deepgram's settled transcript of a stretch of audio. It never changes,
    /// and the next results are for the audio after it. Its words, lined up
    /// with the text by [`align_words`], or `None` when they would not line up.
    Final(String, Option<Vec<Word>>),
    /// Deepgram reported a failure, with the best message it gave.
    Error(String),
    /// `Metadata`, `SpeechStarted`, `UtteranceEnd`, an unknown message type,
    /// or a frame that is not JSON. Deepgram may add message types, and an
    /// older backend must keep working, so anything unrecognized is skipped
    /// rather than treated as a failure.
    Ignore,
}

/// Classify one upstream JSON message.
#[must_use]
pub fn classify_upstream_event(s: &str) -> UpstreamEvent {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(s) else {
        return UpstreamEvent::Ignore;
    };
    match v
        .get("type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
    {
        "Results" => {
            let Some(alternative) = v["channel"]["alternatives"].get(0) else {
                return UpstreamEvent::Ignore;
            };
            let Some(text) = alternative["transcript"].as_str() else {
                return UpstreamEvent::Ignore;
            };
            let text = text.trim().to_string();
            if v["is_final"].as_bool() == Some(true) {
                let words = align_words(&text, &alternative["words"]);
                UpstreamEvent::Final(text, words)
            } else {
                UpstreamEvent::Interim(text)
            }
        }
        "Error" => {
            let msg = ["description", "message", "variant"]
                .iter()
                .find_map(|k| v[k].as_str().filter(|m| !m.is_empty()))
                .unwrap_or("upstream error");
            UpstreamEvent::Error(msg.to_string())
        }
        _ => UpstreamEvent::Ignore,
    }
}

/// The transcript of a live session as Deepgram builds it: the final results
/// so far, in order, and the interim guess at the audio after them.
///
/// It keeps each final result's words beside its text. An interim result's
/// words are never kept: the result they belong to is replaced.
#[derive(Debug)]
pub struct Transcript {
    finals: Vec<String>,
    interim: String,
    /// The final results' words, joined in order, or `None` once a final
    /// result's words would not line up with its text.
    words: Option<Vec<Word>>,
}

impl Default for Transcript {
    fn default() -> Self {
        Self {
            finals: Vec::new(),
            interim: String::new(),
            words: Some(Vec::new()),
        }
    }
}

impl Transcript {
    /// Take an interim result. Returns whether the text changed.
    pub fn interim(&mut self, text: String) -> bool {
        if self.interim == text {
            return false;
        }
        self.interim = text;
        true
    }

    /// Take a final result and its words, which replace the interim guess for
    /// its audio. Returns whether the text changed.
    pub fn finalize(&mut self, text: String, words: Option<Vec<Word>>) -> bool {
        let before = self.text();
        self.interim.clear();
        if !text.is_empty() {
            // The finals are joined with a space, so their words simply follow
            // one another.
            match (self.words.as_mut(), words) {
                (Some(all), Some(words)) => all.extend(words),
                _ => self.words = None,
            }
            self.finals.push(text);
        }
        self.text() != before
    }

    /// The words of [`Self::text`], lined up with it, or `None` when they are
    /// not all known: a final result's words did not line up, or an interim
    /// guess, whose words are never kept, is part of the text.
    #[must_use]
    pub fn words(&self) -> Option<&[Word]> {
        if !self.interim.is_empty() {
            return None;
        }
        self.words.as_deref()
    }

    /// The whole transcript: every final result, then the interim one.
    #[must_use]
    pub fn text(&self) -> String {
        self.finals
            .iter()
            .chain(std::iter::once(&self.interim))
            .filter(|t| !t.is_empty())
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(" ")
    }
}

// ── wasi:http + super-engine:realtime component (wasm32 only) ───────────────
#[cfg(target_arch = "wasm32")]
mod component;

#[cfg(test)]
mod tests {
    use super::{
        MAX_KEYTERM_BYTES, MAX_KEYTERMS, Start, Transcript, UpstreamEvent, Word, align_words,
        classify_upstream_event, done_json, encode_wav, error_json, header, is_normal_close,
        is_stop, keyterms, listen_path, parse_base, parse_result, parse_start, parse_transcript,
        preview_json, query_escape, stream_url, upstream_model, wants_words,
    };

    /// A header is found under its `x-voice-` name first, and then under its
    /// `x-stt-` one: a Super Voice daemon sends both, a Super STT daemon only
    /// the old one.
    #[test]
    fn a_header_is_read_under_its_super_voice_name_or_its_super_stt_one() {
        let both = vec![
            ("X-Voice-Model".to_string(), b"nova-3".to_vec()),
            ("x-stt-model".to_string(), b"nova-2".to_vec()),
        ];
        assert_eq!(header(&both, "x-voice-model").as_deref(), Some("nova-3"));

        let old = vec![("x-stt-model".to_string(), b"nova-2".to_vec())];
        assert_eq!(header(&old, "x-voice-model").as_deref(), Some("nova-2"));

        assert_eq!(header(&old, "x-voice-prompt"), None);
        // Only a Super Voice name falls back; any other name is looked up as is.
        assert_eq!(header(&old, "authorization"), None);
    }

    /// The vocabulary becomes keyterms: a phrase kept whole, its whitespace
    /// collapsed, an escaped term decoded, and empty or repeated terms dropped.
    #[test]
    fn the_vocabulary_becomes_keyterms() {
        let raw = r#"["Super Libre", "  Kokoro ", "Super   Libre", "", "caf\u00e9"]"#;
        assert_eq!(keyterms(Some(raw)), ["Super Libre", "Kokoro", "caf\u{e9}"]);
    }

    /// No vocabulary, an empty one and one that will not parse all give no
    /// keyterms, and the request goes ahead without them.
    #[test]
    fn no_readable_vocabulary_means_no_keyterms() {
        assert_eq!(keyterms(None), Vec::<String>::new());
        assert_eq!(keyterms(Some("[]")), Vec::<String>::new());
        assert_eq!(keyterms(Some("not json")), Vec::<String>::new());
        assert_eq!(keyterms(Some(r#""a string""#)), Vec::<String>::new());
    }

    #[test]
    fn the_keyterms_stop_at_their_limit() {
        let terms: Vec<String> = (0..MAX_KEYTERMS + 50).map(|i| format!("term{i}")).collect();
        let raw = serde_json::to_string(&terms).unwrap();
        let kept = keyterms(Some(&raw));
        assert_eq!(kept.len(), MAX_KEYTERMS);
        assert_eq!(kept[..], terms[..MAX_KEYTERMS]);
    }

    /// A vocabulary past the byte budget loses its last terms, not all of
    /// them, and keeps the user's order.
    #[test]
    fn the_keyterms_stop_at_their_byte_budget() {
        // Two of these fit and a third does not; the short term after it is
        // past the cut too, so the user's order is kept.
        let long = "x".repeat(MAX_KEYTERM_BYTES / 3);
        let terms = [
            long.clone(),
            format!("{long}a"),
            format!("{long}b"),
            "short".to_string(),
        ];
        let kept = keyterms(Some(&serde_json::to_string(&terms).unwrap()));
        assert_eq!(kept[..], terms[..2]);
        assert!(kept.iter().map(String::len).sum::<usize>() <= MAX_KEYTERM_BYTES);
    }

    /// Everything but the unreserved characters is escaped, so a term can
    /// carry a space, a separator or a non-ASCII letter into the query.
    #[test]
    fn query_values_are_percent_encoded() {
        assert_eq!(query_escape("nova-3"), "nova-3");
        assert_eq!(query_escape("Super Libre"), "Super%20Libre");
        assert_eq!(query_escape("caf\u{e9}"), "caf%C3%A9");
        assert_eq!(query_escape("a,b&c=d+e"), "a%2Cb%26c%3Dd%2Be");
    }

    #[test]
    fn the_listen_path_carries_model_language_and_keyterms() {
        assert_eq!(
            listen_path("nova-3", None, &[]),
            "/v1/listen?model=nova-3&smart_format=true"
        );
        // The reserved `auto` is Deepgram's `multi`; other tags pass through.
        assert_eq!(
            listen_path("nova-3", Some("auto"), &[]),
            "/v1/listen?model=nova-3&smart_format=true&language=multi"
        );
        assert_eq!(
            listen_path("nova-3", Some("es-419"), &[]),
            "/v1/listen?model=nova-3&smart_format=true&language=es-419"
        );
        // One `keyterm` per term, never one joined with commas.
        assert_eq!(
            listen_path(
                "nova-3",
                Some("en"),
                &["Super Libre".to_string(), "Kokoro".to_string()]
            ),
            "/v1/listen?model=nova-3&smart_format=true&language=en&keyterm=Super%20Libre&keyterm=Kokoro"
        );
    }

    #[test]
    fn parse_base_splits_scheme_and_authority() {
        assert_eq!(
            parse_base("https://api.deepgram.com"),
            (true, "api.deepgram.com".to_string())
        );
        assert_eq!(
            parse_base("http://localhost:8080/"),
            (false, "localhost:8080".to_string())
        );
        // A bare host (no scheme) defaults to HTTPS.
        assert_eq!(
            parse_base("api.deepgram.com"),
            (true, "api.deepgram.com".to_string())
        );
    }

    #[test]
    fn parse_transcript_reads_nested_field() {
        let body = serde_json::json!({
            "results": { "channels": [{ "alternatives": [{ "transcript": "hello world" }] }] }
        });
        let bytes = serde_json::to_vec(&body).unwrap();
        assert_eq!(parse_transcript(&bytes).unwrap(), "hello world");
    }

    #[test]
    fn parse_transcript_errors_on_missing_field() {
        let bytes = serde_json::to_vec(&serde_json::json!({ "results": {} })).unwrap();
        assert!(parse_transcript(&bytes).is_err());
        assert!(parse_transcript(b"not json").is_err());
    }

    #[test]
    fn encode_wav_writes_a_valid_header() {
        let wav = encode_wav(&[0.0, 1.0, -1.0], 16000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        // 44-byte header + 3 samples * 2 bytes.
        assert_eq!(wav.len(), 44 + 6);
        // Full-scale samples clamp to i16::MAX / -i16::MAX.
        let max = i16::from_le_bytes([wav[46], wav[47]]);
        let min = i16::from_le_bytes([wav[48], wav[49]]);
        assert_eq!(max, i16::MAX);
        assert_eq!(min, -i16::MAX);
    }

    /// The live model is Deepgram's own `nova-3`; any other name passes as is.
    #[test]
    fn the_realtime_model_is_sent_as_deepgrams_own() {
        assert_eq!(upstream_model("nova-3-realtime"), "nova-3");
        assert_eq!(upstream_model("nova-3"), "nova-3");
        assert_eq!(upstream_model("realtime"), "realtime");
    }

    /// The stream URL is the batch one plus interim results and the raw audio
    /// format, over `wss://` for an `https://` base and `ws://` for `http://`.
    #[test]
    fn the_stream_url_carries_the_audio_format_and_interim_results() {
        assert_eq!(
            stream_url("https://api.deepgram.com", "nova-3", Some("en"), 16000, &[]),
            "wss://api.deepgram.com/v1/listen?model=nova-3&smart_format=true&language=en\
             &interim_results=true&encoding=linear16&sample_rate=16000&channels=1"
        );
        assert_eq!(
            stream_url(
                "http://127.0.0.1:9/",
                "nova-3",
                Some("es-419"),
                48000,
                &["Super Libre".to_string()]
            ),
            "ws://127.0.0.1:9/v1/listen?model=nova-3&smart_format=true&language=es-419\
             &keyterm=Super%20Libre&interim_results=true&encoding=linear16&sample_rate=48000&channels=1"
        );
    }

    /// The consumer contract spells "detect the language" as no language, so
    /// no language and the reserved `auto` are both Deepgram's `multi`.
    #[test]
    fn a_stream_without_a_language_detects_it() {
        for language in [None, Some("auto")] {
            let url = stream_url("https://api.deepgram.com", "nova-3", language, 16000, &[]);
            assert!(url.contains("&language=multi&"), "{url}");
        }
    }

    #[test]
    fn the_start_frame_gives_the_rate_and_the_language() {
        let start = |sample_rate, language: Option<&str>, words| Start {
            sample_rate,
            language: language.map(str::to_string),
            words,
        };
        assert_eq!(
            parse_start(r#"{"type":"start","sample_rate":48000,"language":"fr"}"#),
            Ok(start(48000, Some("fr"), false))
        );
        // The rate defaults to 16 kHz, a zero rate included; the language and
        // the words are optional.
        assert_eq!(
            parse_start(r#"{"type":"start"}"#),
            Ok(start(16000, None, false))
        );
        assert_eq!(
            parse_start(r#"{"type":"start","sample_rate":0}"#),
            Ok(start(16000, None, false))
        );
        assert_eq!(
            parse_start(r#"{"type":"start","words":true}"#),
            Ok(start(16000, None, true))
        );
        assert_eq!(
            parse_start(r#"{"type":"start","words":"raw"}"#),
            Ok(start(16000, None, false))
        );
        assert!(parse_start(r#"{"type":"stop"}"#).is_err());
        assert!(parse_start("not json").is_err());
    }

    #[test]
    fn a_stop_frame_is_recognized() {
        assert!(is_stop(r#"{"type":"stop"}"#));
        assert!(!is_stop(r#"{"type":"start"}"#));
        assert!(!is_stop("stop"));
    }

    #[test]
    fn the_consumer_frames_follow_the_contract() {
        let preview: serde_json::Value = serde_json::from_str(&preview_json("hel")).unwrap();
        assert_eq!(
            preview,
            serde_json::json!({ "type": "preview", "text": "hel" })
        );
        let done: serde_json::Value = serde_json::from_str(&done_json("hello", None)).unwrap();
        assert_eq!(
            done,
            serde_json::json!({ "type": "done", "transcription": "hello" })
        );
        let error: serde_json::Value = serde_json::from_str(&error_json("bad")).unwrap();
        assert_eq!(
            error,
            serde_json::json!({ "type": "error", "message": "bad" })
        );
    }

    #[test]
    fn only_a_normal_close_ends_a_stream_as_expected() {
        assert!(is_normal_close(1000));
        assert!(is_normal_close(1005));
        assert!(!is_normal_close(1008));
        assert!(!is_normal_close(1011));
    }

    /// A `Results` message is interim or final by its `is_final`, and its
    /// text is the first alternative's transcript.
    #[test]
    fn results_classify_by_is_final() {
        let results = |text: &str, is_final: bool| {
            serde_json::json!({
                "type": "Results",
                "is_final": is_final,
                "speech_final": false,
                "channel": { "alternatives": [{ "transcript": text, "confidence": 0.9 }] },
            })
            .to_string()
        };
        assert_eq!(
            classify_upstream_event(&results("hello wor", false)),
            UpstreamEvent::Interim("hello wor".to_string())
        );
        // A final result without words (none sent) has none.
        assert_eq!(
            classify_upstream_event(&results("Hello world. ", true)),
            UpstreamEvent::Final("Hello world.".to_string(), None)
        );
        // A message without `is_final` is not settled.
        assert_eq!(
            classify_upstream_event(
                r#"{"type":"Results","channel":{"alternatives":[{"transcript":"hi"}]}}"#
            ),
            UpstreamEvent::Interim("hi".to_string())
        );
    }

    #[test]
    fn errors_surface_the_best_message_available() {
        assert_eq!(
            classify_upstream_event(
                r#"{"type":"Error","variant":"DATA-0000","description":"Bad audio.","message":""}"#
            ),
            UpstreamEvent::Error("Bad audio.".to_string())
        );
        assert_eq!(
            classify_upstream_event(r#"{"type":"Error","variant":"NET-0001"}"#),
            UpstreamEvent::Error("NET-0001".to_string())
        );
        assert_eq!(
            classify_upstream_event(r#"{"type":"Error"}"#),
            UpstreamEvent::Error("upstream error".to_string())
        );
    }

    #[test]
    fn other_and_malformed_messages_are_skipped() {
        for s in [
            r#"{"type":"Metadata","request_id":"x"}"#,
            r#"{"type":"SpeechStarted"}"#,
            r#"{"type":"UtteranceEnd"}"#,
            r#"{"type":"Results","channel":{"alternatives":[]}}"#,
            r#"{"no":"type"}"#,
            "not json",
        ] {
            assert_eq!(classify_upstream_event(s), UpstreamEvent::Ignore, "{s}");
        }
    }

    /// An interim result is replaced by the next one and by the final result
    /// for its audio; final results accumulate in order.
    #[test]
    fn the_transcript_keeps_finals_and_replaces_the_interim() {
        let mut t = Transcript::default();
        assert!(t.interim("hello".to_string()));
        assert_eq!(t.text(), "hello");
        assert!(t.interim("hello wor".to_string()));
        assert_eq!(t.text(), "hello wor");
        assert!(t.finalize("Hello world.".to_string(), None));
        assert_eq!(t.text(), "Hello world.");
        assert!(t.interim("how are".to_string()));
        assert_eq!(t.text(), "Hello world. how are");
        assert!(t.finalize("How are you?".to_string(), None));
        assert_eq!(t.text(), "Hello world. How are you?");
    }

    /// A result that changes nothing says so, and the session sends no
    /// preview for it.
    #[test]
    fn a_result_that_changes_nothing_is_not_news() {
        let mut t = Transcript::default();
        assert!(!t.interim(String::new()));
        assert!(!t.finalize(String::new(), None));
        assert!(t.interim("hi".to_string()));
        assert!(!t.interim("hi".to_string()));
        // A final result matching the interim one settles it without changing
        // the text.
        assert!(!t.finalize("hi".to_string(), None));
        assert_eq!(t.text(), "hi");
        // An empty final result clears an interim guess that came to nothing.
        assert!(t.interim("uh".to_string()));
        assert!(t.finalize(String::new(), None));
        assert_eq!(t.text(), "hi");
    }

    // ── word confidence ─────────────────────────────────────────────────────

    /// One Deepgram word as its docs show it: `word`, `start`, `end`,
    /// `confidence`, and `punctuated_word` under smart formatting.
    fn dg(
        word: &str,
        punctuated: &str,
        confidence: f64,
        start: f64,
        end: f64,
    ) -> serde_json::Value {
        serde_json::json!({
            "word": word, "start": start, "end": end,
            "confidence": confidence, "punctuated_word": punctuated,
        })
    }

    fn texts(words: &[Word]) -> Vec<&str> {
        words.iter().map(|w| w.text.as_str()).collect()
    }

    /// A prerecorded response in the shape of Deepgram's confidence docs, with
    /// smart formatting on.
    fn listen_response(transcript: &str, words: &[serde_json::Value]) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "metadata": { "request_id": "x", "duration": 2.0, "channels": 1 },
            "results": { "channels": [{ "alternatives": [{
                "transcript": transcript, "confidence": 0.98, "words": words,
            }]}]},
        }))
        .unwrap()
    }

    /// `true` asks for words. Nothing else does.
    #[test]
    fn only_true_asks_for_words() {
        use serde_json::json;
        assert!(wants_words(Some(&json!(true))));
        assert!(!wants_words(Some(&json!(false))));
        assert!(!wants_words(Some(&json!("raw"))));
        assert!(!wants_words(Some(&json!("calibrated"))));
        assert!(!wants_words(Some(&json!("scores"))));
        assert!(!wants_words(Some(&json!(1))));
        assert!(!wants_words(Some(&json!(null))));
        assert!(!wants_words(None));
    }

    /// The plain case: one Deepgram word per transcript word, read as its
    /// `punctuated_word`, so casing and punctuation match the transcript.
    #[test]
    fn words_line_up_one_to_one_through_punctuated_word() {
        let words = serde_json::json!([
            dg("the", "The", 0.9876, 0.08, 0.32),
            dg("quick", "quick", 0.965, 0.32, 0.64),
            dg("brown", "brown", 0.991, 0.64, 0.96),
            dg("fox", "fox.", 0.42, 0.96, 1.28),
        ]);
        let out = align_words("The quick brown fox.", &words).unwrap();
        assert_eq!(texts(&out), ["The", "quick", "brown", "fox."]);
        assert_eq!(out[3].confidence, 0.42);
    }

    /// Without smart formatting a word has no `punctuated_word`, and `word`
    /// is what the transcript shows.
    #[test]
    fn a_word_without_punctuated_word_reads_as_word() {
        let words = serde_json::json!([
            { "word": "hello", "start": 0.0, "end": 0.4, "confidence": 0.9 },
            { "word": "world", "start": 0.4, "end": 0.8, "confidence": 0.8 },
        ]);
        let out = align_words("hello world", &words).unwrap();
        assert_eq!(texts(&out), ["hello", "world"]);
    }

    /// Smart formatting's documented example, "8:37 PM on Wednesday, it's
    /// November 2 2022.", with the time, the date and the year written as
    /// formatted words.
    #[test]
    fn smart_formatted_times_and_dates_line_up() {
        let words = serde_json::json!([
            dg("i'm", "I'm", 0.99, 0.0, 0.2),
            dg("recording", "recording", 0.98, 0.2, 0.6),
            dg("this", "this", 0.99, 0.6, 0.8),
            dg("at", "at", 0.97, 0.8, 0.9),
            dg("8:37", "8:37", 0.81, 0.9, 1.6),
            dg("pm", "PM", 0.88, 1.6, 1.8),
            dg("on", "on", 0.99, 1.8, 1.9),
            dg("wednesday", "Wednesday,", 0.95, 1.9, 2.3),
            dg("it's", "it's", 0.97, 2.3, 2.5),
            dg("november", "November", 0.96, 2.5, 2.9),
            dg("2", "2", 0.7, 2.9, 3.1),
            dg("2022", "2022.", 0.93, 3.1, 3.9),
        ]);
        let transcript = "I'm recording this at 8:37 PM on Wednesday, it's November 2 2022.";
        let out = align_words(transcript, &words).unwrap();
        assert_eq!(
            texts(&out),
            transcript.split_whitespace().collect::<Vec<_>>()
        );
        assert_eq!(out[4].confidence, 0.81);
    }

    /// Several Deepgram words that the transcript runs together, as a
    /// currency sign and its amount, are one word with the lowest confidence.
    #[test]
    fn words_the_transcript_runs_together_take_the_lowest_confidence() {
        let words = serde_json::json!([
            dg("it", "It", 0.99, 0.0, 0.1),
            dg("costs", "costs", 0.98, 0.1, 0.4),
            dg("$", "$", 0.9, 0.4, 0.6),
            dg("50", "50.", 0.6, 0.6, 1.0),
        ]);
        let out = align_words("It costs $50.", &words).unwrap();
        assert_eq!(texts(&out), ["It", "costs", "$50."]);
        assert_eq!(out[2].confidence, 0.6);
    }

    /// One Deepgram word whose formatted form holds a space, as a phone
    /// number or a time might, is one word per piece, each with its
    /// confidence.
    #[test]
    fn a_word_with_a_space_in_it_is_split() {
        let words = serde_json::json!([
            dg("call", "Call", 0.99, 0.0, 0.3),
            dg("5551234567", "(555) 123-4567.", 0.74, 0.3, 2.5),
        ]);
        let out = align_words("Call (555) 123-4567.", &words).unwrap();
        assert_eq!(texts(&out), ["Call", "(555)", "123-4567."]);
        assert_eq!(out[1].confidence, 0.74);
        assert_eq!(out[2].confidence, 0.74);
    }

    /// A URL and an email address written as one formatted word each.
    #[test]
    fn urls_and_emails_line_up() {
        let words = serde_json::json!([
            dg("visit", "Visit", 0.99, 0.0, 0.3),
            dg("deepgram.com", "deepgram.com", 0.85, 0.3, 1.2),
            dg("or", "or", 0.99, 1.2, 1.3),
            dg("email", "email", 0.99, 1.3, 1.6),
            dg("help@example.com", "help@example.com.", 0.77, 1.6, 2.8),
        ]);
        let transcript = "Visit deepgram.com or email help@example.com.";
        let out = align_words(transcript, &words).unwrap();
        assert_eq!(texts(&out).len(), 5);
        assert_eq!(out[4].confidence, 0.77);
    }

    /// When the words carry the spoken form and the transcript the formatted
    /// one, nothing traces one to the other: no words, never a guess.
    #[test]
    fn words_that_do_not_trace_to_the_transcript_give_none() {
        let words = serde_json::json!([
            dg("it", "It", 0.99, 0.0, 0.1),
            dg("costs", "costs", 0.98, 0.1, 0.4),
            dg("fifty", "fifty", 0.9, 0.4, 0.7),
            dg("dollars", "dollars.", 0.9, 0.7, 1.0),
        ]);
        assert_eq!(align_words("It costs $50.", &words), None);
        // Too few words.
        let words = serde_json::json!([dg("it", "It", 0.99, 0.0, 0.1)]);
        assert_eq!(align_words("It costs", &words), None);
        // Words left over.
        let words = serde_json::json!([
            dg("it", "It", 0.99, 0.0, 0.1),
            dg("costs", "costs", 0.98, 0.1, 0.4),
        ]);
        assert_eq!(align_words("It", &words), None);
        // A word without a confidence, or with a text that is not a string.
        let words = serde_json::json!([{ "word": "it", "punctuated_word": "It" }]);
        assert_eq!(align_words("It", &words), None);
        let words = serde_json::json!([{ "word": 5, "confidence": 0.5 }]);
        assert_eq!(align_words("5", &words), None);
        // No words array at all.
        assert_eq!(align_words("It", &serde_json::Value::Null), None);
    }

    /// Confidences outside 0-1 are clamped, and Deepgram's times are not
    /// read: a word without them, or with bad ones, keeps its confidence.
    #[test]
    fn confidences_are_clamped_and_times_ignored() {
        let words = serde_json::json!([
            dg("a", "A", 1.4, 1.0, 0.5),
            { "word": "b", "confidence": -0.2 },
            dg("c", "c", 0.5, -1.0, 2.0),
        ]);
        let out = align_words("A b c", &words).unwrap();
        assert_eq!(out[0].confidence, 1.0);
        assert_eq!(out[1].confidence, 0.0);
        assert_eq!(out[2].confidence, 0.5);
    }

    /// A transcript in a script written without spaces gets no words, and an
    /// empty transcript gets an empty list.
    #[test]
    fn unspaced_scripts_get_no_words_and_silence_gets_an_empty_list() {
        let words = serde_json::json!([dg("你好", "你好。", 0.9, 0.0, 0.5)]);
        assert_eq!(align_words("你好。", &words), None);
        let words = serde_json::json!([dg("สวัสดี", "สวัสดี", 0.9, 0.0, 0.5)]);
        assert_eq!(align_words("สวัสดี", &words), None);
        assert_eq!(align_words("", &serde_json::json!([])), Some(Vec::new()));
    }

    /// A prerecorded response gives its words only when asked, and a response
    /// whose words do not line up keeps its transcript.
    #[test]
    fn a_listen_response_gives_words_only_when_asked() {
        let body = listen_response(
            "Hello world.",
            &[
                dg("hello", "Hello", 0.9, 0.0, 0.4),
                dg("world", "world.", 0.8, 0.4, 0.8),
            ],
        );
        let (text, words) = parse_result(&body, true).unwrap();
        assert_eq!(text, "Hello world.");
        assert_eq!(texts(&words.unwrap()), ["Hello", "world."]);
        assert_eq!(parse_result(&body, false).unwrap().1, None);

        let mismatched = listen_response("Hello world.", &[dg("hello", "Hello", 0.9, 0.0, 0.4)]);
        assert_eq!(
            parse_result(&mismatched, true).unwrap(),
            ("Hello world.".to_string(), None)
        );
    }

    #[test]
    fn the_done_frame_carries_words_when_given() {
        let words = [Word {
            text: "Hello.".to_string(),
            confidence: 0.5,
        }];
        let done: serde_json::Value =
            serde_json::from_str(&done_json("Hello.", Some(&words))).unwrap();
        assert_eq!(
            done,
            serde_json::json!({
                "type": "done", "transcription": "Hello.",
                "words": [{ "text": "Hello.", "confidence": 0.5 }],
            })
        );
    }

    /// A live `Results` message in the shape of Deepgram's streaming docs:
    /// a final result's words line up with its trimmed text.
    #[test]
    fn a_final_result_keeps_its_words() {
        let message = serde_json::json!({
            "type": "Results", "is_final": true, "speech_final": true,
            "channel": { "alternatives": [{
                "transcript": "Hello world. ", "confidence": 0.9,
                "words": [dg("hello", "Hello", 0.9, 0.0, 0.4), dg("world", "world.", 0.3, 0.4, 0.8)],
            }]},
        })
        .to_string();
        let UpstreamEvent::Final(text, Some(words)) = classify_upstream_event(&message) else {
            panic!("expected a final result with words");
        };
        assert_eq!(text, "Hello world.");
        assert_eq!(texts(&words), ["Hello", "world."]);
    }

    fn word(text: &str, confidence: f64) -> Word {
        Word {
            text: text.to_string(),
            confidence,
        }
    }

    /// A session's words are its finals' words, joined in order, and only
    /// while every final's words lined up and no interim guess is pending.
    #[test]
    fn a_sessions_words_follow_its_finals() {
        let mut t = Transcript::default();
        assert_eq!(t.words(), Some(&[][..]));
        t.interim("hel".to_string());
        assert_eq!(t.words(), None, "an interim guess has no words");
        t.finalize("Hello.".to_string(), Some(vec![word("Hello.", 0.9)]));
        // An empty final changes nothing, words included.
        t.finalize(String::new(), None);
        t.finalize(
            "How are you?".to_string(),
            Some(vec![word("How", 0.9), word("are", 0.8), word("you?", 0.7)]),
        );
        let all = t.words().unwrap();
        assert_eq!(texts(all), t.text().split_whitespace().collect::<Vec<_>>());

        // One final whose words did not line up loses the session's words.
        t.finalize("Fine.".to_string(), None);
        assert_eq!(t.text(), "Hello. How are you? Fine.");
        assert_eq!(t.words(), None);
    }
}
