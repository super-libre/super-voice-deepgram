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
    let json: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| format!("parse: {e}"))?;
    json["results"]["channels"]
        .get(0)
        .and_then(|ch| ch["alternatives"].get(0))
        .and_then(|alt| alt["transcript"].as_str())
        .map(String::from)
        .ok_or_else(|| "no_transcript_field".to_string())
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

/// Parse the consumer's `start` frame: `{"type":"start","sample_rate":N,
/// "language":"xx"}`. Requires `type == "start"`; `sample_rate` defaults to
/// 16000; `language` is optional.
///
/// # Errors
/// Returns an error string when the JSON is invalid or `type != "start"`.
pub fn parse_start(s: &str) -> Result<(u32, Option<String>), String> {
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
    Ok((sample_rate, language))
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

/// Consumer `done` frame: the final transcript.
#[must_use]
pub fn done_json(text: &str) -> String {
    serde_json::json!({ "type": "done", "transcription": text }).to_string()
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
#[derive(Debug, PartialEq, Eq)]
pub enum UpstreamEvent {
    /// Deepgram's current guess at the audio since the last final result. The
    /// next interim or final result for that audio replaces it.
    Interim(String),
    /// Deepgram's settled transcript of a stretch of audio. It never changes,
    /// and the next results are for the audio after it.
    Final(String),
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
            let Some(text) = v["channel"]["alternatives"]
                .get(0)
                .and_then(|alt| alt["transcript"].as_str())
            else {
                return UpstreamEvent::Ignore;
            };
            let text = text.trim().to_string();
            if v["is_final"].as_bool() == Some(true) {
                UpstreamEvent::Final(text)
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
#[derive(Debug, Default)]
pub struct Transcript {
    finals: Vec<String>,
    interim: String,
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

    /// Take a final result, which replaces the interim guess for its audio.
    /// Returns whether the text changed.
    pub fn finalize(&mut self, text: String) -> bool {
        let before = self.text();
        self.interim.clear();
        if !text.is_empty() {
            self.finals.push(text);
        }
        self.text() != before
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
        MAX_KEYTERM_BYTES, MAX_KEYTERMS, Transcript, UpstreamEvent, classify_upstream_event,
        done_json, encode_wav, error_json, header, is_normal_close, is_stop, keyterms, listen_path,
        parse_base, parse_start, parse_transcript, preview_json, query_escape, stream_url,
        upstream_model,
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
        assert_eq!(
            parse_start(r#"{"type":"start","sample_rate":48000,"language":"fr"}"#),
            Ok((48000, Some("fr".to_string())))
        );
        // The rate defaults to 16 kHz, a zero rate included; the language is
        // optional.
        assert_eq!(parse_start(r#"{"type":"start"}"#), Ok((16000, None)));
        assert_eq!(
            parse_start(r#"{"type":"start","sample_rate":0}"#),
            Ok((16000, None))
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
        let done: serde_json::Value = serde_json::from_str(&done_json("hello")).unwrap();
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
        assert_eq!(
            classify_upstream_event(&results("Hello world. ", true)),
            UpstreamEvent::Final("Hello world.".to_string())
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
        assert!(t.finalize("Hello world.".to_string()));
        assert_eq!(t.text(), "Hello world.");
        assert!(t.interim("how are".to_string()));
        assert_eq!(t.text(), "Hello world. how are");
        assert!(t.finalize("How are you?".to_string()));
        assert_eq!(t.text(), "Hello world. How are you?");
    }

    /// A result that changes nothing says so, and the session sends no
    /// preview for it.
    #[test]
    fn a_result_that_changes_nothing_is_not_news() {
        let mut t = Transcript::default();
        assert!(!t.interim(String::new()));
        assert!(!t.finalize(String::new()));
        assert!(t.interim("hi".to_string()));
        assert!(!t.interim("hi".to_string()));
        // A final result matching the interim one settles it without changing
        // the text.
        assert!(!t.finalize("hi".to_string()));
        assert_eq!(t.text(), "hi");
        // An empty final result clears an interim guess that came to nothing.
        assert!(t.interim("uh".to_string()));
        assert!(t.finalize(String::new()));
        assert_eq!(t.text(), "hi");
    }
}
