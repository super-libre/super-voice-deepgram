// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end against a mock Deepgram upstream: the component shapes the request
//! (Token auth, raw WAV body, model in the query string), the host enforces the
//! egress allowlist + SSRF guard, and the transcript is parsed back out. This is
//! the standalone port of the daemon's `wasm_deepgram.rs` — daemon and upstream
//! are both mocked, the component is real.
#![allow(clippy::doc_markdown)]

mod common;

use common::{WasmBackend, component_path};
use wiremock::matchers::{header, method, path, query_param};
use wiremock::{Match, Mock, MockServer, Request, ResponseTemplate};

const SECRET: &str = "x-voice-secret-deepgram_api_key";
const BASE_URL: &str = "x-voice-option-base_url";
const PROMPT: &str = "x-voice-prompt";
const VOCABULARY: &str = "x-voice-vocabulary";

/// Matches a request by whether its query carries any `keyterm` at all.
struct HasKeyterms(bool);
impl Match for HasKeyterms {
    fn matches(&self, req: &Request) -> bool {
        req.url.query_pairs().any(|(k, _)| k == "keyterm") == self.0
    }
}

/// Happy path: Token auth + `audio/wav` body + model in the query reach the
/// allowlisted upstream, and `results.channels[0].alternatives[0].transcript`
/// comes back as the transcription.
#[tokio::test]
async fn transcribe_round_trip() {
    let Some(component) = component_path() else {
        eprintln!("skipping: component not built (run `just build-component`)");
        return;
    };

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/listen"))
        // Deepgram uses `Token` auth, not `Bearer`.
        .and(header("authorization", "Token test-key"))
        .and(header("content-type", "audio/wav"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": { "channels": [{ "alternatives": [{ "transcript": "hello world" }] }] }
        })))
        .mount(&server)
        .await;

    let authority = server.address().to_string();
    // The mock upstream is on loopback (wiremock binds 127.0.0.1); the SSRF guard
    // blocks loopback for untrusted backends, so opt in for the test.
    let mut backend = WasmBackend::new(
        &component,
        vec![authority.clone()],
        "nova-3".to_string(),
        vec![
            (SECRET.to_string(), "test-key".to_string()),
            (BASE_URL.to_string(), format!("http://{authority}")),
        ],
    )
    .expect("load backend")
    .permit_loopback_egress();

    let audio = vec![0.0_f32; 1600];
    let text = backend
        .transcribe_audio(&audio, 16000)
        .await
        .expect("transcription should succeed");
    assert_eq!(text, "hello world");
}

/// A Super STT daemon sends its headers only under their `x-stt-` names: the
/// key and the base URL still reach the component, which falls back to them.
#[tokio::test]
async fn the_super_stt_header_names_still_work() {
    let Some(component) = component_path() else {
        eprintln!("skipping: component not built (run `just build-component`)");
        return;
    };

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/listen"))
        .and(header("authorization", "Token test-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": { "channels": [{ "alternatives": [{ "transcript": "hello world" }] }] }
        })))
        .expect(1)
        .mount(&server)
        .await;

    let authority = server.address().to_string();
    let mut backend = WasmBackend::new(
        &component,
        vec![authority.clone()],
        "nova-3".to_string(),
        vec![
            (
                "x-stt-secret-deepgram_api_key".to_string(),
                "test-key".to_string(),
            ),
            (
                "x-stt-option-base_url".to_string(),
                format!("http://{authority}"),
            ),
        ],
    )
    .expect("load backend")
    .permit_loopback_egress();

    let text = backend
        .transcribe_audio(&[0.0_f32; 1600], 16000)
        .await
        .expect("transcription should succeed");
    assert_eq!(text, "hello world");
}

/// The vocabulary reaches Deepgram as one `keyterm` per term: a phrase kept
/// whole and an escaped term decoded. The prompt has no Deepgram field and is
/// not sent.
#[tokio::test]
async fn the_vocabulary_is_sent_as_keyterms() {
    let Some(component) = component_path() else {
        eprintln!("skipping: component not built (run `just build-component`)");
        return;
    };

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/listen"))
        .and(query_param("keyterm", "Super Libre"))
        .and(query_param("keyterm", "caf\u{e9}"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": { "channels": [{ "alternatives": [{ "transcript": "The Super Libre team shipped it." }] }] }
        })))
        .expect(1)
        .mount(&server)
        .await;

    let authority = server.address().to_string();
    let mut backend = WasmBackend::new(
        &component,
        vec![authority.clone()],
        "nova-3".to_string(),
        vec![
            (SECRET.to_string(), "test-key".to_string()),
            (BASE_URL.to_string(), format!("http://{authority}")),
            // Exactly as the daemon injects them: JSON, escaped to pure ASCII.
            (
                PROMPT.to_string(),
                r#""A product announcement.""#.to_string(),
            ),
            (
                VOCABULARY.to_string(),
                r#"["Super Libre","caf\u00e9"]"#.to_string(),
            ),
        ],
    )
    .expect("load backend")
    .permit_loopback_egress();

    let text = backend
        .transcribe_audio(&[0.0_f32; 1600], 16000)
        .await
        .expect("transcription should succeed");
    assert_eq!(text, "The Super Libre team shipped it.");

    let requests = server.received_requests().await.unwrap();
    let names: Vec<String> = requests[0]
        .url
        .query_pairs()
        .map(|(k, _)| k.into_owned())
        .collect();
    assert_eq!(
        names,
        ["model", "smart_format", "keyterm", "keyterm"],
        "only the vocabulary is added; the prompt has nowhere to go"
    );
}

/// A vocabulary Deepgram refuses costs the vocabulary, not the recording: the
/// request goes again without keyterms.
#[tokio::test]
async fn a_refused_vocabulary_costs_the_vocabulary_not_the_recording() {
    let Some(component) = component_path() else {
        eprintln!("skipping: component not built (run `just build-component`)");
        return;
    };

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/listen"))
        .and(HasKeyterms(true))
        .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
            "err_code": "Bad Request",
            "err_msg": "Keyterm limit exceeded."
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/listen"))
        .and(HasKeyterms(false))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": { "channels": [{ "alternatives": [{ "transcript": "hello world" }] }] }
        })))
        .expect(1)
        .mount(&server)
        .await;

    let authority = server.address().to_string();
    let mut backend = WasmBackend::new(
        &component,
        vec![authority.clone()],
        "nova-3".to_string(),
        vec![
            (SECRET.to_string(), "test-key".to_string()),
            (BASE_URL.to_string(), format!("http://{authority}")),
            (VOCABULARY.to_string(), r#"["Kokoro"]"#.to_string()),
        ],
    )
    .expect("load backend")
    .permit_loopback_egress();

    let text = backend
        .transcribe_audio(&[0.0_f32; 1600], 16000)
        .await
        .expect("the recording must still be transcribed");
    assert_eq!(text, "hello world");
}

/// The daemon's reserved `auto` (detect) maps to Deepgram's `multi` multilingual
/// code-switching mode in the upstream query string; other tags pass through.
#[tokio::test]
async fn auto_language_maps_to_multi() {
    let Some(component) = component_path() else {
        eprintln!("skipping: component not built (run `just build-component`)");
        return;
    };

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/listen"))
        .and(query_param("language", "multi"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": { "channels": [{ "alternatives": [{ "transcript": "hola mundo" }] }] }
        })))
        .mount(&server)
        .await;

    let authority = server.address().to_string();
    let mut backend = WasmBackend::new(
        &component,
        vec![authority.clone()],
        "nova-3".to_string(),
        vec![
            (SECRET.to_string(), "test-key".to_string()),
            (BASE_URL.to_string(), format!("http://{authority}")),
        ],
    )
    .expect("load backend")
    .permit_loopback_egress();

    let audio = vec![0.0_f32; 1600];
    let text = backend
        .transcribe_with_language(&audio, 16000, Some("auto"))
        .await
        .expect("transcription should succeed");
    assert_eq!(text, "hola mundo");
}

/// The allowlist blocks egress to a host the configuration does not permit, even
/// though a server is listening there.
#[tokio::test]
async fn allowlist_blocks_disallowed_host() {
    let Some(component) = component_path() else {
        eprintln!("skipping: component not built (run `just build-component`)");
        return;
    };

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": { "channels": [{ "alternatives": [{ "transcript": "nope" }] }] }
        })))
        .mount(&server)
        .await;

    let mut backend = WasmBackend::new(
        &component,
        // Allowlist a different host than the mock is listening on.
        vec!["api.deepgram.com".to_string()],
        "nova-3".to_string(),
        vec![
            (SECRET.to_string(), "test-key".to_string()),
            (BASE_URL.to_string(), server.uri()),
        ],
    )
    .expect("load backend");

    let result = backend.transcribe_audio(&[0.0_f32; 100], 16000).await;
    assert!(
        result.is_err(),
        "outbound call to a non-allowlisted host must be blocked"
    );
}

/// SSRF guard: an allowlisted *hostname* that resolves to loopback is blocked,
/// even though the host string is on the allowlist.
#[tokio::test]
async fn ssrf_blocks_hostname_resolving_to_loopback() {
    let Some(component) = component_path() else {
        eprintln!("skipping: component not built (run `just build-component`)");
        return;
    };

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": { "channels": [{ "alternatives": [{ "transcript": "nope" }] }] }
        })))
        .mount(&server)
        .await;

    let port = server.address().port();
    let mut backend = WasmBackend::new(
        &component,
        // `localhost` is allowlisted by name, but resolves to 127.0.0.1 / ::1.
        vec!["localhost".to_string()],
        "nova-3".to_string(),
        vec![
            (SECRET.to_string(), "test-key".to_string()),
            (BASE_URL.to_string(), format!("http://localhost:{port}")),
        ],
    )
    .expect("load backend");

    let result = backend.transcribe_audio(&[0.0_f32; 100], 16000).await;
    assert!(
        result.is_err(),
        "a hostname resolving to loopback must be blocked by the SSRF guard"
    );
}

// ── word confidence ─────────────────────────────────────────────────────────

/// A prerecorded response with smart formatting on, in the shape of
/// Deepgram's docs: each word's `word`, `punctuated_word`, `confidence`,
/// `start` and `end` beside the transcript. Here the transcript runs `$` and
/// `50.` together into one token.
fn smart_formatted_response() -> serde_json::Value {
    serde_json::json!({
        "metadata": { "request_id": "x", "duration": 1.2, "channels": 1 },
        "results": { "channels": [{ "alternatives": [{
            "transcript": "It costs $50.",
            "confidence": 0.97,
            "words": [
                { "word": "it", "punctuated_word": "It", "confidence": 0.99, "start": 0.0, "end": 0.12 },
                { "word": "costs", "punctuated_word": "costs", "confidence": 0.98, "start": 0.12, "end": 0.5 },
                { "word": "$", "punctuated_word": "$", "confidence": 0.91, "start": 0.5, "end": 0.7 },
                { "word": "50", "punctuated_word": "50.", "confidence": 0.62, "start": 0.7, "end": 1.1 },
            ],
        }]}],
        },
    })
}

/// A backend loaded against a mock upstream that answers every listen
/// request with `response`.
async fn backend_answering(response: serde_json::Value) -> Option<(MockServer, WasmBackend)> {
    let component = component_path()?;
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/listen"))
        .respond_with(ResponseTemplate::new(200).set_body_json(response))
        .mount(&server)
        .await;
    let authority = server.address().to_string();
    let backend = WasmBackend::new(
        &component,
        vec![authority.clone()],
        "nova-3".to_string(),
        vec![
            (SECRET.to_string(), "test-key".to_string()),
            (BASE_URL.to_string(), format!("http://{authority}")),
        ],
    )
    .expect("load backend")
    .permit_loopback_egress();
    Some((server, backend))
}

fn request(words: Option<serde_json::Value>) -> serde_json::Value {
    let mut payload =
        serde_json::json!({ "audio_data": vec![0.0_f32; 1600], "sample_rate": 16000 });
    if let Some(words) = words {
        payload["options"] = serde_json::json!({ "words": words });
    }
    payload
}

/// Asked for words with `true`, the response carries them lined up with the
/// transcript, each a `text` and a `confidence` and nothing else: `$` and
/// `50.` are one word with the lower confidence.
#[tokio::test]
async fn asked_for_words_the_response_carries_them() {
    let Some((_server, backend)) = backend_answering(smart_formatted_response()).await else {
        eprintln!("skipping: component not built (run `just build-component`)");
        return;
    };
    let (status, body) = backend
        .transcribe_json(&request(Some(serde_json::json!(true))))
        .await
        .unwrap();
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body,
        serde_json::json!({
            "status": "success",
            "transcription": "It costs $50.",
            "words": [
                { "text": "It", "confidence": 0.99 },
                { "text": "costs", "confidence": 0.98 },
                { "text": "$50.", "confidence": 0.62 },
            ],
        })
    );
}

/// Not asked, or asked with `false` or a value this backend does not know,
/// the response is what it always was, byte for byte: an old daemon sees no
/// new field.
#[tokio::test]
async fn not_asked_for_words_the_response_is_unchanged() {
    let Some((_server, backend)) = backend_answering(smart_formatted_response()).await else {
        eprintln!("skipping: component not built (run `just build-component`)");
        return;
    };
    for payload in [
        request(None),
        request(Some(serde_json::json!(false))),
        request(Some(serde_json::json!("raw"))),
    ] {
        let (status, body) = backend.transcribe_raw(&payload).await.unwrap();
        assert_eq!(status, 200);
        assert_eq!(
            body,
            br#"{"status":"success","transcription":"It costs $50."}"#,
            "{}",
            String::from_utf8_lossy(&body)
        );
    }
}

/// Words that do not line up with the transcript are dropped; the
/// transcript is kept and nothing fails.
#[tokio::test]
async fn words_that_do_not_line_up_are_dropped_not_the_transcript() {
    let mut response = smart_formatted_response();
    // The spoken form where the transcript has the formatted one.
    response["results"]["channels"][0]["alternatives"][0]["words"][2] = serde_json::json!(
        { "word": "fifty", "punctuated_word": "fifty", "confidence": 0.9, "start": 0.5, "end": 0.8 }
    );
    let Some((_server, backend)) = backend_answering(response).await else {
        eprintln!("skipping: component not built (run `just build-component`)");
        return;
    };
    let (status, body) = backend
        .transcribe_json(&request(Some(serde_json::json!(true))))
        .await
        .unwrap();
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body,
        serde_json::json!({ "status": "success", "transcription": "It costs $50." })
    );
}
