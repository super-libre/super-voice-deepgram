// SPDX-License-Identifier: GPL-3.0-only
//! Realtime `ws-server` sessions against a `tokio-tungstenite` mock of
//! Deepgram's live audio WebSocket. Each test drives a consumer transport
//! through `WasmBackend::realtime_session` and checks what the component sent
//! upstream and what it told the consumer — exercising the component's full
//! bridge over the host `ws` import.
//!
//! The sessions covered:
//! 1. Deepgram speaks only after `CloseStream`. The previews and the final
//!    transcript still arrive, and the connection carried the model, the
//!    audio format, the key and the audio itself.
//! 2. Deepgram speaks *during* the audio. The preview must reach the consumer
//!    before it says `stop`, which only a bridge waiting on both streams at
//!    once can do. A half-duplex bridge deadlocks here.
//! 3. Deepgram reports an error during the audio. The session ends on it,
//!    without waiting for a `stop`.
//! 4. Deepgram closes abnormally before hearing anything. The consumer is told
//!    why rather than handed an empty transcript.
//! 5. The vocabulary goes up as keyterms, and a vocabulary Deepgram refuses
//!    costs the vocabulary, not the recording.
//! 6. A session without the API key says so.
#![allow(clippy::doc_markdown)]

mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{ConsumerStreamTransport, WasmBackend, WsFrame};
use futures::{SinkExt, StreamExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio_tungstenite::accept_hdr_async;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::handshake::server::{ErrorResponse, Request, Response};
use tokio_tungstenite::tungstenite::http::StatusCode;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;

macro_rules! component_or_skip {
    () => {
        match common::component_path() {
            Some(p) => p,
            None => {
                eprintln!("skipping: component not built (run `just build-component`)");
                return;
            }
        }
    };
}

/// How the mock Deepgram behaves once a connection is up.
#[derive(Clone, Copy)]
enum Upstream {
    /// Silent until `CloseStream`, then an interim result, a final one,
    /// `Metadata`, and a normal close.
    Finalizes,
    /// An interim result as soon as the connection is up, then as `Finalizes`.
    SpeaksEarly,
    /// An `Error` message as soon as the connection is up, then silence.
    Fails,
    /// A close with code 1011 on the first audio, before any result.
    ClosesAbnormally,
}

/// What the mock saw: each handshake's URL and `authorization` header, in
/// order, refused ones included, and the audio of the accepted connection.
#[derive(Default)]
struct Seen {
    handshakes: Vec<(String, String)>,
    audio: Vec<u8>,
}

/// A live `Results` message, its words as Deepgram sends them with smart
/// formatting on: one per transcript word, `punctuated_word` as written, and
/// each with a confidence 0.5 lower than the one before it, from 0.9.
fn results(text: &str, is_final: bool) -> WsMessage {
    let words: Vec<_> = text
        .split_whitespace()
        .enumerate()
        .map(|(i, punctuated)| {
            let at = f64::from(u32::try_from(i).unwrap()) * 0.5;
            serde_json::json!({
                "word": punctuated.trim_end_matches('.').to_lowercase(),
                "punctuated_word": punctuated,
                "confidence": 0.9 - at,
                "start": at,
                "end": at + 0.5,
            })
        })
        .collect();
    WsMessage::Text(
        serde_json::json!({
            "type": "Results",
            "channel_index": [0, 1],
            "duration": 1.0,
            "start": 0.0,
            "is_final": is_final,
            "speech_final": is_final,
            "channel": { "alternatives": [{ "transcript": text, "confidence": 0.99, "words": words }] },
        })
        .to_string()
        .into(),
    )
}

/// A mock of Deepgram's live audio endpoint. It refuses, with a 400, any
/// handshake whose URL carries a keyterm when `refuse_keyterms` is set, as
/// Deepgram does for keyterms past its limit, and accepts connections until
/// one is up.
// tungstenite's handshake callback answers a refusal as a whole HTTP response.
#[allow(clippy::result_large_err)]
async fn start_mock(behavior: Upstream, refuse_keyterms: bool) -> (String, Arc<Mutex<Seen>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let authority = listener.local_addr().unwrap().to_string();
    let seen = Arc::new(Mutex::new(Seen::default()));
    let record = Arc::clone(&seen);
    tokio::spawn(async move {
        loop {
            let Ok((tcp, _)) = listener.accept().await else {
                return;
            };
            let record_handshake = Arc::clone(&record);
            let callback = move |request: &Request, response: Response| {
                let url = request.uri().to_string();
                let auth = request
                    .headers()
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or_default()
                    .to_string();
                let refused = refuse_keyterms && url.contains("keyterm=");
                record_handshake
                    .lock()
                    .unwrap()
                    .handshakes
                    .push((url, auth));
                if refused {
                    let mut refusal = ErrorResponse::new(Some("keyterms too long".to_string()));
                    *refusal.status_mut() = StatusCode::BAD_REQUEST;
                    return Err(refusal);
                }
                Ok(response)
            };
            let Ok(mut ws) = accept_hdr_async(tcp, callback).await else {
                continue; // refused; the guest may try again
            };

            match behavior {
                Upstream::SpeaksEarly => {
                    let _ = ws.send(results("hello", false)).await;
                }
                Upstream::Fails => {
                    let error = serde_json::json!({
                        "type": "Error",
                        "variant": "DATA-0000",
                        "description": "upstream exploded",
                    });
                    let _ = ws.send(WsMessage::Text(error.to_string().into())).await;
                }
                Upstream::Finalizes | Upstream::ClosesAbnormally => {}
            }

            while let Some(Ok(msg)) = ws.next().await {
                match msg {
                    WsMessage::Binary(pcm) => {
                        record.lock().unwrap().audio.extend_from_slice(&pcm);
                        if matches!(behavior, Upstream::ClosesAbnormally) {
                            let _ = ws
                                .close(Some(CloseFrame {
                                    code: CloseCode::Error,
                                    reason: "internal".into(),
                                }))
                                .await;
                            return;
                        }
                    }
                    WsMessage::Text(t) if t.as_str().contains("CloseStream") => {
                        let _ = ws.send(results("hello wor", false)).await;
                        let _ = ws.send(results("Hello world.", true)).await;
                        let metadata = r#"{"type":"Metadata","request_id":"x","duration":0.2}"#;
                        let _ = ws.send(WsMessage::Text(metadata.into())).await;
                        let _ = ws.close(None).await;
                        return;
                    }
                    _ => {}
                }
            }
            return;
        }
    });
    (authority, seen)
}

fn backend(authority: &str, extra_headers: &[(&str, &str)], with_key: bool) -> WasmBackend {
    let path = common::component_path().expect("component built");
    let mut headers = vec![(
        "x-voice-option-base_url".to_string(),
        format!("http://{authority}"),
    )];
    if with_key {
        headers.push((
            "x-voice-secret-deepgram_api_key".to_string(),
            "test-key".to_string(),
        ));
    }
    headers.extend(
        extra_headers
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string())),
    );
    WasmBackend::new(
        &path,
        vec![authority.to_string()],
        "nova-3-realtime".to_string(),
        headers,
    )
    .expect("load backend")
    .permit_loopback_egress()
}

fn transport() -> (
    ConsumerStreamTransport,
    UnboundedSender<WsFrame>,
    UnboundedReceiver<WsFrame>,
) {
    let (consumer_tx, consumer_rx) = unbounded_channel::<WsFrame>();
    let (guest_tx, guest_rx) = unbounded_channel::<WsFrame>();
    let transport = ConsumerStreamTransport {
        incoming: consumer_rx,
        outgoing: guest_tx,
    };
    (transport, consumer_tx, guest_rx)
}

/// Collect the text frames still queued from the guest, parsed.
fn drain(rx: &mut UnboundedReceiver<WsFrame>) -> Vec<serde_json::Value> {
    let mut frames = Vec::new();
    while let Ok(frame) = rx.try_recv() {
        if let WsFrame::Text(s) = frame {
            frames.push(serde_json::from_str(&s).expect("the guest sends JSON"));
        }
    }
    frames
}

fn of_type<'a>(frames: &'a [serde_json::Value], kind: &str) -> Vec<&'a serde_json::Value> {
    frames.iter().filter(|f| f["type"] == kind).collect()
}

/// Send a whole take — `start`, two chunks of audio, `stop` — and run the
/// session to its end. Returns what the guest told the consumer.
async fn run_take(backend: &WasmBackend, start: &str) -> Vec<serde_json::Value> {
    let (transport, consumer_tx, mut guest_rx) = transport();
    consumer_tx.send(WsFrame::Text(start.to_string())).unwrap();
    consumer_tx.send(WsFrame::Binary(vec![1u8; 3200])).unwrap();
    consumer_tx.send(WsFrame::Binary(vec![2u8; 3200])).unwrap();
    consumer_tx
        .send(WsFrame::Text(r#"{"type":"stop"}"#.to_string()))
        .unwrap();
    tokio::time::timeout(Duration::from_secs(30), backend.realtime_session(transport))
        .await
        .expect("session timed out")
        .expect("session returned an error");
    drop(consumer_tx);
    drain(&mut guest_rx)
}

#[tokio::test]
async fn a_take_is_streamed_and_finalized() {
    let _path = component_or_skip!();
    let (authority, seen) = start_mock(Upstream::Finalizes, false).await;
    let backend = backend(&authority, &[], true);

    let frames = run_take(
        &backend,
        r#"{"type":"start","sample_rate":16000,"language":"en"}"#,
    )
    .await;

    let previews: Vec<_> = of_type(&frames, "preview")
        .iter()
        .map(|f| f["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(previews, ["hello wor", "Hello world."], "{frames:?}");
    let done = of_type(&frames, "done");
    assert_eq!(done.len(), 1, "{frames:?}");
    assert_eq!(done[0]["transcription"], "Hello world.");
    // Not asked for words: the done frame is what it always was.
    assert_eq!(
        done[0],
        &serde_json::json!({ "type": "done", "transcription": "Hello world." })
    );
    assert!(of_type(&frames, "error").is_empty(), "{frames:?}");

    let seen = seen.lock().unwrap();
    let [(url, auth)] = &seen.handshakes[..] else {
        panic!("expected one connection, got {:?}", seen.handshakes);
    };
    // Deepgram's own model, not the manifest's realtime name.
    assert!(url.starts_with("/v1/listen?model=nova-3&"), "{url}");
    for part in [
        "language=en",
        "interim_results=true",
        "encoding=linear16",
        "sample_rate=16000",
        "channels=1",
    ] {
        assert!(url.contains(part), "{url} lacks {part}");
    }
    assert_eq!(auth, "Token test-key");
    // The audio goes up as it came in, byte for byte.
    let mut audio = vec![1u8; 3200];
    audio.extend(vec![2u8; 3200]);
    assert_eq!(seen.audio, audio);
}

/// No language in the `start` frame means "detect it", Deepgram's `multi`.
#[tokio::test]
async fn a_take_without_a_language_detects_it() {
    let _path = component_or_skip!();
    let (authority, seen) = start_mock(Upstream::Finalizes, false).await;
    let backend = backend(&authority, &[], true);

    let frames = run_take(&backend, r#"{"type":"start","sample_rate":48000}"#).await;
    assert_eq!(of_type(&frames, "done").len(), 1, "{frames:?}");

    let url = &seen.lock().unwrap().handshakes[0].0;
    assert!(url.contains("language=multi"), "{url}");
    assert!(url.contains("sample_rate=48000"), "{url}");
}

/// The consumer withholds `stop` until it has seen a preview. A bridge that
/// forwarded all audio before reading Deepgram even once could not produce
/// that preview before `stop`, and `stop` never comes: it deadlocks, and the
/// driver's timeout says so. Full duplex satisfies both sides at once.
#[tokio::test]
async fn a_preview_arrives_while_the_consumer_is_still_sending() {
    let _path = component_or_skip!();
    let (authority, _seen) = start_mock(Upstream::SpeaksEarly, false).await;
    let backend = backend(&authority, &[], true);
    let (transport, consumer_tx, guest_rx) = transport();

    let driver = tokio::spawn(async move {
        let mut guest_rx = guest_rx;
        consumer_tx
            .send(WsFrame::Text(
                r#"{"type":"start","sample_rate":16000}"#.to_string(),
            ))
            .unwrap();
        consumer_tx.send(WsFrame::Binary(vec![0u8; 3200])).unwrap();

        // Block on the preview before conceding `stop`.
        let preview = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                match guest_rx.recv().await {
                    Some(WsFrame::Text(t)) if t.contains(r#""type":"preview""#) => break Some(t),
                    Some(_) => {}
                    None => break None,
                }
            }
        })
        .await;

        consumer_tx
            .send(WsFrame::Text(r#"{"type":"stop"}"#.to_string()))
            .unwrap();
        (preview, consumer_tx, guest_rx)
    });

    let result = tokio::time::timeout(Duration::from_secs(30), backend.realtime_session(transport))
        .await
        .expect("session timed out");
    let (preview, _held, mut guest_rx) = driver.await.unwrap();
    result.expect("session returned an error");

    let preview = preview
        .expect("no preview before stop: the bridge is not full duplex")
        .expect("the guest closed the consumer channel without previewing");
    assert!(preview.contains("hello"), "{preview}");

    let frames = drain(&mut guest_rx);
    let done = of_type(&frames, "done");
    assert_eq!(done.len(), 1, "{frames:?}");
    assert_eq!(done[0]["transcription"], "Hello world.");
}

/// An error from Deepgram ends the session while the consumer is still
/// sending: nothing it sends afterwards can change the outcome.
#[tokio::test]
async fn an_upstream_error_ends_the_session() {
    let _path = component_or_skip!();
    let (authority, _seen) = start_mock(Upstream::Fails, false).await;
    let backend = backend(&authority, &[], true);
    let (transport, consumer_tx, mut guest_rx) = transport();

    consumer_tx
        .send(WsFrame::Text(
            r#"{"type":"start","sample_rate":16000}"#.to_string(),
        ))
        .unwrap();
    consumer_tx.send(WsFrame::Binary(vec![0u8; 3200])).unwrap();
    // No `stop`, and the sender stays alive: the error alone must end it.
    tokio::time::timeout(Duration::from_secs(30), backend.realtime_session(transport))
        .await
        .expect("session waited for a stop after the upstream failed")
        .expect("session returned an error");
    drop(consumer_tx);

    let frames = drain(&mut guest_rx);
    let errors = of_type(&frames, "error");
    assert_eq!(errors.len(), 1, "{frames:?}");
    assert_eq!(errors[0]["message"], "upstream exploded");
    assert!(of_type(&frames, "done").is_empty(), "{frames:?}");
}

/// Deepgram closing abnormally before hearing anything is a failure, named,
/// rather than an empty transcript.
#[tokio::test]
async fn an_abnormal_close_with_nothing_heard_is_an_error() {
    let _path = component_or_skip!();
    let (authority, _seen) = start_mock(Upstream::ClosesAbnormally, false).await;
    let backend = backend(&authority, &[], true);
    let (transport, consumer_tx, mut guest_rx) = transport();

    consumer_tx
        .send(WsFrame::Text(
            r#"{"type":"start","sample_rate":16000}"#.to_string(),
        ))
        .unwrap();
    consumer_tx.send(WsFrame::Binary(vec![0u8; 3200])).unwrap();
    tokio::time::timeout(Duration::from_secs(30), backend.realtime_session(transport))
        .await
        .expect("session waited for a stop after the upstream closed")
        .expect("session returned an error");
    drop(consumer_tx);

    let frames = drain(&mut guest_rx);
    let errors = of_type(&frames, "error");
    assert_eq!(errors.len(), 1, "{frames:?}");
    let message = errors[0]["message"].as_str().unwrap();
    assert!(message.contains("1011"), "{message}");
    assert!(of_type(&frames, "done").is_empty(), "{frames:?}");
}

#[tokio::test]
async fn the_vocabulary_is_sent_as_keyterms() {
    let _path = component_or_skip!();
    let (authority, seen) = start_mock(Upstream::Finalizes, false).await;
    let backend = backend(
        &authority,
        &[("x-voice-vocabulary", r#"["Super Libre","Kokoro"]"#)],
        true,
    );

    let frames = run_take(&backend, r#"{"type":"start","sample_rate":16000}"#).await;
    assert_eq!(of_type(&frames, "done").len(), 1, "{frames:?}");

    let url = &seen.lock().unwrap().handshakes[0].0;
    assert!(
        url.contains("&keyterm=Super%20Libre&keyterm=Kokoro"),
        "{url}"
    );
}

/// Deepgram refuses the connection over keyterms it will not take. The
/// session connects again without them, and the take is still transcribed.
#[tokio::test]
async fn a_refused_vocabulary_costs_the_vocabulary_not_the_recording() {
    let _path = component_or_skip!();
    let (authority, seen) = start_mock(Upstream::Finalizes, true).await;
    let backend = backend(&authority, &[("x-voice-vocabulary", r#"["Kokoro"]"#)], true);

    let frames = run_take(&backend, r#"{"type":"start","sample_rate":16000}"#).await;
    let done = of_type(&frames, "done");
    assert_eq!(done.len(), 1, "{frames:?}");
    assert_eq!(done[0]["transcription"], "Hello world.");

    let seen = seen.lock().unwrap();
    let urls: Vec<_> = seen.handshakes.iter().map(|(url, _)| url).collect();
    assert_eq!(urls.len(), 2, "{urls:?}");
    assert!(urls[0].contains("keyterm=Kokoro"), "{urls:?}");
    assert!(!urls[1].contains("keyterm="), "{urls:?}");
}

#[tokio::test]
async fn a_session_without_the_api_key_says_so() {
    let _path = component_or_skip!();
    let (authority, seen) = start_mock(Upstream::Finalizes, false).await;
    let backend = backend(&authority, &[], false);

    let frames = run_take(&backend, r#"{"type":"start","sample_rate":16000}"#).await;
    let errors = of_type(&frames, "error");
    assert_eq!(errors.len(), 1, "{frames:?}");
    assert!(
        errors[0]["message"]
            .as_str()
            .unwrap()
            .contains("Deepgram API key not set"),
        "{frames:?}"
    );
    assert_eq!(
        seen.lock().unwrap().handshakes,
        Vec::<(String, String)>::new()
    );
}

#[tokio::test]
async fn a_bad_start_frame_is_refused() {
    let _path = component_or_skip!();
    let (authority, seen) = start_mock(Upstream::Finalizes, false).await;
    let backend = backend(&authority, &[], true);

    let frames = run_take(&backend, r#"{"type":"begin"}"#).await;
    let errors = of_type(&frames, "error");
    assert_eq!(errors.len(), 1, "{frames:?}");
    assert_eq!(errors[0]["message"], "invalid start frame");
    assert_eq!(
        seen.lock().unwrap().handshakes,
        Vec::<(String, String)>::new()
    );
}

/// Asked for words in the `start` frame, with `true`, the `done` frame
/// carries the final results' words, each a `text` and a `confidence` and
/// nothing else; the interim result's words are not kept.
#[tokio::test]
async fn asked_for_words_the_done_frame_carries_them() {
    let _path = component_or_skip!();
    let (authority, _seen) = start_mock(Upstream::Finalizes, false).await;
    let backend = backend(&authority, &[], true);

    let start = r#"{"type":"start","sample_rate":16000,"language":"en","words":true}"#;
    let frames = run_take(&backend, start).await;
    let done = of_type(&frames, "done");
    assert_eq!(done.len(), 1, "{frames:?}");
    assert_eq!(
        done[0],
        &serde_json::json!({
            "type": "done",
            "transcription": "Hello world.",
            "words": [
                { "text": "Hello", "confidence": 0.9 },
                { "text": "world.", "confidence": 0.4 },
            ],
        })
    );
    // Previews never carry words.
    assert!(
        of_type(&frames, "preview")
            .iter()
            .all(|f| f.get("words").is_none()),
        "{frames:?}"
    );
}
