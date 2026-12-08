// SPDX-License-Identifier: GPL-3.0-only
//! Optional live tests against the real Deepgram API. Transcribe a real WAV,
//! once as a recording and once streamed through a realtime session.
//! Gated — self-skip unless explicitly enabled, so they never run in hosted CI.
//!
//! Enable with:
//!   SUPER_VOICE_TEST_DEEPGRAM=1 DEEPGRAM_API_KEY=... \
//!   SUPER_VOICE_TEST_AUDIO=/path/to/mono.wav \
//!   just build-component && cargo test --test live_deepgram -- --nocapture
//! Optionally set SUPER_VOICE_TEST_EXPECT to a phrase each result must contain.
#![allow(clippy::doc_markdown)]

mod common;

use std::time::Duration;

use common::{ConsumerStreamTransport, WasmBackend, WsFrame, component_path};

const SECRET: &str = "x-voice-secret-deepgram_api_key";

#[tokio::test]
async fn live_deepgram() {
    if std::env::var("SUPER_VOICE_TEST_DEEPGRAM").is_err() {
        return;
    }
    let Some(component) = component_path() else {
        eprintln!("skipping: component not built (run `just build-component`)");
        return;
    };

    let key =
        std::env::var("DEEPGRAM_API_KEY").expect("DEEPGRAM_API_KEY must be set for the live test");
    let audio_path = std::env::var("SUPER_VOICE_TEST_AUDIO")
        .expect("SUPER_VOICE_TEST_AUDIO must point to a WAV");
    let (samples, sample_rate) = read_wav_mono_f32(&audio_path);

    let mut backend = WasmBackend::new(
        &component,
        vec!["api.deepgram.com".to_string()],
        "nova-3".to_string(),
        vec![(SECRET.to_string(), key)],
    )
    .expect("load backend");

    let text = backend
        .transcribe_audio(&samples, sample_rate)
        .await
        .expect("live transcription should succeed");
    println!(
        "\n=== LIVE DEEPGRAM TRANSCRIPTION ===\n{text}\n===================================\n"
    );
    assert!(
        !text.trim().is_empty(),
        "expected a non-empty transcription"
    );
    if let Ok(expect) = std::env::var("SUPER_VOICE_TEST_EXPECT") {
        assert!(
            text.to_lowercase().contains(&expect.to_lowercase()),
            "transcription {text:?} did not contain {expect:?}"
        );
    }
}

/// Stream the WAV through `nova-3-realtime` the way the daemon does: a `start`
/// frame, PCM16 in 100 ms chunks, then `stop`. The previews are printed once
/// the session ends; the `done` frame is the transcript.
#[tokio::test]
async fn live_deepgram_realtime() {
    if std::env::var("SUPER_VOICE_TEST_DEEPGRAM").is_err() {
        return;
    }
    let Some(component) = component_path() else {
        eprintln!("skipping: component not built (run `just build-component`)");
        return;
    };

    let key =
        std::env::var("DEEPGRAM_API_KEY").expect("DEEPGRAM_API_KEY must be set for the live test");
    let audio_path = std::env::var("SUPER_VOICE_TEST_AUDIO")
        .expect("SUPER_VOICE_TEST_AUDIO must point to a WAV");
    let (samples, sample_rate) = read_wav_mono_f32(&audio_path);

    let backend = WasmBackend::new(
        &component,
        vec!["api.deepgram.com".to_string()],
        "nova-3-realtime".to_string(),
        vec![(SECRET.to_string(), key)],
    )
    .expect("load backend");

    let (consumer_tx, consumer_rx) = tokio::sync::mpsc::unbounded_channel::<WsFrame>();
    let (guest_tx, mut guest_rx) = tokio::sync::mpsc::unbounded_channel::<WsFrame>();
    let transport = ConsumerStreamTransport {
        incoming: consumer_rx,
        outgoing: guest_tx,
    };
    let start = serde_json::json!({ "type": "start", "sample_rate": sample_rate });
    consumer_tx.send(WsFrame::Text(start.to_string())).unwrap();
    let chunk = (sample_rate / 10) as usize;
    for samples in samples.chunks(chunk) {
        consumer_tx.send(WsFrame::Binary(pcm16(samples))).unwrap();
    }
    consumer_tx
        .send(WsFrame::Text(r#"{"type":"stop"}"#.to_string()))
        .unwrap();

    tokio::time::timeout(
        Duration::from_secs(120),
        backend.realtime_session(transport),
    )
    .await
    .expect("live session timed out")
    .expect("live session failed");
    drop(consumer_tx);

    let mut text = None;
    while let Ok(frame) = guest_rx.try_recv() {
        let WsFrame::Text(s) = frame else { continue };
        let frame: serde_json::Value = serde_json::from_str(&s).unwrap();
        match frame["type"].as_str() {
            Some("preview") => println!("preview: {}", frame["text"]),
            Some("done") => text = frame["transcription"].as_str().map(str::to_string),
            _ => panic!("live session reported {frame}"),
        }
    }
    let text = text.expect("the live session sent no done frame");
    println!(
        "\n=== LIVE DEEPGRAM REALTIME TRANSCRIPTION ===\n{text}\n============================================\n"
    );
    assert!(
        !text.trim().is_empty(),
        "expected a non-empty transcription"
    );
    if let Ok(expect) = std::env::var("SUPER_VOICE_TEST_EXPECT") {
        assert!(
            text.to_lowercase().contains(&expect.to_lowercase()),
            "transcription {text:?} did not contain {expect:?}"
        );
    }
}

/// f32 samples as the little-endian PCM16 the realtime contract carries.
#[allow(clippy::cast_possible_truncation)] // clamped to i16's range first
fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16).to_le_bytes())
        .collect()
}

/// Decode a mono WAV file to f32 samples (test helper).
fn read_wav_mono_f32(path: &str) -> (Vec<f32>, u32) {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| f32::from(s.expect("sample")) / f32::from(i16::MAX))
            .collect(),
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.expect("sample"))
            .collect(),
    };
    (samples, spec.sample_rate)
}
