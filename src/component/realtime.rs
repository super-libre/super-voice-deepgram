// SPDX-License-Identifier: GPL-3.0-only
//! Deepgram live transcription over a realtime WebSocket session.
//!
//! Bridges a consumer WebSocket session to Deepgram's live audio API
//! (`wss://api.deepgram.com/v1/listen`).
//!
//! ## Full duplex
//! The session waits on the consumer and the upstream at the same time, via
//! `subscribe` on both and one `wasi:io/poll`. A `Results` message therefore
//! reaches the consumer as a preview while audio is still going up, which is
//! what makes the previews live. Readiness is non-destructive: the frame that
//! made a pollable ready is still returned by the next `recv` on that
//! resource, so polling never costs a frame.
//!
//! Once the consumer stops, the session sends Deepgram `CloseStream`, which
//! makes it transcribe what it still holds, send those results and close.
//! Only the upstream can still speak then, so the loop drops the consumer from
//! the poll set and reads the upstream directly to completion.
//!
//! The pure frame-parsing and payload-building helpers (`parse_start`,
//! `is_stop`, `stream_url`, `classify_upstream_event`, `Transcript`,
//! `preview_json`/`done_json`/`error_json`) live in the crate root so they
//! compile and unit-test on the host; this module wires them to the wasm-only
//! `super-engine:realtime` resources.

use super::exports::super_engine::realtime::ws_server::Guest as WsServerGuest;
use super::super_engine::realtime::ws::{self, ConsumerStream, WsError, WsFrame, WsStream};
use super::wasi::io::poll;
use crate::{Transcript, UpstreamEvent};

/// Index of the consumer's pollable in the poll set, and of the upstream's.
/// `poll` answers with indices into the slice it was given.
const CONSUMER: u32 = 0;
const UPSTREAM: u32 = 1;

const DEFAULT_MODEL: &str = "nova-3-realtime";

impl WsServerGuest for super::Component {
    fn handle(headers: Vec<(String, Vec<u8>)>, consumer: ConsumerStream) -> Result<(), WsError> {
        run(&headers, &consumer)
    }
}

fn run(headers: &[(String, Vec<u8>)], consumer: &ConsumerStream) -> Result<(), WsError> {
    let Some(api_key) = crate::header(headers, "x-voice-secret-deepgram_api_key") else {
        let _ = consumer.send_text(&crate::error_json(super::MISSING_KEY_DETAIL));
        return Ok(());
    };
    let base_url = super::base_url(headers);
    let model =
        crate::header(headers, "x-voice-model").unwrap_or_else(|| DEFAULT_MODEL.to_string());
    let model = crate::upstream_model(&model);

    // 1. Read and validate the consumer's `start` frame. Deepgram takes the
    //    audio format and the language in the URL, so they must be known
    //    before connecting.
    let crate::Start {
        sample_rate,
        language,
        words: want_words,
    } = match consumer.recv()? {
        WsFrame::Text(s) => match crate::parse_start(&s) {
            Ok(start) => start,
            Err(e) => {
                let _ = consumer.send_text(&crate::error_json(&e));
                return Ok(());
            }
        },
        WsFrame::Close(_) => return Ok(()), // consumer hung up before starting
        WsFrame::Binary(_) => {
            let _ = consumer.send_text(&crate::error_json("audio before start frame"));
            return Ok(());
        }
    };

    // 2. Open the upstream, with the user's vocabulary as keyterms. Deepgram
    //    refuses the whole connection over keyterms it will not take, and a
    //    vocabulary it refuses should cost the vocabulary, not the recording,
    //    so the session connects again without them.
    let keyterms = crate::keyterms(crate::header(headers, "x-voice-vocabulary").as_deref());
    let connect = |keyterms: &[String]| {
        let url = crate::stream_url(&base_url, model, language.as_deref(), sample_rate, keyterms);
        ws::connect(
            &url,
            &[(
                "authorization".to_string(),
                format!("Token {api_key}").into_bytes(),
            )],
        )
    };
    let upstream = match connect(&keyterms) {
        Err(_) if !keyterms.is_empty() => connect(&[]),
        result => result,
    };
    let upstream = match upstream {
        Ok(u) => u,
        Err(e) => {
            let _ = consumer.send_text(&crate::error_json(&format!(
                "upstream connect failed: {e:?}"
            )));
            return Ok(());
        }
    };

    // 3. Pump both directions at once for as long as the consumer is sending.
    //    Audio goes up as it arrives and transcripts come down as they arrive,
    //    rather than one after the other.
    let mut transcript = Transcript::default();
    let mut input_open = true;
    while input_open {
        let consumer_ready = consumer.subscribe();
        let upstream_ready = upstream.subscribe();
        let ready = poll::poll(&[&consumer_ready, &upstream_ready]);

        // Both can be ready at once, and each is handled on its own: the frame
        // that made a pollable ready is still waiting on that resource.
        if ready.contains(&CONSUMER) {
            match forward_consumer_frame(consumer, &upstream) {
                Input::Open => {}
                Input::Ended => {
                    if let Err(e) = upstream.send_text(crate::CLOSE_STREAM) {
                        let _ = consumer
                            .send_text(&crate::error_json(&format!("close stream failed: {e:?}")));
                        return Ok(());
                    }
                    input_open = false;
                }
                Input::Failed => return Ok(()),
            }
        }
        if ready.contains(&UPSTREAM)
            && read_upstream(&upstream, consumer, &mut transcript, want_words)
        {
            // The upstream finished or failed while the consumer was still
            // sending. Nothing further can change the outcome.
            let _ = consumer.close();
            return Ok(());
        }
    }

    // 4. The input is closed, so only the upstream can still speak. Read it to
    //    completion without polling a consumer that has nothing left to say.
    while !read_upstream(&upstream, consumer, &mut transcript, want_words) {}
    let _ = consumer.close();
    Ok(())
}

/// What the consumer's latest frame means for the session.
enum Input {
    /// More audio may follow.
    Open,
    /// The consumer said `stop` or hung up; finalize the upstream input.
    Ended,
    /// The upstream could not be written to; the session is over.
    Failed,
}

/// Read one consumer frame and forward it upstream.
///
/// A consumer that has gone away is treated as a `stop` rather than an error:
/// the audio it did send is still worth transcribing, and the upstream owes a
/// final transcript for it.
fn forward_consumer_frame(consumer: &ConsumerStream, upstream: &WsStream) -> Input {
    match consumer.recv() {
        // Deepgram takes the consumer's PCM as it is: raw linear16 mono at
        // the rate the URL declares.
        Ok(WsFrame::Binary(pcm)) => {
            if let Err(e) = upstream.send_binary(&pcm) {
                let _ =
                    consumer.send_text(&crate::error_json(&format!("upstream send failed: {e:?}")));
                return Input::Failed;
            }
            Input::Open
        }
        Ok(WsFrame::Text(s)) if crate::is_stop(&s) => Input::Ended,
        Ok(WsFrame::Text(_)) => Input::Open, // ignore unknown control frames
        Ok(WsFrame::Close(_)) | Err(WsError::Closed) => Input::Ended,
        Err(e) => {
            let _ = consumer.send_text(&crate::error_json(&format!("consumer recv failed: {e:?}")));
            Input::Failed
        }
    }
}

/// Read one upstream frame and relay what it means to the consumer. Returns
/// `true` when the session is over (the upstream closed or failed), `false`
/// to keep reading. The `done` frame carries the words when `want_words`.
fn read_upstream(
    upstream: &WsStream,
    consumer: &ConsumerStream,
    transcript: &mut Transcript,
    want_words: bool,
) -> bool {
    let done = |transcript: &Transcript| {
        let words = if want_words { transcript.words() } else { None };
        crate::done_json(&transcript.text(), words)
    };
    match upstream.recv() {
        Ok(WsFrame::Text(s)) => handle_upstream_event(&s, consumer, transcript),
        Ok(WsFrame::Binary(_)) => false, // Deepgram sends JSON text; ignore binary
        Ok(WsFrame::Close(close)) => {
            // Deepgram closes normally once `CloseStream` is done. Any other
            // close, with nothing heard, is a failure worth naming; with words
            // heard, the words are kept.
            if crate::is_normal_close(close.code) || !transcript.text().is_empty() {
                let _ = consumer.send_text(&done(transcript));
            } else {
                let _ = consumer.send_text(&crate::error_json(&format!(
                    "upstream closed: {} {}",
                    close.code, close.reason
                )));
            }
            true
        }
        Err(WsError::Closed) => {
            let _ = consumer.send_text(&done(transcript));
            true
        }
        Err(e) => {
            let _ = consumer.send_text(&crate::error_json(&format!("upstream recv failed: {e:?}")));
            true
        }
    }
}

/// Handle one upstream JSON event. Returns `true` when the session is over
/// (an error), `false` to keep reading.
fn handle_upstream_event(s: &str, consumer: &ConsumerStream, transcript: &mut Transcript) -> bool {
    let changed = match crate::classify_upstream_event(s) {
        UpstreamEvent::Interim(text) => transcript.interim(text),
        UpstreamEvent::Final(text, words) => transcript.finalize(text, words),
        UpstreamEvent::Error(msg) => {
            let _ = consumer.send_text(&crate::error_json(&msg));
            return true;
        }
        UpstreamEvent::Ignore => false,
    };
    if changed {
        let _ = consumer.send_text(&crate::preview_json(&transcript.text()));
    }
    false
}
