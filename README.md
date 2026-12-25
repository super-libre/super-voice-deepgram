# Super Voice — Deepgram backend

[![coverage](https://img.shields.io/endpoint?url=https://super-libre.github.io/super-voice-deepgram/coverage.json)](https://super-libre.github.io/super-voice-deepgram/)

[Deepgram](https://developers.deepgram.com/docs/models-languages-overview)'s
hosted speech-to-text, `nova-3`, as a backend for
[Super Voice](https://github.com/jorge-menjivar/super-voice), on recordings and
on live audio. The audio goes to
Deepgram, so it needs an API key and a connection rather than a GPU. It hears
your vocabulary: the terms go to the model as
[keyterms](https://developers.deepgram.com/docs/keyterm) with every recording.
Deepgram takes terms, not instructions, so your prompt is not sent.

## Models

- `nova-3` sends Deepgram the recording once you stop speaking.
- `nova-3-realtime` streams the audio to Deepgram while you speak, over its
  [live audio](https://developers.deepgram.com/reference/speech-to-text/listen-streaming)
  WebSocket, and shows Deepgram's interim results as live previews. It is the
  same Deepgram model, `nova-3`.

Both take the same languages and the same vocabulary. When Super Voice asks,
both also send each word's
[confidence](https://developers.deepgram.com/docs/confidence), so a
post-processor can tell which words Deepgram was unsure of.

## What it is

The Super Voice daemon does not compile model inference in-tree. It discovers
backends and drives each one over a `/v1` HTTP contract. This is one such
backend: a sandboxed WebAssembly component that answers `POST /v1/transcribe`
and Super Voice's realtime sessions, with no network access but
`api.deepgram.com`.

## License

GPL-3.0-only. See `LICENSE`.
