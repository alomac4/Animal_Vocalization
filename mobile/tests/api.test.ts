import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ApiError, dogStatisticText, normalizeUrl, request, responseError, stageLabel, type Job } from '../src/api';

test('HTTPS connection normalization', () => {
  assert.equal(normalizeUrl(' https://pc.example.ts.net:8443/ '), 'https://pc.example.ts.net:8443');
  for (const value of ['http://pc:8000', 'https://user:password@pc', 'https://pc/jobs', 'https://pc?token=x', 'https://pc#secret']) {
    assert.throws(() => normalizeUrl(value));
  }
});
test('server errors remain actionable', () => {
  assert.equal(responseError(413, '{"detail":"Video too big"}').message, 'Video too big');
  assert.equal(responseError(502, '<html>proxy error</html>').message, 'Server request failed (502).');
  assert.equal(responseError(404, '{"detail":"Expired"}').status, 404);
  assert.ok(responseError(404, '') instanceof ApiError);
});

test('authenticated requests parse responses and allow empty DELETE responses', async () => {
  const originalFetch = globalThis.fetch;
  const calls: Array<{ url: string; method: string; token: string | null }> = [];
  globalThis.fetch = async (input, options) => {
    calls.push({ url: String(input), method: String(options?.method), token: new Headers(options?.headers).get('Authorization') });
    return options?.method === 'DELETE' ? new Response(null, { status: 204 }) : Response.json({ status: 'ok' });
  };
  try {
    const connection = { url: 'https://pc.example.ts.net:8443', token: 'private-token' };
    assert.deepEqual(await request(connection, '/health'), { status: 'ok' });
    assert.equal(await request(connection, '/jobs/test', 'DELETE'), undefined);
    assert.deepEqual(calls, [
      { url: `${connection.url}/health`, method: 'GET', token: 'Bearer private-token' },
      { url: `${connection.url}/jobs/test`, method: 'DELETE', token: 'Bearer private-token' },
    ]);
    globalThis.fetch = async () => Response.json({ detail: 'Video expired' }, { status: 404 });
    await assert.rejects(request(connection, '/jobs/test'), (error: unknown) => error instanceof ApiError && error.status === 404 && error.message === 'Video expired');
  } finally { globalThis.fetch = originalFetch; }
});
test('processing labels do not invent progress', () => {
  assert.equal(stageLabel(null, true), 'Uploading your video');
  assert.equal(stageLabel({ status: 'detecting' } as Job, false), 'Detecting dogs & checking breeds');
  assert.equal(stageLabel({ status: 'rendering' } as Job, false), 'Preparing the final video');
});

test('dog statistics show the same video ID and handle unknown breeds', () => {
  const dog = { dog_id: 1, name: 'Dog #1', breed: 'beagle', votes: 4, known_votes: 6 };
  assert.equal(dogStatisticText(dog), 'Dog #1: beagle');
  assert.equal(dogStatisticText({ ...dog, breed: null }), 'Dog #1: Breed unknown');
  assert.equal(dogStatisticText({ ...dog, breed: '  ' }), 'Dog #1: Breed unknown');
});

test('job requests preserve final dog statistics separately from the video path', async () => {
  const originalFetch = globalThis.fetch;
  const statistics = [{ dog_id: 1, name: 'Dog #1', breed: 'pug', votes: 4, known_votes: 5 },
    { dog_id: 2, name: 'Dog #2', breed: null, votes: 0, known_votes: 0 }];
  globalThis.fetch = async () => Response.json({ status: 'ready', dog_statistics: statistics, video_path: '/jobs/test/video' });
  try {
    const job = await request<Job>({ url: 'https://pc.example.ts.net:8443', token: 'test' }, '/jobs/test');
    assert.deepEqual(job.dog_statistics, statistics);
    assert.equal(job.video_path, '/jobs/test/video');
  } finally { globalThis.fetch = originalFetch; }
});
// Optional experimental metadata is parsed without importing native Expo modules.
import { AUDIO_VISUAL_UNCERTAINTY, AudioVisualExportError, audioVisualExportRequest,
  audioVisualSummary, barkAnalysisSummary, barkTimestamp, BARK_TIMING_NOTE, downloadAudioVisualExport, type AudioVisualFormat, type AudioVisualDownloadIO } from '../src/audioVisual';

function soundJob(status: string = 'ready'): Pick<Job, 'id' | 'audio_visual'> {
  return { id: 'job_123', audio_visual: {
    status, experimental: true, calibration_status: 'uncalibrated', identity_status: 'not_run',
    event_count: status === 'ready' ? 2 : null, error: null,
    exports: status === 'ready' ? { jsonl: '/jobs/job_123/audio-visual/jsonl', csv: '/jobs/job_123/audio-visual/csv' } : null,
  } };
}
const soundConnection = { url: 'https://pc.example.ts.net:8443', token: 'test-only-sound-token' };

test('older backend payloads cause no optional UI or download calls', async () => {
  assert.equal(audioVisualSummary({ id: 'old-job' }), null);
  assert.equal(audioVisualSummary({ id: 'old-job', audio_visual: null }), null);
  assert.equal(audioVisualSummary(null), null);
  let calls = 0;
  const io: AudioVisualDownloadIO = {
    createTask: () => { calls++; throw new Error('must not run'); }, deletePartial: async () => { calls++; },
  };
  await assert.rejects(downloadAudioVisualExport(soundConnection, { id: 'old-job' }, 'csv', 'file:///cache/', io), AudioVisualExportError);
  assert.equal(calls, 0);
});

test('sound states remain experimental, unknown and compatible with extra metadata', () => {
  assert.equal(audioVisualSummary(soundJob('pending'))?.state, 'processing');
  assert.equal(audioVisualSummary(soundJob('processing'))?.formats.length, 0);
  const failed = soundJob('failed');
  (failed.audio_visual as Record<string, unknown>).error = 'token/private/model/path';
  assert.equal(audioVisualSummary(failed)?.state, 'failed');
  assert.ok(!audioVisualSummary(failed)?.message.includes('private'));
  assert.equal(audioVisualSummary(soundJob('future-status'))?.state, 'missing');
  const ready = soundJob();
  (ready.audio_visual as Record<string, unknown>).future_extra = { dog_id: 'not an identity label' };
  assert.deepEqual(audioVisualSummary(ready)?.formats, ['jsonl', 'csv']);
  assert.ok(AUDIO_VISUAL_UNCERTAINTY.includes('unknown'));
  const zero = soundJob();
  (zero.audio_visual as Record<string, unknown>).event_count = 0;
  assert.equal(audioVisualSummary(zero)?.eventCount, 0);
  assert.equal(audioVisualSummary(zero)?.formats.length, 2);
  assert.ok(audioVisualSummary(zero)?.message.includes('flagged'));
});

test('unsupported or malformed sound metadata never enables an export', () => {
  for (const value of [[], 'ready', { status: 'ready' },
    { ...(soundJob().audio_visual as object), event_count: Number.NaN },
    { ...(soundJob().audio_visual as object), event_count: -1 },
    { ...(soundJob().audio_visual as object), identity_status: 'known' },
    { ...(soundJob().audio_visual as object), calibration_status: 'unknown' }]) {
    assert.equal(audioVisualSummary({ id: 'job_123', audio_visual: value })?.formats.length, 0);
  }
  const job = soundJob();
  (job.audio_visual as Record<string, unknown>).exports = {
    jsonl: 'https://elsewhere.example/steal', csv: '/jobs/other-job/audio-visual/csv',
  };
  assert.equal(audioVisualSummary(job)?.formats.length, 0);
  assert.throws(() => audioVisualExportRequest(soundConnection, job, 'jsonl'), AudioVisualExportError);
});

test('sound export URLs, authorization and filenames are constrained to the active job', () => {
  const plan = audioVisualExportRequest(soundConnection, soundJob(), 'csv');
  assert.equal(plan.url, 'https://pc.example.ts.net:8443/jobs/job_123/audio-visual/csv');
  assert.equal(plan.headers.Authorization, 'Bearer test-only-sound-token');
  assert.equal(plan.fileName, 'bark_audio_visual_job_123.csv');
  assert.equal(plan.mimeType, 'text/csv');
  assert.equal(audioVisualExportRequest(soundConnection, soundJob(), 'jsonl').mimeType, 'application/x-ndjson');
  for (const id of ['../escape', 'job/other', 'job%2Fother', 'job?token=secret', '']) {
    assert.throws(() => audioVisualExportRequest(soundConnection, { ...soundJob(), id }, 'csv'), AudioVisualExportError);
  }
  assert.throws(() => audioVisualExportRequest(soundConnection, soundJob(), '../csv' as AudioVisualFormat), AudioVisualExportError);
  assert.throws(() => audioVisualExportRequest({ ...soundConnection, url: 'http://pc' }, soundJob(), 'csv'), AudioVisualExportError);
});

test('sound downloads keep auth and remove failed partial files', async () => {
  const calls: Array<unknown> = [];
  const io: AudioVisualDownloadIO = {
    createTask: (url, destination, headers) => {
      calls.push({ url, destination, headers });
      return { downloadAsync: async () => ({ status: 200, uri: destination }), cancelAsync: async () => {} };
    }, deletePartial: async destination => { calls.push({ deleted: destination }); },
  };
  const result = await downloadAudioVisualExport(soundConnection, soundJob(), 'csv', 'file:///cache/bark/', io);
  assert.equal(result.uri, 'file:///cache/bark/bark_audio_visual_job_123.csv');
  assert.deepEqual(calls, [{ url: 'https://pc.example.ts.net:8443/jobs/job_123/audio-visual/csv',
    destination: result.uri, headers: { Authorization: 'Bearer test-only-sound-token' } }]);
  for (const status of [401, 403, 404, 409, 500]) {
    const deleted: string[] = [];
    await assert.rejects(downloadAudioVisualExport(soundConnection, soundJob(), 'jsonl', 'file:///cache/', {
      createTask: () => ({ downloadAsync: async () => ({ status, uri: 'unexpected' }), cancelAsync: async () => {} }),
      deletePartial: async destination => { deleted.push(destination); },
    }), error => status < 500 ? error instanceof ApiError && error.status === status : error instanceof AudioVisualExportError);
    assert.deepEqual(deleted, ['file:///cache/bark_audio_visual_job_123.jsonl']);
  }
});

test('native download errors and unexpected returned paths are sanitized', async () => {
  for (const outcome of ['throw', 'missing', 'wrong-path']) {
    const deleted: string[] = [];
    const io: AudioVisualDownloadIO = {
      createTask: () => ({ downloadAsync: async () => {
        if (outcome === 'throw') throw new Error('native-file-path-and-private-details');
        return outcome === 'missing' ? undefined : { status: 200, uri: 'file:///other-owner-document' };
      }, cancelAsync: async () => {} }),
      deletePartial: async destination => { deleted.push(destination); },
    };
    await assert.rejects(downloadAudioVisualExport(soundConnection, soundJob(), 'csv', 'file:///cache/', io),
      error => error instanceof AudioVisualExportError && !error.message.includes('private'));
    assert.deepEqual(deleted, ['file:///cache/bark_audio_visual_job_123.csv']);
  }
});

test('sound export cancellation is prompt and handles a late native completion', async () => {
  const controller = new AbortController();
  let cancelCalls = 0;
  let finish!: (value: { status: number; uri: string }) => void;
  const deleted: string[] = [];
  const io: AudioVisualDownloadIO = {
    createTask: () => ({ downloadAsync: () => new Promise(resolve => { finish = resolve; }),
      cancelAsync: async () => { cancelCalls++; } }),
    deletePartial: async destination => { deleted.push(destination); },
  };
  const pending = downloadAudioVisualExport(soundConnection, soundJob(), 'csv', 'file:///cache/', io, controller.signal);
  controller.abort();
  await assert.rejects(pending, error => error instanceof AudioVisualExportError && error.message === 'Sound export cancelled.');
  assert.equal(cancelCalls, 1);
  assert.equal(deleted[0], 'file:///cache/bark_audio_visual_job_123.csv');
  finish({ status: 200, uri: 'file:///cache/bark_audio_visual_job_123.csv' });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(deleted.length, 2);
  let started = false;
  await assert.rejects(downloadAudioVisualExport(soundConnection, soundJob(), 'csv', 'file:///cache/', {
    ...io, createTask: () => { started = true; throw new Error('must not run'); },
  }, controller.signal), AudioVisualExportError);
  assert.equal(started, false);
});


function barkJob(count = 2): Pick<Job, 'id' | 'audio_visual'> {
  const job = soundJob();
  (job.audio_visual as Record<string, unknown>).bark_analysis = {
    status: 'ready', bark_count: count, events: Array.from({ length: count }, (_, i) => ({
      start_seconds: 5.5 + i, end_seconds: 6.5 + i, source_status: 'unknown', seek_seconds: 5.5 + i,
    })), events_truncated: false, analyzed_duration_seconds: 20, source_status: 'unknown',
    calibration_status: 'uncalibrated', boundary_status: 'coarse_model_window', audio_stream_index: 1,
    timestamp_reference: 'original_video_start', timing_status: 'container_clock_only', seek_target: 'original_video', seek_status: 'available',
    physical_alignment_verified: false, audio_status: 'present', timeline_duration_seconds: 200,
  };
  return job;
}

function barkMetadata(job: Pick<Job, 'id' | 'audio_visual'>): Record<string, unknown> {
  return (job.audio_visual as Record<string, Record<string, unknown>>).bark_analysis;
}

test('bark details are optional on older servers and remain hidden until sound results are ready', () => {
  assert.equal(barkAnalysisSummary(null), null);
  assert.equal(barkAnalysisSummary({ id: 'old' }), null);
  assert.equal(barkAnalysisSummary(soundJob()), null);
  const pending = barkJob();
  (pending.audio_visual as Record<string, unknown>).status = 'processing';
  assert.equal(barkAnalysisSummary(pending), null);
});

test('bark intervals use original-clip times without inventing confidence or dog identity', () => {
  const job = barkJob();
  barkMetadata(job).ignored_future_dog_id = 99;
  const parsed = barkAnalysisSummary(job)!;
  assert.equal(parsed.state, 'ready');
  assert.equal(parsed.barkCount, 2);
  assert.deepEqual(parsed.events, [
    { startSeconds: 5.5, endSeconds: 6.5, timeLabel: '0:05.50–0:06.50', seekSeconds: 5.5 },
    { startSeconds: 6.5, endSeconds: 7.5, timeLabel: '0:06.50–0:07.50', seekSeconds: 6.5 },
  ]);
  assert.equal(parsed.hiddenCount, 0);
  assert.ok(BARK_TIMING_NOTE.includes('approximate'));
  assert.ok(!JSON.stringify(parsed).includes('99'));
  assert.equal(barkTimestamp(59.995), '1:00.00');
  assert.equal(barkTimestamp(3600), '60:00.00');
  for (const invalid of [Number.NaN, Infinity, -0.01, Number.MAX_SAFE_INTEGER]) {
    assert.throws(() => barkTimestamp(invalid));
  }
});

test('missing audio, unavailable bark analysis and no proposals stay distinct', () => {
  const zero = barkAnalysisSummary(barkJob(0))!;
  assert.equal(zero.state, 'ready');
  assert.equal(zero.barkCount, 0);
  assert.ok(zero.message.includes('does not rule out barking'));
  for (const status of ['missing_audio', 'unavailable']) {
    const job = barkJob();
    (job.audio_visual as Record<string, unknown>).bark_analysis = { status, audio_status: status === 'missing_audio' ? 'missing_audio' : 'present', bark_count: null, error: 'private/server/path' };
    const result = barkAnalysisSummary(job)!;
    assert.equal(result.state, status);
    assert.equal(result.barkCount, null);
    assert.deepEqual(result.events, []);
    assert.ok(!result.message.includes('private'));
  }
});

test('malformed or unsupported bark contracts cannot produce a misleading count or timeline', () => {
  for (const changes of [
    { source_status: 'dog_1' }, { calibration_status: 'calibrated' },
    { status: 'missing_audio', audio_status: 'present' },
    { physical_alignment_verified: true }, { timestamp_reference: 'selected_audio_start' },
    { analyzed_duration_seconds: Infinity }, { analyzed_duration_seconds: 0 },
    { timeline_duration_seconds: 0 }, { timeline_duration_seconds: Infinity }, { timeline_duration_seconds: 6 },
    { bark_count: Number.MAX_SAFE_INTEGER + 1 }, { bark_count: 1 }, { events_truncated: true },
    { events: Array.from({ length: 129 }, () => ({ start_seconds: 1, end_seconds: 2, source_status: 'unknown' })), bark_count: 129 },
    { events: [] },
    { events: [{ start_seconds: -1, end_seconds: 2, source_status: 'unknown' }], bark_count: 1 },
    { events: [{ start_seconds: 1, end_seconds: 1, source_status: 'unknown' }], bark_count: 1 },
    { events: [{ start_seconds: 1, end_seconds: Infinity, source_status: 'unknown' }], bark_count: 1 },
    { events: [{ start_seconds: 1, end_seconds: 2, source_status: 'dog_1' }], bark_count: 1 },
    { events: [{ start_seconds: 3, end_seconds: 4, source_status: 'unknown' }, { start_seconds: 1, end_seconds: 2, source_status: 'unknown' }] },
  ]) {
    const job = barkJob();
    Object.assign(barkMetadata(job), changes);
    const parsed = barkAnalysisSummary(job)!;
    assert.equal(parsed.state, 'unavailable', JSON.stringify(changes));
    assert.equal(parsed.barkCount, null);
    assert.deepEqual(parsed.events, []);
  }
});

test('long bark lists are bounded while preserving total count and export availability', () => {
  const job = barkJob(128);
  Object.assign(barkMetadata(job), { bark_count: 150, events_truncated: true, analyzed_duration_seconds: 200 });
  const parsed = barkAnalysisSummary(job)!;
  assert.equal(parsed.events.length, 12);
  assert.equal(parsed.barkCount, 150);
  assert.equal(parsed.hiddenCount, 138);
  assert.deepEqual(audioVisualSummary(job)?.formats, ['jsonl', 'csv']);
});


test('delayed audio uses the original video timeline rather than audio duration as a time limit', () => {
  const job = barkJob(1);
  Object.assign(barkMetadata(job), { analyzed_duration_seconds: 10, timeline_duration_seconds: 15,
    events: [{ start_seconds: 11, end_seconds: 12, source_status: 'unknown' }] });
  const summary = barkAnalysisSummary(job)!;
  assert.equal(summary.state, 'ready');
  assert.equal(summary.events[0].timeLabel, '0:11.00–0:12.00');
});


// The queue uses the same player properties/events as Expo57, without native modules in tests.
import { createVideoSeekController, VideoSeekError, type SeekableVideoPlayer } from '../src/videoSeek';

function seekPlayer(status = 'readyToPlay', duration = 20) {
  let plays = 0;
  const player: SeekableVideoPlayer = { status, duration, currentTime: 0, play: () => { plays++; } };
  return { player, plays: () => plays };
}
const seekTarget = { jobId: 'job_seek', uri: 'file:///private-cache/original.mp4' };

test('bark seek queues while loading and then jumps and plays once', () => {
  const queue = createVideoSeekController(seekTarget);
  const io = seekPlayer('loading', 0);
  assert.equal(queue.request({ ...seekTarget, id: 1, seconds: 6.5 }), true);
  assert.equal(queue.flush(io.player), 'pending');
  assert.equal(io.plays(), 0);
  io.player.status = 'readyToPlay'; io.player.duration = 20;
  assert.equal(queue.flush(io.player), 'applied');
  assert.equal(io.player.currentTime, 6.5);
  assert.equal(io.plays(), 1);
  io.player.currentTime = 8;
  assert.equal(queue.flush(io.player), 'idle');
  assert.equal(io.player.currentTime, 8);
  assert.equal(queue.request({ ...seekTarget, id: 1, seconds: 6.5 }), false);
  assert.equal(queue.flush(io.player), 'idle');
});

test('latest tap wins before the player finishes loading', () => {
  const queue = createVideoSeekController(seekTarget); const io = seekPlayer();
  queue.request({ ...seekTarget, id: 1, seconds: 2 });
  queue.request({ ...seekTarget, id: 3, seconds: 12 });
  assert.equal(queue.request({ ...seekTarget, id: 2, seconds: 7 }), false);
  queue.flush(io.player);
  assert.equal(io.player.currentTime, 12);
  assert.equal(io.plays(), 1);
});

test('seek requests cannot cross jobs or switch from original to processed video', () => {
  const queue = createVideoSeekController(seekTarget); const io = seekPlayer();
  assert.equal(queue.request({ ...seekTarget, jobId: 'other', id: 1, seconds: 3 }), false);
  assert.equal(queue.request({ ...seekTarget, uri: 'file:///private-cache/processed.mp4', id: 2, seconds: 3 }), false);
  assert.equal(queue.flush(io.player), 'idle');
  assert.equal(io.plays(), 0);
});

test('seek cancellation prevents late player callbacks from replaying a stale clip', () => {
  const queue = createVideoSeekController(seekTarget); const io = seekPlayer();
  queue.request({ ...seekTarget, id: 1, seconds: 8 }); queue.dispose();
  assert.equal(queue.flush(io.player), 'disposed');
  assert.equal(queue.request({ ...seekTarget, id: 2, seconds: 9 }), false);
  assert.equal(io.player.currentTime, 0); assert.equal(io.plays(), 0);
});

test('seek clamps to loaded duration and rejects nonfinite or negative requests', () => {
  const queue = createVideoSeekController(seekTarget); const io = seekPlayer('readyToPlay', 5);
  queue.request({ ...seekTarget, id: 1, seconds: 12 }); queue.flush(io.player);
  assert.equal(io.player.currentTime, 4.999);
  queue.request({ ...seekTarget, id: 2, seconds: 0 }); queue.flush(io.player);
  assert.equal(io.player.currentTime, 0);
  for (const seconds of [NaN, Infinity, -1]) {
    assert.throws(() => queue.request({ ...seekTarget, id: 3, seconds }), VideoSeekError);
  }
  for (const id of [0, -1, 1.5, Infinity]) {
    assert.throws(() => queue.request({ ...seekTarget, id, seconds: 2 }), VideoSeekError);
  }
});

test('ready status without usable duration keeps the seek pending', () => {
  const queue = createVideoSeekController(seekTarget); const io = seekPlayer('readyToPlay', NaN);
  queue.request({ ...seekTarget, id: 1, seconds: 4 });
  assert.equal(queue.flush(io.player), 'pending');
  io.player.duration = 10;
  assert.equal(queue.flush(io.player), 'applied');
  assert.equal(io.player.currentTime, 4);
});

test('player failures are sanitized, consumed and retryable with another tap', () => {
  const queue = createVideoSeekController(seekTarget); const io = seekPlayer('error');
  queue.request({ ...seekTarget, id: 1, seconds: 4 });
  assert.throws(() => queue.flush(io.player), error => error instanceof VideoSeekError && !error.message.includes('private'));
  assert.equal(queue.flush(io.player), 'idle');
  io.player.status = 'readyToPlay'; queue.request({ ...seekTarget, id: 2, seconds: 5 });
  assert.equal(queue.flush(io.player), 'applied'); assert.equal(io.player.currentTime, 5);
  io.player.play = () => { throw new Error('private/native/path'); };
  queue.request({ ...seekTarget, id: 3, seconds: 6 });
  assert.throws(() => queue.flush(io.player), error => error instanceof VideoSeekError && !error.message.includes('private'));
});


test('older bark contracts display times without guessing that those times are seekable', () => {
  const job = barkJob(); const metadata = barkMetadata(job);
  delete metadata.seek_target; delete metadata.seek_status;
  const summary = barkAnalysisSummary(job)!;
  assert.equal(summary.state, 'ready'); assert.equal(summary.seekState, 'unsupported');
  assert.ok(summary.seekMessage.includes('Update your PC'));
  assert.ok(summary.events.every(event => event.seekSeconds === null));
});

test('only explicit original-video seek contracts can enable timestamp taps', () => {
  for (const changes of [{ seek_target: 'processed_video' }, { seek_status: 'unavailable' },
    { events: [{ start_seconds: 5.5, end_seconds: 6.5, source_status: 'unknown', seek_seconds: 8 }], bark_count: 1 },
    { events: [{ start_seconds: 5.5, end_seconds: 6.5, source_status: 'unknown', seek_seconds: null }], bark_count: 1 },
    { events: [{ start_seconds: 5.5, end_seconds: 6.5, source_status: 'unknown', seek_seconds: NaN }], bark_count: 1 }]) {
    const job = barkJob(); Object.assign(barkMetadata(job), changes);
    const summary = barkAnalysisSummary(job)!;
    assert.equal(summary.state, 'ready'); assert.equal(summary.seekState, 'unavailable');
    assert.ok(summary.events.every(event => event.seekSeconds === null));
  }
});


import { BarkPlaybackError, barkPlaybackRequest, downloadBarkPlayback } from '../src/barkPlayback';

function analysisPlaybackJob(): Pick<Job, 'id' | 'audio_visual'> {
  const job = barkJob();
  Object.assign(barkMetadata(job), { seek_target: 'analysis_playback', seek_path: `/jobs/${job.id}/bark-playback` });
  return job;
}

test('analysis playback is enabled only for the exact active-job route', () => {
  const job = analysisPlaybackJob(); const summary = barkAnalysisSummary(job)!;
  assert.equal(summary.seekTarget, 'analysis_playback'); assert.equal(summary.seekState, 'available');
  assert.equal(summary.seekPath, '/jobs/job_123/bark-playback');
  assert.equal(summary.events[0].seekSeconds, 5.5);
  const request = barkPlaybackRequest(soundConnection, job);
  assert.equal(request.url, 'https://pc.example.ts.net:8443/jobs/job_123/bark-playback');
  assert.equal(request.headers.Authorization, 'Bearer test-only-sound-token');
  for (const path of ['https://other.example/steal', '/jobs/other/bark-playback', '/jobs/job_123/video',
    '/jobs/job_123/bark-playback?token=x', '/jobs/job_123/bark-playback/', undefined]) {
    const invalid = analysisPlaybackJob(); barkMetadata(invalid).seek_path = path;
    assert.equal(barkAnalysisSummary(invalid)?.seekState, 'unavailable');
    assert.throws(() => barkPlaybackRequest(soundConnection, invalid), BarkPlaybackError);
  }
  assert.throws(() => barkPlaybackRequest({ ...soundConnection, token: '' }, job), BarkPlaybackError);
  assert.throws(() => barkPlaybackRequest({ ...soundConnection, url: 'http://pc' }, job), BarkPlaybackError);
  assert.throws(() => barkPlaybackRequest(soundConnection, barkJob()), BarkPlaybackError);
});

test('analysis preview downloads use auth and a private unique job cache path', async () => {
  const calls: Array<{ url: string; destination: string; headers: Record<string, string> }> = [];
  const io: AudioVisualDownloadIO = {
    createTask: (url, destination, headers) => {
      calls.push({ url, destination, headers });
      return { downloadAsync: async () => ({ status: 200, uri: destination }), cancelAsync: async () => {} };
    }, deletePartial: async () => { throw new Error('successful preview must be retained'); },
  };
  const first = await downloadBarkPlayback(soundConnection, analysisPlaybackJob(), 'file:///cache/', io);
  const next = await downloadBarkPlayback(soundConnection, analysisPlaybackJob(), 'file:///cache/', io);
  assert.equal(first.jobId, 'job_123'); assert.notEqual(first.uri, next.uri);
  assert.match(first.uri, /^file:\/\/\/cache\/bark_playback_job_123_[0-9]+\.mp4$/);
  assert.equal(calls[0].url, 'https://pc.example.ts.net:8443/jobs/job_123/bark-playback');
  assert.deepEqual(calls[0].headers, { Authorization: 'Bearer test-only-sound-token' });
});

test('invalid preview routes and pre-cancelled requests never start native IO', async () => {
  let calls = 0;
  const io: AudioVisualDownloadIO = { createTask: () => { calls++; throw new Error('must not run'); }, deletePartial: async () => { calls++; } };
  const invalid = analysisPlaybackJob(); barkMetadata(invalid).seek_path = 'https://outside.example';
  await assert.rejects(downloadBarkPlayback(soundConnection, invalid, 'file:///cache/', io), BarkPlaybackError);
  const controller = new AbortController(); controller.abort();
  await assert.rejects(downloadBarkPlayback(soundConnection, analysisPlaybackJob(), 'file:///cache/', io, controller.signal), BarkPlaybackError);
  await assert.rejects(downloadBarkPlayback(soundConnection, analysisPlaybackJob(), 'content://shared/', io), BarkPlaybackError);
  assert.equal(calls, 0);
});

test('analysis preview auth, expiry and pending failures remove partial files', async () => {
  for (const status of [401, 403, 404, 409, 500]) {
    const deleted: string[] = [];
    await assert.rejects(downloadBarkPlayback(soundConnection, analysisPlaybackJob(), 'file:///cache/', {
      createTask: (_url, destination) => ({ downloadAsync: async () => ({ status, uri: destination }), cancelAsync: async () => {} }),
      deletePartial: async destination => { deleted.push(destination); },
    }), error => status < 500 ? error instanceof ApiError && error.status === status : error instanceof BarkPlaybackError);
    assert.equal(deleted.length, 1); assert.ok(deleted[0].startsWith('file:///cache/bark_playback_job_123_'));
  }
});

test('analysis preview native errors, missing downloads and redirected cache paths are sanitized', async () => {
  for (const outcome of ['throw', 'missing', 'wrong-path']) {
    const deleted: string[] = [];
    await assert.rejects(downloadBarkPlayback(soundConnection, analysisPlaybackJob(), 'file:///cache/', {
      createTask: () => ({ downloadAsync: async () => {
        if (outcome === 'throw') throw new Error('private/native/token');
        return outcome === 'missing' ? undefined : { status: 200, uri: 'file:///another-job.mp4' };
      }, cancelAsync: async () => {} }), deletePartial: async destination => { deleted.push(destination); },
    }), error => error instanceof BarkPlaybackError && !error.message.includes('private'));
    assert.equal(deleted.length, 1);
  }
});

test('cancelling an in-flight old preview cannot delete a replacement job download', async () => {
  const controller = new AbortController(); let finish!: (value: { status: number; uri: string }) => void;
  let oldDestination = ''; let cancelled = 0; const deleted: string[] = [];
  const old = downloadBarkPlayback(soundConnection, analysisPlaybackJob(), 'file:///cache/', {
    createTask: (_url, destination) => {
      oldDestination = destination;
      return { downloadAsync: () => new Promise(resolve => { finish = resolve; }), cancelAsync: async () => { cancelled++; } };
    }, deletePartial: async destination => { deleted.push(destination); },
  }, controller.signal);
  controller.abort();
  await assert.rejects(old, error => error instanceof BarkPlaybackError && error.message === 'Analysis preview cancelled.');
  assert.equal(cancelled, 1);
  const newer = analysisPlaybackJob(); newer.id = 'next_job';
  (newer.audio_visual as Record<string, unknown>).exports = { jsonl: '/jobs/next_job/audio-visual/jsonl', csv: '/jobs/next_job/audio-visual/csv' };
  barkMetadata(newer).seek_path = '/jobs/next_job/bark-playback';
  const replacement = await downloadBarkPlayback(soundConnection, newer, 'file:///cache/', {
    createTask: (_url, destination) => ({ downloadAsync: async () => ({ status: 200, uri: destination }), cancelAsync: async () => {} }),
    deletePartial: async destination => { deleted.push(destination); },
  });
  finish({ status: 200, uri: oldDestination }); await new Promise(resolve => setImmediate(resolve));
  assert.equal(deleted.length, 2); assert.ok(deleted.every(path => path === oldDestination));
  assert.notEqual(replacement.uri, oldDestination); assert.ok(!deleted.includes(replacement.uri));
});

test('experimental bark hypotheses group only known dogs and preserve global intervals', () => {
  const job = barkJob() as Job;
  job.dog_statistics = [{ dog_id: 2, name: 'Dog #2', breed: 'Siberian husky', votes: 4, known_votes: 4 }];
  const bark = barkMetadata(job);
  Object.assign(bark, { matching_status: 'experimental_suggestions', profile_scope: 'this_video_only', automatic_enrollment_enabled: false });
  const events = bark.events as Array<Record<string, unknown>>;
  events[0].attribution = { suggested_dog_id: 2, method: 'signature_visual_breed',
    visual_depth_metres: 3.2, acoustic_distance_metres: 3.4, distance_consistency: .94 };
  events[1].attribution = { suggested_dog_id: null, method: null };
  const result = barkAnalysisSummary(job)!;
  assert.equal(result.matchingState, 'experimental');
  assert.equal(result.events.length, 2);
  assert.equal(result.events[0].suggestedDogId, 2);
  assert.equal(result.events[0].visualDepthMetres, 3.2);
  assert.equal(result.events[0].acousticDistanceMetres, 3.4);
  assert.equal(result.events[0].distanceConsistency, .94);
  assert.equal(result.dogMatches?.[2].length, 1);
  assert.equal(result.events[1].suggestedDogId, undefined);
  assert.equal(result.events[0].seekSeconds, 5.5);
});

test('forged bark dog IDs, persistent profiles and unrecognized methods cannot create app matches', () => {
  for (const invalid of ['dog', 'method', 'profile', 'enrollment', 'distance']) {
    const job = barkJob() as Job;
    job.dog_statistics = [{ dog_id: 2, name: 'Dog #2', breed: 'Husky', votes: 4, known_votes: 4 }];
    const bark = barkMetadata(job);
    Object.assign(bark, { matching_status: 'experimental_suggestions', profile_scope: 'this_video_only', automatic_enrollment_enabled: false });
    const events = bark.events as Array<Record<string, unknown>>;
    events.forEach(event => { event.attribution = { suggested_dog_id: 2, method: 'signature_visual_breed' }; });
    if (invalid === 'dog') (events[0].attribution as Record<string, unknown>).suggested_dog_id = 99;
    if (invalid === 'method') (events[0].attribution as Record<string, unknown>).method = 'breed_only';
    if (invalid === 'profile') bark.profile_scope = 'cross_video';
    if (invalid === 'enrollment') bark.automatic_enrollment_enabled = true;
    if (invalid === 'distance') (events[0].attribution as Record<string, unknown>).visual_depth_metres = 3;
    const result = barkAnalysisSummary(job)!;
    assert.equal(result.state, 'ready');
    assert.equal(result.matchingState, 'unavailable');
    assert.deepEqual(result.dogMatches, {});
    assert.ok(result.events.every(event => event.suggestedDogId === undefined));
  }
});
