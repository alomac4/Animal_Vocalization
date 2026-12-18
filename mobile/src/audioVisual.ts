import { ApiError, normalizeUrl, type Connection, type Job } from './api';

export type AudioVisualFormat = 'jsonl' | 'csv';
export type AudioVisualSummary = {
  state: 'missing' | 'processing' | 'failed' | 'ready';
  message: string;
  eventCount: number | null;
  formats: AudioVisualFormat[];
};

const FORMATS: AudioVisualFormat[] = ['jsonl', 'csv'];
const JOB_ID = /^[A-Za-z0-9_-]{1,128}$/;
export const AUDIO_VISUAL_UNCERTAINTY = 'Experimental bark estimates and possible dog matches can be wrong. Uncertain sources remain unknown and unassigned.';
export const BARK_TIMING_NOTE = 'Clip times are approximate. Possible dog matches are not confirmed sources.';
const MAX_BARK_EVENTS = 128;
const DISPLAY_BARK_EVENTS = 12;

export type BarkInterval = { startSeconds: number; endSeconds: number; timeLabel: string; seekSeconds: number | null; suggestedDogId?: number; matchMethod?: 'mouth_motion' | 'signature_visual_breed'; visualDepthMetres?: number; acousticDistanceMetres?: number; distanceConsistency?: number };
export type BarkAnalysisSummary = {
  state: 'ready' | 'missing_audio' | 'unavailable';
  message: string;
  barkCount: number | null;
  events: BarkInterval[];
  hiddenCount: number;
  matchingState?: 'experimental' | 'unavailable';
  dogMatches?: Record<number, BarkInterval[]>;
  seekState: 'available' | 'unavailable' | 'unsupported';
  seekMessage: string;
  seekTarget: 'original_video' | 'analysis_playback' | null;
  seekPath: string | null;
};

function object(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : null;
}

function route(jobId: string, format: AudioVisualFormat): string {
  return `/jobs/${jobId}/audio-visual/${format}`;
}

/** Absent optional metadata means no extra UI and no request to an older server. */
export function audioVisualSummary(job: Pick<Job, 'id' | 'audio_visual'> | null): AudioVisualSummary | null {
  if (!job || job.audio_visual == null) return null;
  const missing: AudioVisualSummary = {
    state: 'missing', message: 'Sound results are unavailable for this result.', eventCount: null, formats: [],
  };
  const metadata = object(job.audio_visual);
  if (!metadata || metadata.experimental !== true || metadata.calibration_status !== 'uncalibrated' || metadata.identity_status !== 'not_run') return missing;
  if (metadata.status === 'pending' || metadata.status === 'processing') {
    return { state: 'processing', message: 'Your PC is checking the audio.', eventCount: null, formats: [] };
  }
  if (metadata.status === 'failed') {
    // Server-provided diagnostic text is deliberately not shown as product copy.
    return { state: 'failed', message: 'Sound analysis did not finish. Your processed video is still available.', eventCount: null, formats: [] };
  }
  if (metadata.status !== 'ready' || !Number.isSafeInteger(metadata.event_count) || (metadata.event_count as number) < 0 || typeof job.id !== 'string' || !JOB_ID.test(job.id)) return missing;
  const count = metadata.event_count as number;
  const exports = object(metadata.exports);
  const formats = FORMATS.filter(format => exports?.[format] === route(job.id, format));
  return {
    state: 'ready', eventCount: count, formats,
    message: count === 0 ? 'No possible animal sounds were flagged.' : `${count} possible sound ${count === 1 ? 'event was' : 'events were'} flagged.`,
  };
}

/** Presentation precision is not a claim about the model's boundary accuracy. */
export function barkTimestamp(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0 || !Number.isSafeInteger(Math.round(seconds * 100))) {
    throw new AudioVisualExportError('Bark time is unavailable.');
  }
  const centiseconds = Math.round(seconds * 100);
  const minutes = Math.floor(centiseconds / 6000);
  const remainder = centiseconds % 6000;
  return `${minutes}:${Math.floor(remainder / 100).toString().padStart(2, '0')}.${(remainder % 100).toString().padStart(2, '0')}`;
}

/** Inline job metadata only: no extra request to older servers or guessed dog IDs. */
export function barkAnalysisSummary(job: Pick<Job, 'id' | 'audio_visual' | 'dog_statistics'> | null): BarkAnalysisSummary | null {
  const parent = audioVisualSummary(job);
  if (parent?.state !== 'ready') return null;
  const metadata = object(job?.audio_visual);
  if (metadata?.bark_analysis === undefined) return null;
  const unavailable: BarkAnalysisSummary = {
    state: 'unavailable', message: 'Bark analysis is unavailable for this result. Your processed video is still available.',
    barkCount: null, events: [], hiddenCount: 0, seekState: 'unavailable', seekMessage: '', seekTarget: null, seekPath: null,
  };
  const bark = object(metadata.bark_analysis);
  if (!bark) return unavailable;
  if (bark.status === 'missing_audio') {
    if (bark.audio_status !== 'missing_audio' || bark.bark_count != null) return unavailable;
    return { state: 'missing_audio', message: 'This video has no audio track to analyze. Your processed video is still available.',
      barkCount: null, events: [], hiddenCount: 0, seekState: 'unavailable', seekMessage: '', seekTarget: null, seekPath: null };
  }
  if (bark.status !== 'ready' || bark.source_status !== 'unknown' || bark.calibration_status !== 'uncalibrated'
      || bark.timestamp_reference !== 'original_video_start' || bark.timing_status !== 'container_clock_only'
      || bark.physical_alignment_verified !== false || bark.audio_status !== 'present'
      || !['coarse_model_window', 'sed_native_grid_unvalidated'].includes(bark.boundary_status as string)
      || !Number.isSafeInteger(bark.bark_count) || (bark.bark_count as number) < 0
      || typeof bark.events_truncated !== 'boolean' || !Array.isArray(bark.events) || bark.events.length > MAX_BARK_EVENTS
      || typeof bark.analyzed_duration_seconds !== 'number' || !Number.isFinite(bark.analyzed_duration_seconds)
      || bark.analyzed_duration_seconds <= 0 || typeof bark.timeline_duration_seconds !== 'number'
      || !Number.isFinite(bark.timeline_duration_seconds) || bark.timeline_duration_seconds <= 0) return unavailable;
  const count = bark.bark_count as number;
  if (bark.events.length > count || bark.events_truncated !== (count > bark.events.length)
      || (count > 0 && bark.events.length === 0)) return unavailable;
  const intervals: BarkInterval[] = [];
  let seekState: BarkAnalysisSummary['seekState'] = bark.seek_status === undefined && bark.seek_target === undefined ? 'unsupported' : 'unavailable';
  let seekTarget: BarkAnalysisSummary['seekTarget'] = null;
  let seekPath: string | null = null;
  if (bark.seek_status === 'available' && bark.seek_target === 'original_video') {
    seekState = 'available'; seekTarget = 'original_video';
  } else if (bark.seek_status === 'available' && bark.seek_target === 'analysis_playback'
      && bark.seek_path === `/jobs/${job!.id}/bark-playback`) {
    seekState = 'available'; seekTarget = 'analysis_playback'; seekPath = bark.seek_path as string;
  }
  let matchingValid = bark.matching_status === 'experimental_suggestions'
    && bark.profile_scope === 'this_video_only' && bark.automatic_enrollment_enabled === false;
  const knownDogs = new Set((job?.dog_statistics ?? []).map(dog => dog.dog_id));
  const matchByIndex: Array<{ dog: number; method: 'mouth_motion' | 'signature_visual_breed'; visualDepthMetres?: number; acousticDistanceMetres?: number; distanceConsistency?: number } | null> = [];
  if (matchingValid) {
    for (const raw of bark.events) {
      const hint = object(object(raw)?.attribution);
      if (!hint) { matchingValid = false; break; }
      const visualDepth = hint.visual_depth_metres;
      const acousticDistance = hint.acoustic_distance_metres;
      const consistency = hint.distance_consistency;
      const distanceValues = [visualDepth, acousticDistance, consistency];
      const hasDistance = distanceValues.some(value => value !== null && value !== undefined);
      if (hint.suggested_dog_id === null && hint.method === null) {
        if (hasDistance) { matchingValid = false; break; }
        matchByIndex.push(null); continue;
      }
      if (!Number.isSafeInteger(hint.suggested_dog_id) || !knownDogs.has(hint.suggested_dog_id as number)
          || !['mouth_motion', 'signature_visual_breed'].includes(hint.method as string)) { matchingValid = false; break; }
      if (hasDistance && (hint.method !== 'signature_visual_breed'
          || !distanceValues.every(value => typeof value === 'number' && Number.isFinite(value))
          || (visualDepth as number) < .1 || (visualDepth as number) > 200
          || (acousticDistance as number) < .1 || (acousticDistance as number) > 200
          || (consistency as number) < 0 || (consistency as number) > 1)) { matchingValid = false; break; }
      matchByIndex.push({ dog: hint.suggested_dog_id as number, method: hint.method as 'mouth_motion' | 'signature_visual_breed',
        ...(hasDistance ? { visualDepthMetres: visualDepth as number, acousticDistanceMetres: acousticDistance as number,
          distanceConsistency: consistency as number } : {}) });
    }
  }
  let invalidSeek = false;
  let previousStart = -1;
  for (const raw of bark.events) {
    const event = object(raw);
    if (!event || event.source_status !== 'unknown' || typeof event.start_seconds !== 'number' || typeof event.end_seconds !== 'number'
        || !Number.isFinite(event.start_seconds) || !Number.isFinite(event.end_seconds)
        || event.start_seconds < 0 || event.end_seconds <= event.start_seconds || event.start_seconds < previousStart
        || event.end_seconds > bark.timeline_duration_seconds
        || !Number.isSafeInteger(Math.round(event.end_seconds * 100))) return unavailable;
    previousStart = event.start_seconds;
    const seekSeconds = seekState === 'available' && typeof event.seek_seconds === 'number'
      && Number.isFinite(event.seek_seconds) && event.seek_seconds === event.start_seconds ? event.seek_seconds : null;
    if (seekState === 'available' && seekSeconds === null) invalidSeek = true;
    intervals.push({ startSeconds: event.start_seconds, endSeconds: event.end_seconds,
      timeLabel: `${barkTimestamp(event.start_seconds)}–${barkTimestamp(event.end_seconds)}`, seekSeconds });
  }
  if (invalidSeek) {
    seekState = 'unavailable';
    seekTarget = null; seekPath = null;
    intervals.forEach(event => { event.seekSeconds = null; });
  }
  const dogMatches: Record<number, BarkInterval[]> = {};
  if (matchingValid) intervals.forEach((event, index) => {
    const hint = matchByIndex[index];
    if (hint) {
      event.suggestedDogId = hint.dog; event.matchMethod = hint.method;
      if (hint.visualDepthMetres !== undefined) {
        event.visualDepthMetres = hint.visualDepthMetres;
        event.acousticDistanceMetres = hint.acousticDistanceMetres;
        event.distanceConsistency = hint.distanceConsistency;
      }
      (dogMatches[hint.dog] ??= []).push(event);
    }
  });
  const displayed = intervals.slice(0, DISPLAY_BARK_EVENTS);
  return {
    state: 'ready', barkCount: count, events: displayed, hiddenCount: count - displayed.length, seekState, seekTarget, seekPath,
    ...(bark.matching_status === undefined ? {} : { matchingState: matchingValid ? 'experimental' as const : 'unavailable' as const, dogMatches }),
    seekMessage: seekState === 'available' ? (seekTarget === 'analysis_playback' ? 'Tap a time to play the analysis preview.' : 'Tap a time to play the original clip.')
      : seekState === 'unsupported' ? 'Update your PC server to enable timestamp playback.'
        : 'Timestamp playback is unavailable for this clip’s timing.',
    message: count === 0 ? 'No possible bark intervals were flagged. This does not rule out barking.'
      : `${count} possible bark ${count === 1 ? 'interval was' : 'intervals were'} flagged.`,
  };
}

export class AudioVisualExportError extends Error {}

export function audioVisualExportRequest(connection: Connection, job: Pick<Job, 'id' | 'audio_visual'>, format: AudioVisualFormat) {
  const summary = audioVisualSummary(job);
  if (!FORMATS.includes(format) || summary?.state !== 'ready' || !summary.formats.includes(format)) {
    throw new AudioVisualExportError('Sound files are not ready or available for this result.');
  }
  if (typeof connection.token !== 'string' || !connection.token) throw new AudioVisualExportError('Reconnect your PC before exporting sound results.');
  let origin: string;
  try { origin = normalizeUrl(connection.url); }
  catch { throw new AudioVisualExportError('Reconnect your PC before exporting sound results.'); }
  return {
    url: `${origin}${route(job.id, format)}`,
    fileName: `bark_audio_visual_${job.id}.${format}`,
    mimeType: format === 'jsonl' ? 'application/x-ndjson' : 'text/csv',
    headers: { Authorization: `Bearer ${connection.token}` },
  };
}

export type AudioVisualDownloadTask = {
  downloadAsync: () => Promise<{ status: number; uri: string } | undefined>;
  cancelAsync: () => Promise<unknown>;
};
export type AudioVisualDownloadIO = {
  createTask: (url: string, destination: string, headers: Record<string, string>) => AudioVisualDownloadTask;
  deletePartial: (destination: string) => Promise<unknown>;
};

/** Uses the existing native download API through a small testable adapter. */
export async function downloadAudioVisualExport(connection: Connection, job: Pick<Job, 'id' | 'audio_visual'>,
  format: AudioVisualFormat, cacheFolder: string, io: AudioVisualDownloadIO, signal?: AbortSignal): Promise<{ uri: string; mimeType: string; fileName: string }> {
  const request = audioVisualExportRequest(connection, job, format);
  if (!cacheFolder.startsWith('file://') || !cacheFolder.endsWith('/')) throw new AudioVisualExportError('Temporary sound storage is unavailable on this device.');
  if (signal?.aborted) throw new AudioVisualExportError('Sound export cancelled.');
  const destination = `${cacheFolder}${request.fileName}`;
  let task: AudioVisualDownloadTask | null = null;
  let abort: (() => void) | null = null;
  try {
    task = io.createTask(request.url, destination, request.headers);
    const result = await new Promise<{ status: number; uri: string } | undefined>((resolve, reject) => {
      abort = () => {
        void task?.cancelAsync().catch(() => {});
        reject(new AudioVisualExportError('Sound export cancelled.'));
      };
      signal?.addEventListener('abort', abort, { once: true });
      if (signal?.aborted) { abort(); return; }
      task!.downloadAsync().then(value => {
        // A late native completion after cancellation must not leave its file.
        if (signal?.aborted) void io.deletePartial(destination).catch(() => {});
        resolve(value);
      }, reject);
    });
    if (signal?.aborted) throw new AudioVisualExportError('Sound export cancelled.');
    if (!result) throw new AudioVisualExportError('Sound download was interrupted. Please try again.');
    if (result.status === 401 || result.status === 403) throw new ApiError(result.status, 'Reconnect your PC before exporting sound results.');
    if (result.status === 404) throw new ApiError(404, 'This sound export expired or is unavailable. Analyze the video again.');
    if (result.status === 409) throw new ApiError(409, 'Sound results are not ready. Please try again.');
    if (result.status !== 200 || result.uri !== destination) throw new AudioVisualExportError('Could not download sound results. Please try again.');
    return { uri: result.uri, mimeType: request.mimeType, fileName: request.fileName };
  } catch (error) {
    await io.deletePartial(destination).catch(() => {});
    if (signal?.aborted) throw new AudioVisualExportError('Sound export cancelled.');
    if (error instanceof ApiError || error instanceof AudioVisualExportError) throw error;
    throw new AudioVisualExportError('Could not download sound results. Please try again.');
  } finally {
    if (abort) signal?.removeEventListener('abort', abort);
  }
}
