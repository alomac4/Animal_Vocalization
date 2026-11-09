import { ApiError, normalizeUrl, type Connection, type Job } from './api';
import { barkAnalysisSummary, type AudioVisualDownloadIO } from './audioVisual';

export class BarkPlaybackError extends Error {}
let downloadSequence = 0;

export function barkPlaybackRequest(connection: Connection, job: Pick<Job, 'id' | 'audio_visual'>) {
  const summary = barkAnalysisSummary(job);
  const route = `/jobs/${job.id}/bark-playback`;
  if (summary?.state !== 'ready' || summary.seekState !== 'available' || summary.seekTarget !== 'analysis_playback' || summary.seekPath !== route) {
    throw new BarkPlaybackError('Analysis preview is unavailable for this result.');
  }
  if (typeof connection.token !== 'string' || !connection.token) throw new BarkPlaybackError('Reconnect your PC before playing this preview.');
  let origin: string;
  try { origin = normalizeUrl(connection.url); }
  catch { throw new BarkPlaybackError('Reconnect your PC before playing this preview.'); }
  return { url: `${origin}${route}`, headers: { Authorization: `Bearer ${connection.token}` }, jobId: job.id };
}

/** Unique cache paths prevent a cancelled native completion from deleting a later attempt. */
export async function downloadBarkPlayback(connection: Connection, job: Pick<Job, 'id' | 'audio_visual'>,
  cacheFolder: string, io: AudioVisualDownloadIO, signal?: AbortSignal): Promise<{ uri: string; jobId: string }> {
  const request = barkPlaybackRequest(connection, job);
  if (!cacheFolder.startsWith('file://') || !cacheFolder.endsWith('/')) throw new BarkPlaybackError('Temporary preview storage is unavailable.');
  if (signal?.aborted) throw new BarkPlaybackError('Analysis preview cancelled.');
  const destination = `${cacheFolder}bark_playback_${request.jobId}_${++downloadSequence}.mp4`;
  let task: ReturnType<AudioVisualDownloadIO['createTask']> | null = null;
  let abort: (() => void) | null = null;
  try {
    task = io.createTask(request.url, destination, request.headers);
    const result = await new Promise<{ status: number; uri: string } | undefined>((resolve, reject) => {
      abort = () => {
        void task?.cancelAsync().catch(() => {});
        reject(new BarkPlaybackError('Analysis preview cancelled.'));
      };
      signal?.addEventListener('abort', abort, { once: true });
      if (signal?.aborted) { abort(); return; }
      task!.downloadAsync().then(value => {
        if (signal?.aborted) void io.deletePartial(destination).catch(() => {});
        resolve(value);
      }, reject);
    });
    if (signal?.aborted) throw new BarkPlaybackError('Analysis preview cancelled.');
    if (!result) throw new BarkPlaybackError('Analysis preview download was interrupted. Tap the time to retry.');
    if (result.status === 401 || result.status === 403) throw new ApiError(result.status, 'Reconnect your PC before playing this preview.');
    if (result.status === 404) throw new ApiError(404, 'This analysis preview expired or is unavailable. Analyze the video again.');
    if (result.status === 409) throw new ApiError(409, 'The analysis preview is not ready. Tap the time to retry.');
    if (result.status !== 200 || result.uri !== destination) throw new BarkPlaybackError('Could not load the analysis preview. Tap the time to retry.');
    return { uri: result.uri, jobId: request.jobId };
  } catch (error) {
    await io.deletePartial(destination).catch(() => {});
    if (signal?.aborted) throw new BarkPlaybackError('Analysis preview cancelled.');
    if (error instanceof ApiError || error instanceof BarkPlaybackError) throw error;
    throw new BarkPlaybackError('Could not load the analysis preview. Tap the time to retry.');
  } finally {
    if (abort) signal?.removeEventListener('abort', abort);
  }
}
