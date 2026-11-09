/** Native-player-independent seek queue: latest tap wins, within one job/source. */
export type VideoSeekTarget = { jobId: string; uri: string };
export type VideoSeekRequest = VideoSeekTarget & { id: number; seconds: number };
export type SeekableVideoPlayer = {
  status: string;
  duration: number;
  currentTime: number;
  play: () => void;
};
export type VideoSeekOutcome = 'idle' | 'pending' | 'applied' | 'disposed';

export class VideoSeekError extends Error {}

export function createVideoSeekController(target: VideoSeekTarget) {
  let disposed = false;
  let latestId = 0;
  let pending: VideoSeekRequest | null = null;
  return {
    request(request: VideoSeekRequest): boolean {
      if (disposed || request.jobId !== target.jobId || request.uri !== target.uri) return false;
      if (!Number.isSafeInteger(request.id) || request.id <= 0 || !Number.isFinite(request.seconds) || request.seconds < 0) {
        throw new VideoSeekError('This bark time is unavailable.');
      }
      if (request.id <= latestId) return false;
      latestId = request.id;
      pending = { ...request };
      return true;
    },
    flush(player: SeekableVideoPlayer): VideoSeekOutcome {
      if (disposed) return 'disposed';
      if (!pending) return 'idle';
      if (player.status === 'error') {
        pending = null;
        throw new VideoSeekError('The video could not be loaded. Tap the bark time to try again.');
      }
      if (player.status !== 'readyToPlay' || !Number.isFinite(player.duration) || player.duration <= 0) return 'pending';
      const request = pending;
      // Consume before native calls, so loading/status callbacks cannot replay it.
      pending = null;
      try {
        player.currentTime = Math.min(request.seconds, Math.max(0, player.duration - 0.001));
        player.play();
      } catch {
        throw new VideoSeekError('Could not jump to this bark time. Tap it to try again.');
      }
      return 'applied';
    },
    dispose() {
      disposed = true;
      pending = null;
    },
  };
}
