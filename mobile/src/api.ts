export type Connection = { url: string; token: string };
export type DogStatistic = { dog_id: number; name: string; breed: string | null; votes: number; known_votes: number };
export type Job = {
  id: string;
  status: 'uploading' | 'queued' | 'validating' | 'detecting' | 'rendering' | 'ready' | 'failed';
  progress: number | null; error: string | null; detection_count: number; frames: number;
  breed_crop_count: number; breed_labeled_count: number;
  expires_at: number | null; video_path: string | null;
  dog_statistics?: DogStatistic[];
  audio_visual?: unknown;
};

export function dogStatisticText(dog: DogStatistic): string {
  return `${dog.name}: ${dog.breed?.trim() || 'Breed unknown'}`;
}
export type Health = {
  status: string; model: string; device: string; max_upload_bytes: number;
  max_duration_seconds: number; retention_seconds: number; weights_available: boolean;
  breed_enabled: boolean; breed_weights_available: boolean; pipeline: string;
};

export function normalizeUrl(input: string): string {
  const parsed = new URL(input.trim());
  if (parsed.protocol !== 'https:') throw new Error('Use your private HTTPS server URL from Tailscale Serve.');
  if (parsed.username || parsed.password || parsed.search || parsed.hash || parsed.pathname !== '/') {
    throw new Error('Enter only the server address, without a path or embedded credentials.');
  }
  return parsed.origin;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export function responseError(status: number, body: string): ApiError {
  let detail: unknown = '';
  try { detail = JSON.parse(body).detail; } catch { /* Non-JSON proxy error. */ }
  return new ApiError(status, typeof detail === 'string' && detail ? detail : `Server request failed (${status}).`);
}

export async function request<T>(connection: Connection, path: string, method = 'GET'): Promise<T> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch(`${connection.url}${path}`, {
      method, headers: { Authorization: `Bearer ${connection.token}` }, signal: controller.signal,
    });
    const body = await response.text();
    if (!response.ok) throw responseError(response.status, body);
    return body ? JSON.parse(body) as T : undefined as T;
  } finally { clearTimeout(timeout); }
}

export function stageLabel(job: Job | null, uploading: boolean): string {
  if (uploading) return 'Uploading your video';
  switch (job?.status) {
    case 'queued': return 'Waiting for the PC';
    case 'validating': return 'Checking your video';
    case 'detecting': return 'Detecting dogs & checking breeds';
    case 'rendering': return 'Preparing the final video';
    case 'ready': return 'Your video is ready';
    default: return 'Connecting to your PC';
  }
}