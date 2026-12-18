import { useEffect, useRef, useState } from 'react';
import { ActivityIndicator, Alert, AppState, Image, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import * as DocumentPicker from 'expo-document-picker';
import * as FileSystem from 'expo-file-system/legacy';
import { Directory, File } from 'expo-file-system';
import * as SecureStore from 'expo-secure-store';
import * as Sharing from 'expo-sharing';
import { useVideoPlayer, VideoView } from 'expo-video';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';
import { ApiError, Connection, Health, Job, dogStatisticText, normalizeUrl, request, responseError, stageLabel } from './src/api';
import { AUDIO_VISUAL_UNCERTAINTY, BARK_TIMING_NOTE, AudioVisualExportError, audioVisualSummary, barkAnalysisSummary, downloadAudioVisualExport, type AudioVisualFormat } from './src/audioVisual';
import { createVideoSeekController, VideoSeekError, type VideoSeekRequest } from './src/videoSeek';
import { BarkPlaybackError, downloadBarkPlayback } from './src/barkPlayback';

const COLORS = { cream: '#FFF8EC', surface: '#FFFCF6', orange: '#B94C1D', brown: '#3B160C', muted: '#795B4B', border: '#E8D8C3' };
const CONNECTION_KEY = 'bark.connection';
const CACHE_FOLDER = `${FileSystem.cacheDirectory}bark-session/`;
type PickedVideo = DocumentPicker.DocumentPickerAsset;

function Button({ label, onPress, secondary = false, disabled = false }: { label: string; onPress: () => void; secondary?: boolean; disabled?: boolean }) {
  return <Pressable accessibilityRole="button" accessibilityState={{ disabled }} disabled={disabled} onPress={onPress}
    style={({ pressed }) => [styles.button, secondary && styles.secondary, (pressed || disabled) && { opacity: 0.6 }]}>
    <Text style={[styles.buttonText, secondary && { color: COLORS.brown }]}>{label}</Text>
  </Pressable>;
}

function VideoPreview({ uri, jobId, seek, onSeekError }: {
  uri: string; jobId?: string; seek?: VideoSeekRequest | null; onSeekError?: (message: string) => void;
}) {
  const player = useVideoPlayer(uri);
  const controllerRef = useRef<ReturnType<typeof createVideoSeekController> | null>(null);
  const seekRef = useRef(seek);
  const errorRef = useRef(onSeekError);
  seekRef.current = seek;
  errorRef.current = onSeekError;
  useEffect(() => {
    if (!jobId) return;
    const controller = createVideoSeekController({ uri, jobId });
    controllerRef.current = controller;
    const flush = () => {
      try { controller.flush(player); }
      catch (err) { errorRef.current?.(err instanceof VideoSeekError ? err.message : 'Could not jump to this bark time.'); }
    };
    const statusListener = player.addListener('statusChange', flush);
    const sourceListener = player.addListener('sourceLoad', flush);
    try { if (seekRef.current) controller.request(seekRef.current); }
    catch (err) { errorRef.current?.(err instanceof VideoSeekError ? err.message : 'This bark time is unavailable.'); }
    flush();
    return () => {
      controller.dispose();
      if (controllerRef.current === controller) controllerRef.current = null;
      statusListener.remove(); sourceListener.remove();
    };
  }, [player, jobId, uri]);
  useEffect(() => {
    if (!seek || !controllerRef.current) return;
    try {
      controllerRef.current.request(seek);
      controllerRef.current.flush(player);
    } catch (err) { errorRef.current?.(err instanceof VideoSeekError ? err.message : 'Could not jump to this bark time.'); }
  }, [seek, player, jobId, uri]);
  return <VideoView player={player} style={styles.video} nativeControls contentFit="contain" />;
}

function MainScreen() {
  const [connection, setConnection] = useState<Connection | null>(null);
  const [url, setUrl] = useState('');
  const [token, setToken] = useState('');
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [checking, setChecking] = useState(false);
  const [booting, setBooting] = useState(true);
  const [selecting, setSelecting] = useState(false);
  const [picked, setPicked] = useState<PickedVideo | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [resultUri, setResultUri] = useState<string | null>(null);
  const [previewKind, setPreviewKind] = useState<'processed' | 'original' | 'analysis'>('processed');
  const [analysisPreview, setAnalysisPreview] = useState<{ jobId: string; uri: string } | null>(null);
  const [barkPlaybackLoading, setBarkPlaybackLoading] = useState(false);
  const [seekRequest, setSeekRequest] = useState<VideoSeekRequest | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState<number | null>(null);
  const [saving, setSaving] = useState(false);
  const [audioExporting, setAudioExporting] = useState<AudioVisualFormat | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const mounted = useRef(true);
  const uploadTask = useRef<FileSystem.UploadTask | null>(null);
  const downloadTask = useRef<FileSystem.DownloadResumable | null>(null);
  const activeSession = useRef<{ connection: Connection; id: string } | null>(null);
  const runId = useRef(0);
  const seekId = useRef(0);
  const scrollRef = useRef<ScrollView | null>(null);
  const resultTop = useRef(0);
  const barkPlaybackCache = useRef<{ jobId: string; uri: string } | null>(null);
  const barkPlaybackLoad = useRef<{ controller: AbortController; jobId: string; generation: number } | null>(null);
  const pendingBarkTap = useRef<{ id: number; jobId: string; seconds: number } | null>(null);
  const audioExportController = useRef<AbortController | null>(null);
  const readyJob = job?.status === 'ready';
  const processing = uploading || (!!job && !['ready', 'failed'].includes(job.status));
  const locked = booting || checking || selecting || processing || downloading || saving || audioExporting !== null;

  useEffect(() => {
    mounted.current = true;
    void (async () => {
      // No saved inference history. Discard only our private cache on launch.
      await FileSystem.deleteAsync(CACHE_FOLDER, { idempotent: true });
      await FileSystem.makeDirectoryAsync(CACHE_FOLDER, { intermediates: true });
      const stored = await SecureStore.getItemAsync(CONNECTION_KEY);
      if (stored && mounted.current) {
        const parsed = JSON.parse(stored) as Connection;
        const normalized = { url: normalizeUrl(parsed.url), token: parsed.token };
        setConnection(normalized); setUrl(normalized.url); setToken(normalized.token);
      } else if (mounted.current) setSettingsOpen(true);
    })().catch(err => { if (mounted.current) { setError(String(err)); setSettingsOpen(true); } })
      .finally(() => { if (mounted.current) setBooting(false); });
    return () => {
      mounted.current = false; runId.current++;
      void uploadTask.current?.cancelAsync();
      void downloadTask.current?.cancelAsync();
      audioExportController.current?.abort();
      barkPlaybackLoad.current?.controller.abort();
      pendingBarkTap.current = null;
      const session = activeSession.current;
      if (session) void request(session.connection, `/jobs/${session.id}`, 'DELETE').catch(() => {});
    };
  }, []);

  useEffect(() => {
    if (!connection || !job || ['ready', 'failed'].includes(job.status)) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      if (stopped) return;
      if (AppState.currentState !== 'active') { timer = setTimeout(poll, 2000); return; }
      try {
        const next = await request<Job>(connection, `/jobs/${job.id}`);
        if (!stopped) { setJob(next); setError(next.status === 'failed' ? next.error || 'Processing failed.' : ''); }
      } catch (err) {
        if (!stopped && err instanceof ApiError && err.status === 404) {
          setJob(current => current ? { ...current, status: 'failed', error: err.message } : null);
          activeSession.current = null;
          setError(err.message);
          return;
        }
        if (!stopped) setError(`${err instanceof Error ? err.message : String(err)} Keep Tailscale connected; retrying status…`);
      }
      if (!stopped) timer = setTimeout(poll, 2000);
    };
    void poll();
    return () => { stopped = true; clearTimeout(timer); };
  }, [connection, job?.id, job?.status]);

  const checkConnection = async () => {
    setChecking(true); setError('');
    try {
      const candidate = { url: normalizeUrl(url), token: token.trim() };
      if (candidate.token.length < 32) throw new Error('Paste the API token from your PC server config.');
      const result = await request<Health>(candidate, '/health');
      if (!result.weights_available) throw new Error('Server is reachable, but its configured model file is missing.');
      if (!result.breed_enabled || !result.breed_weights_available || result.pipeline !== 'dog_boxes_then_breed_crops') {
        throw new Error('Update the PC server configuration: both dog and crop-only breed checkpoints are required.');
      }
      await SecureStore.setItemAsync(CONNECTION_KEY, JSON.stringify(candidate));
      setConnection(candidate); setHealth(result); setSettingsOpen(false); setNotice('Your PC is connected.');
    } catch (err) {
      setError(`${err instanceof Error ? err.message : String(err)} Make sure Tailscale is connected on both devices and the PC server is running.`);
    } finally { setChecking(false); }
  };

  const cancelBarkPreview = () => {
    const loading = barkPlaybackLoad.current;
    barkPlaybackLoad.current = null; pendingBarkTap.current = null;
    loading?.controller.abort();
    setBarkPlaybackLoading(false);
  };

  const clearServerJob = async () => {
    cancelBarkPreview();
    const current = activeSession.current;
    if (current) {
      await request(current.connection, `/jobs/${current.id}`, 'DELETE');
      activeSession.current = null;
    }
    const previousDownload = downloadTask.current;
    downloadTask.current = null;
    if (previousDownload) void previousDownload.cancelAsync().catch(() => {});
    setDownloading(false); setDownloadProgress(null); setResultUri(null);
    barkPlaybackCache.current = null; setAnalysisPreview(null);
    setSeekRequest(null); setPreviewKind('processed');
    setJob(null);
  };

  const chooseVideo = async () => {
    if (locked) return;
    setSelecting(true);
    setError(''); setNotice('');
    try {
      const selection = await DocumentPicker.getDocumentAsync({ type: 'video/*', copyToCacheDirectory: true, multiple: false });
      if (selection.canceled) return;
      let video = selection.assets[0];
      if (video.size && video.size > (health?.max_upload_bytes ?? 250 * 1024 * 1024)) {
        await FileSystem.deleteAsync(video.uri, { idempotent: true });
        throw new Error('Choose a video smaller than 250 MiB.');
      }
      try { await clearServerJob(); }
      catch (err) { await FileSystem.deleteAsync(video.uri, { idempotent: true }); throw err; }
      const inputUri = `${CACHE_FOLDER}input-${Date.now()}.mp4`;
      await FileSystem.makeDirectoryAsync(CACHE_FOLDER, { intermediates: true });
      await FileSystem.moveAsync({ from: video.uri, to: inputUri });
      video = { ...video, uri: inputUri };
      if (picked) await FileSystem.deleteAsync(picked.uri, { idempotent: true });
      setPicked(video); setResultUri(null);
    } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
    finally { setSelecting(false); }
  };

  const analyze = async () => {
    if (!connection) { setSettingsOpen(true); return; }
    if (!picked) return;
    setError(''); setNotice(''); setUploading(true); setUploadProgress(null);
    const generation = ++runId.current;
    try {
      await clearServerJob();
      const result = await request<Health>(connection, '/health'); setHealth(result);
      const task = FileSystem.createUploadTask(`${connection.url}/jobs`, picked.uri, {
        httpMethod: 'POST', uploadType: FileSystem.FileSystemUploadType.BINARY_CONTENT,
        headers: { Authorization: `Bearer ${connection.token}`, 'Content-Type': 'application/octet-stream' },
      }, progress => {
        if (mounted.current && generation === runId.current) setUploadProgress(progress.totalBytesExpectedToSend > 0 ? progress.totalBytesSent / progress.totalBytesExpectedToSend : null);
      });
      uploadTask.current = task;
      const response = await task.uploadAsync();
      if (!response) throw new Error('Upload interrupted. The PC will expire incomplete jobs automatically.');
      if (response.status !== 202) throw responseError(response.status, response.body);
      const next = JSON.parse(response.body) as Job;
      if (!mounted.current || generation !== runId.current) {
        void request(connection, `/jobs/${next.id}`, 'DELETE').catch(() => {}); return;
      }
      activeSession.current = { connection, id: next.id }; setJob(next);
    } catch (err) {
      if (mounted.current && generation === runId.current) setError(err instanceof Error ? err.message : String(err));
    } finally {
      uploadTask.current = null;
      if (mounted.current && generation === runId.current) setUploading(false);
    }
  };

  const fetchResult = async (): Promise<string> => {
    if (resultUri) return resultUri;
    if (!connection || !job || !readyJob) throw new Error('No result is ready.');
    setDownloading(true); setDownloadProgress(null);
    const destination = `${CACHE_FOLDER}${job.id}.mp4`;
    const downloadingJobId = job.id;
    const generation = runId.current;
    let task: FileSystem.DownloadResumable | null = null;
    try {
      await FileSystem.makeDirectoryAsync(CACHE_FOLDER, { intermediates: true });
      task = FileSystem.createDownloadResumable(`${connection.url}/jobs/${job.id}/video`, destination,
        { headers: { Authorization: `Bearer ${connection.token}` } }, progress => {
          if (mounted.current && generation === runId.current && activeSession.current?.id === downloadingJobId) {
            setDownloadProgress(progress.totalBytesExpectedToWrite > 0 ? progress.totalBytesWritten / progress.totalBytesExpectedToWrite : null);
          }
        });
      downloadTask.current = task;
      const result = await task.downloadAsync();
      if (!result || result.status !== 200) throw new Error('Could not download the result. It may have expired; retry or analyze again.');
      if (mounted.current && generation === runId.current && activeSession.current?.id === downloadingJobId) setResultUri(result.uri);
      return result.uri;
    } catch (err) {
      await FileSystem.deleteAsync(destination, { idempotent: true }); throw err;
    } finally {
      if (downloadTask.current === task) {
        downloadTask.current = null;
        if (mounted.current) setDownloading(false);
      }
    }
  };

  const previewResult = async () => {
    const generation = runId.current;
    const previewJobId = job?.id;
    setError('');
    try { await fetchResult(); } catch (err) {
      if (mounted.current && generation === runId.current && activeSession.current?.id === previewJobId) {
        setError(err instanceof Error ? err.message : String(err));
      }
    }
  };

  useEffect(() => {
    if (job?.status === 'ready') void previewResult();
    // Run once per completed job. Failures remain retryable using the preview button.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job?.id, job?.status]);

  const saveVideo = async () => {
    setSaving(true); setError(''); setNotice('');
    try {
      const uri = await fetchResult();
      const permission = await FileSystem.StorageAccessFramework.requestDirectoryPermissionsAsync();
      if (!permission.granted) { setNotice('Save cancelled. Your result is still available.'); return; }
      const name = `bark_detected_${Date.now()}.mp4`;
      const exportUri = `${CACHE_FOLDER}${name}`;
      try {
        await new File(uri).copy(new File(exportUri));
        // Native SAF directory copy creates a fresh document, avoiding stale URIs
        // from deleting/replacing an already-created provider document.
        await new File(exportUri).copy(new Directory(permission.directoryUri));
      } finally { await FileSystem.deleteAsync(exportUri, { idempotent: true }); }
      setNotice(`Saved ${name} to your chosen folder.`);
    } catch (err) { setError(`${err instanceof Error ? err.message : String(err)} You can also use “Share video” to export the file.`); }
    finally { setSaving(false); }
  };

  const shareVideo = async () => {
    setSaving(true); setError('');
    try {
      const uri = await fetchResult();
      if (!await Sharing.isAvailableAsync()) throw new Error('Sharing is not available on this device.');
      await Sharing.shareAsync(uri, { mimeType: 'video/mp4', dialogTitle: 'Save or share your detected video' });
    } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
    finally { setSaving(false); }
  };

  const shareSoundEvents = async (format: AudioVisualFormat) => {
    if (!connection || !job || locked || audioExportController.current) return;
    const controller = new AbortController();
    const generation = runId.current;
    audioExportController.current = controller;
    setAudioExporting(format); setError(''); setNotice('');
    let exportUri: string | null = null;
    try {
      if (!await Sharing.isAvailableAsync()) throw new AudioVisualExportError('Sharing is not available on this device.');
      await FileSystem.makeDirectoryAsync(CACHE_FOLDER, { intermediates: true });
      const exported = await downloadAudioVisualExport(connection, job, format, CACHE_FOLDER, {
        createTask: (source, destination, headers) => FileSystem.createDownloadResumable(source, destination, { headers }),
        deletePartial: destination => FileSystem.deleteAsync(destination, { idempotent: true }),
      }, controller.signal);
      exportUri = exported.uri;
      if (!mounted.current || generation !== runId.current || controller.signal.aborted) return;
      await Sharing.shareAsync(exported.uri, { mimeType: exported.mimeType, dialogTitle: 'Share experimental sound events' });
      if (mounted.current && generation === runId.current && !controller.signal.aborted) setNotice('Sound export opened for sharing.');
    } catch (err) {
      if (mounted.current && generation === runId.current) {
        if (controller.signal.aborted) setNotice('Sound export cancelled.');
        else setError(err instanceof AudioVisualExportError || err instanceof ApiError ? err.message : 'Could not share sound results. Please try again.');
      }
    } finally {
      if (exportUri && (!mounted.current || generation !== runId.current || controller.signal.aborted)) {
        await FileSystem.deleteAsync(exportUri, { idempotent: true }).catch(() => {});
      }
      // Successful exports remain in the existing private session cache until
      // start-over/launch cleanup, allowing a share recipient to finish reading.
      if (audioExportController.current === controller) audioExportController.current = null;
      if (mounted.current && generation === runId.current) setAudioExporting(null);
    }
  };

  const startOver = async () => {
    setError('');
    try {
      await clearServerJob(); setResultUri(null);
      await FileSystem.deleteAsync(CACHE_FOLDER, { idempotent: true });
      if (picked) await FileSystem.deleteAsync(picked.uri, { idempotent: true });
      setPicked(null); setNotice('');
    } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
  };

  const soundResults = audioVisualSummary(job);
  const barkResults = barkAnalysisSummary(job);
  const playBark = (seconds: number) => {
    if (!job || job.status !== 'ready' || barkResults?.seekState !== 'available') return;
    const intent = { id: ++seekId.current, jobId: job.id, seconds };
    setError('');
    if (barkResults.seekTarget === 'original_video') {
      if (!picked) return;
      cancelBarkPreview(); setPreviewKind('original');
      setSeekRequest({ ...intent, uri: picked.uri });
    } else if (barkResults.seekTarget === 'analysis_playback') {
      if (!connection) return;
      const generation = runId.current;
      const previous = barkPlaybackLoad.current;
      if (previous && (previous.jobId !== job.id || previous.generation !== generation)) cancelBarkPreview();
      pendingBarkTap.current = intent;
      setPreviewKind('analysis');
      const cached = barkPlaybackCache.current;
      if (cached?.jobId === job.id) {
        setAnalysisPreview(cached); setSeekRequest({ ...intent, uri: cached.uri });
        pendingBarkTap.current = null;
      } else if (!barkPlaybackLoad.current) {
        const loading = { controller: new AbortController(), jobId: job.id, generation };
        barkPlaybackLoad.current = loading; setBarkPlaybackLoading(true); setSeekRequest(null); setAnalysisPreview(null);
        void (async () => {
          try {
            await FileSystem.makeDirectoryAsync(CACHE_FOLDER, { intermediates: true });
            const preview = await downloadBarkPlayback(connection, job, CACHE_FOLDER, {
              createTask: (url, destination, headers) => FileSystem.createDownloadResumable(url, destination, { headers }),
              deletePartial: destination => FileSystem.deleteAsync(destination, { idempotent: true }),
            }, loading.controller.signal);
            if (!mounted.current || loading.controller.signal.aborted || barkPlaybackLoad.current !== loading
                || runId.current !== generation || activeSession.current?.id !== job.id) {
              await FileSystem.deleteAsync(preview.uri, { idempotent: true }); return;
            }
            barkPlaybackCache.current = preview; setAnalysisPreview(preview);
            const latest = pendingBarkTap.current;
            if (latest?.jobId === job.id) setSeekRequest({ ...latest, uri: preview.uri });
            pendingBarkTap.current = null;
          } catch (err) {
            if (mounted.current && barkPlaybackLoad.current === loading && !loading.controller.signal.aborted
                && runId.current === generation && activeSession.current?.id === job.id) {
              setError(err instanceof BarkPlaybackError || err instanceof ApiError ? err.message : 'Could not load the analysis preview. Tap the time to retry.');
            }
          } finally {
            if (barkPlaybackLoad.current === loading) {
              barkPlaybackLoad.current = null;
              if (mounted.current) setBarkPlaybackLoading(false);
            }
          }
        })();
      }
    } else return;
    scrollRef.current?.scrollTo({ y: Math.max(0, resultTop.current - 12), animated: true });
  };
  const timestampPreviewUri = previewKind === 'original' ? picked?.uri
    : previewKind === 'analysis' && analysisPreview !== null && analysisPreview.jobId === job?.id ? analysisPreview.uri : null;
  const timestampPreviewError = (message: string) => {
    setError(message);
    if (previewKind === 'analysis') barkPlaybackCache.current = null;
  };
  const soundCard = soundResults && <View style={styles.card} accessibilityLabel="Experimental sound results">
    <Text style={styles.cardTitle}>{barkResults ? 'Bark analysis' : 'Experimental sound results'}</Text>
    <Text style={styles.hint} accessibilityLiveRegion="polite">{barkResults?.message ?? soundResults.message}</Text>
    {barkResults?.state === 'ready' && barkResults.events.length > 0 && <Text style={styles.filename}>{barkResults.matchingState === 'experimental' ? 'Bark intervals · possible dog matches' : 'Unassigned bark intervals'}</Text>}
    {barkResults?.state === 'ready' && barkResults.events.map((event, index) =>
      <Pressable key={`${index}-${event.startSeconds}`} style={styles.statisticRow} accessibilityRole="button"
        accessibilityLabel={`${event.seekSeconds === null ? 'Possible bark' : 'Play possible bark'} at ${event.timeLabel}`}
        accessibilityState={{ disabled: !readyJob || event.seekSeconds === null || (barkResults.seekTarget === 'analysis_playback' ? !connection : !picked) }}
        disabled={!readyJob || event.seekSeconds === null || (barkResults.seekTarget === 'analysis_playback' ? !connection : !picked)} onPress={() => { if (event.seekSeconds !== null) playBark(event.seekSeconds); }}>
        <Text style={styles.statisticText}>Possible bark{event.suggestedDogId !== undefined ? ` · Dog #${event.suggestedDogId}?` : ' · Unassigned'} · <Text style={event.seekSeconds === null ? undefined : styles.orange}>{event.timeLabel}{event.seekSeconds !== null ? ' ▶' : ''}</Text></Text>
        {event.visualDepthMetres !== undefined && <Text style={styles.hint}>Depth Pro ≈ {event.visualDepthMetres.toFixed(1)} m · bark-level estimate ≈ {event.acousticDistanceMetres!.toFixed(1)} m · uncalibrated agreement check</Text>}
      </Pressable>)}
    {barkResults?.state === 'ready' && barkResults.hiddenCount > 0 &&
      <Text style={styles.hint}>Showing the first {barkResults.events.length} of {barkResults.barkCount} possible bark intervals.</Text>}
    {barkResults?.state === 'ready' && <Text style={styles.hint}>{BARK_TIMING_NOTE}</Text>}
    {barkResults?.matchingState === 'unavailable' && <Text style={styles.hint}>Dog matching is unavailable for this clip. Bark times are still available.</Text>}
    {barkResults?.state === 'ready' && barkResults.events.length > 0 && <Text style={styles.hint}>{barkResults.seekMessage}</Text>}
    <Text style={styles.hint}>{AUDIO_VISUAL_UNCERTAINTY}</Text>
    {soundResults.state === 'ready' && soundResults.formats.map(format =>
      <Button key={format} label={audioExporting === format ? `Preparing ${format.toUpperCase()}…` : `Share sound events (${format.toUpperCase()})`}
        secondary disabled={locked} onPress={() => void shareSoundEvents(format)} />)}
    {soundResults.state === 'ready' && soundResults.formats.length === 0 && <Text style={styles.hint}>Sound files are unavailable for this result.</Text>}
    {audioExporting !== null && <Button label="Cancel sound export" secondary onPress={() => audioExportController.current?.abort()} />}
  </View>;

  const progress = uploading ? uploadProgress : downloading ? downloadProgress : job?.progress;
  return <SafeAreaView style={styles.root}>
    <StatusBar style="dark" />
    <ScrollView ref={scrollRef} contentContainerStyle={styles.page} keyboardShouldPersistTaps="handled">
      <View style={styles.logoWrap}><Image source={require('./assets/logo.png')} style={styles.logo} resizeMode="contain" accessibilityLabel="Happy barking beagle logo" /></View>
      <Pressable accessibilityRole="button" disabled={locked || !!job} onPress={() => setSettingsOpen(!settingsOpen)} style={styles.connectionButton}>
        <Text style={styles.connectionText}>● {connection ? 'PC connection' : 'Connect your PC'}  ⚙</Text>
      </Pressable>
      {settingsOpen && <View style={styles.card}>
        <Text style={styles.cardTitle}>Your private PC server</Text>
        <Text style={styles.copy}>Connect Tailscale on your phone and PC, then enter the HTTPS address and API token. No public server is needed.</Text>
        <Text style={styles.label}>SERVER URL</Text><TextInput accessibilityLabel="Server HTTPS URL" style={styles.input} value={url} onChangeText={setUrl} placeholder="https://your-pc.your-tailnet.ts.net:8443" autoCapitalize="none" autoCorrect={false} keyboardType="url" />
        <Text style={styles.label}>API TOKEN</Text><TextInput accessibilityLabel="API token" style={styles.input} value={token} onChangeText={setToken} placeholder="Token from server.local.json" secureTextEntry autoCapitalize="none" autoCorrect={false} />
        <Button label={checking ? 'Connecting…' : 'Test & save connection'} onPress={() => void checkConnection()} disabled={checking || locked || !!job} />
      </View>}
      {!!error && <View style={styles.errorBox} accessibilityLiveRegion="polite"><Text style={styles.errorText}>{error}</Text></View>}
      {!!notice && <Text style={styles.notice} accessibilityLiveRegion="polite">{notice}</Text>}
      {!processing && !readyJob && <>
        <Text style={styles.kicker}>MADE FOR YOUR BEST FRIEND</Text>
        <Text style={styles.heading}>Every dog.{ '\n' }In the picture<Text style={styles.orange}>.</Text></Text>
        <Text style={styles.copy}>Find and track dogs in your video. Dog IDs appear on the boxes; final breed predictions appear in the statistics below your result.</Text>
        <View style={[styles.card, styles.uploadCard]}>
          {picked ? <><VideoPreview uri={picked.uri} /><Text style={styles.filename} numberOfLines={2}>{picked.name}</Text><Text style={styles.hint}>{picked.size ? `${(picked.size / 1024 / 1024).toFixed(1)} MiB · ` : ''}Ready to analyze</Text><Button label="Analyze video" disabled={locked} onPress={() => void analyze()} /><Button label="Change video" secondary disabled={locked} onPress={() => void chooseVideo()} /></>
            : <><View style={styles.videoIcon}><Text style={styles.iconText}>▷</Text></View><Text style={styles.cardTitle}>A video worth a closer look</Text><Text style={styles.copy}>Pick a clip. We'll take it from here.</Text><Button label="＋  Choose video" disabled={locked} onPress={() => void chooseVideo()} /><Text style={styles.hint}>Up to 250 MiB · 5 minutes · 4096 px per side</Text></>}
        </View>
        <Text style={styles.benefits}>✓  Boxes built in     ↓  Ready to download</Text>
      </>}
      {processing && <>
        <Text style={styles.kicker}>A LITTLE PATIENCE. A LOT OF INSIGHT.</Text>
        <Text style={styles.heading}>Good things.{ '\n' }In the making<Text style={styles.orange}>.</Text></Text>
        <Text style={styles.copy}>Your PC is working on your video. Keep the app open and Tailscale connected.</Text>
        <View style={styles.card}>
          <ActivityIndicator size="large" color={COLORS.orange} style={{ marginVertical: 24 }} />
          <Text style={styles.cardTitle} accessibilityLiveRegion="polite">{stageLabel(job, uploading)}</Text>
          {progress != null && <><View style={styles.progressTrack}><View style={[styles.progressFill, { width: `${Math.min(100, Math.round(progress * 100))}%` }]} /></View><Text style={styles.hint}>{Math.round(progress * 100)}% {uploading ? 'uploaded' : 'of reported frames processed'}</Text></>}
          <Text style={styles.stage}>1. {uploading ? 'Uploading video' : '✓ Video uploaded'}</Text>
          <Text style={styles.stage}>2. Finding dogs, checking breeds on each crop</Text>
          <Text style={styles.stage}>3. Preparing your downloadable MP4</Text>
          {!uploading && <Button label="Cancel processing" secondary onPress={() => Alert.alert('Cancel this video?', 'The temporary server files will be deleted.', [{ text: 'Keep processing', style: 'cancel' }, { text: 'Cancel video', style: 'destructive', onPress: () => void startOver() }])} />}
        </View>
      </>}
      {processing && soundCard}
      {readyJob && <>
        <Text style={styles.kicker}>READY FOR A REPLAY</Text>
        <Text style={styles.heading}>A clearer view.{ '\n' }A happier tail<Text style={styles.orange}>.</Text></Text>
        <Text style={styles.copy}>Your MP4 shows dog boxes and IDs only. Find each dog's final voted breed in the statistics below.</Text>
        <View style={styles.card} onLayout={event => { resultTop.current = event.nativeEvent.layout.y; }}>
          {previewKind !== 'processed' && timestampPreviewUri ? <VideoPreview key={`${job.id}:${previewKind}:${timestampPreviewUri}`} uri={timestampPreviewUri} jobId={job.id} seek={seekRequest} onSeekError={timestampPreviewError} />
            : previewKind === 'analysis' ? <><View style={styles.videoIcon}>{barkPlaybackLoading ? <ActivityIndicator color={COLORS.orange} /> : <Text style={styles.iconText}>▷</Text>}</View><Text style={styles.cardTitle}>{barkPlaybackLoading ? 'Loading analysis preview…' : 'Tap a bark time to load its preview'}</Text></>
            : resultUri ? <VideoPreview key={`${job.id}:processed:${resultUri}`} uri={resultUri} /> : <><View style={styles.videoIcon}><Text style={styles.iconText}>✓</Text></View><Text style={styles.cardTitle}>Your video is ready</Text><Button label="Load result preview" secondary disabled={locked} onPress={() => void previewResult()} /></>}
          <Text style={styles.filename}>{previewKind === 'original' ? 'Original video' : previewKind === 'analysis' ? 'Analysis preview' : 'bark_detected.mp4'}</Text>
          <Text style={styles.hint}>{previewKind === 'analysis' ? 'Preview uses the analyzed audio track. Download and share still use the processed MP4.'
            : previewKind === 'original' ? 'Playing your original clip. Download and share still use the processed MP4.' : 'Dog IDs match the statistics below. The downloaded MP4 does not include breed text.'}</Text>
          {barkPlaybackLoading && <Button label="Cancel preview download" secondary onPress={() => { cancelBarkPreview(); setPreviewKind('processed'); setSeekRequest(null); }} />}
          {previewKind !== 'processed' && <Button label={downloading ? 'Loading processed video…' : 'Show processed video'} secondary disabled={downloading} onPress={() => {
            cancelBarkPreview(); setPreviewKind('processed'); setSeekRequest(null);
            if (!resultUri) void previewResult();
          }} />}
          <Button label={saving ? 'Saving…' : downloading ? 'Downloading…' : '↓  Download video'} onPress={() => void saveVideo()} disabled={locked} />
          <Button label="Share video" secondary onPress={() => void shareVideo()} disabled={locked} />
          {downloading && <Text style={styles.hint} accessibilityLiveRegion="polite">{downloadProgress == null ? 'Downloading from your PC…' : `${Math.round(downloadProgress * 100)}% downloaded`}</Text>}
        </View>
        <View style={styles.card} accessibilityLabel="Dog statistics">
          <Text style={styles.cardTitle}>Dog statistics</Text>
          {job.dog_statistics === undefined ? <Text style={styles.hint}>Statistics are unavailable for this older result. Analyze again with the updated PC server.</Text>
            : job.dog_statistics.length === 0 ? <Text style={styles.hint}>No confirmed dogs were found. Your processed video is still available.</Text>
            : job.dog_statistics.map(dog => <View key={dog.dog_id} style={styles.statisticRow}>
                <Text style={styles.statisticText}>{dogStatisticText(dog)}</Text>
                {barkResults?.state === 'ready' && <>
                  <Text style={styles.hint}>{barkResults.dogMatches?.[dog.dog_id]?.length
                    ? `${barkResults.dogMatches[dog.dog_id].length} possible bark matches · unconfirmed` : 'Bark source not identified'}</Text>
                  {barkResults.dogMatches?.[dog.dog_id]?.slice(0, 12).map((event, index) =>
                    <Pressable key={`${index}-${event.startSeconds}`} accessibilityRole="button"
                      accessibilityLabel={`Play possible bark match for Dog ${dog.dog_id} at ${event.timeLabel}`}
                      disabled={!readyJob || event.seekSeconds === null || (barkResults.seekTarget === 'analysis_playback' ? !connection : !picked)}
                      onPress={() => { if (event.seekSeconds !== null) playBark(event.seekSeconds); }}>
                      <Text style={styles.hint}>{event.matchMethod === 'mouth_motion' ? 'Mouth-motion candidate' : 'Signature + breed candidate'} · <Text style={event.seekSeconds === null ? undefined : styles.orange}>{event.timeLabel}{event.seekSeconds !== null ? ' ▶' : ''}</Text></Text>
                    </Pressable>)}
                </>}
              </View>)}
          <Text style={styles.hint}>One final non-unknown vote winner per tracked dog. Breed predictions and tracking IDs can be wrong. Statistics are temporary and are not embedded in the MP4.</Text>
        </View>
        {soundCard}
        <Button label="Analyze another video  ↗" secondary onPress={() => void startOver()} disabled={locked} />
        <Text style={styles.hint}>Server copy expires 30 minutes after processing. Save your copy before leaving.</Text>
      </>}
      {!processing && !readyJob && soundCard}
      <Text style={styles.modelNote}>{health?.model ?? 'GPU inference · Dog detection followed by crop-only breed detection'}</Text>
      <Text style={styles.footer}>No account in the app. No saved history.{ '\n' }Videos are processed temporarily, then deleted.</Text>
    </ScrollView>
  </SafeAreaView>;
}

export default function App() { return <SafeAreaProvider><MainScreen /></SafeAreaProvider>; }

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: COLORS.cream },
  page: { padding: 24, paddingBottom: 32, maxWidth: 540, width: '100%', alignSelf: 'center' },
  logoWrap: { alignItems: 'center', marginBottom: 8 }, logo: { width: 154, height: 154 },
  connectionButton: { alignSelf: 'center', padding: 10, marginBottom: 24 }, connectionText: { color: COLORS.muted, fontSize: 12 },
  kicker: { color: COLORS.orange, fontSize: 10, fontWeight: '700', letterSpacing: 1.4, marginBottom: 14 },
  heading: { color: COLORS.brown, fontSize: 36, lineHeight: 41, fontWeight: '800', letterSpacing: -1.1, marginBottom: 16 },
  orange: { color: COLORS.orange }, copy: { color: COLORS.muted, fontSize: 14, lineHeight: 22, marginBottom: 22 },
  card: { backgroundColor: COLORS.surface, borderColor: COLORS.border, borderWidth: 1, borderRadius: 24, padding: 20, marginBottom: 18 },
  uploadCard: { borderStyle: 'dashed', paddingTop: 28 }, cardTitle: { color: COLORS.brown, fontSize: 18, fontWeight: '700', textAlign: 'center', marginBottom: 12 },
  videoIcon: { backgroundColor: '#F8E6D0', width: 76, height: 76, borderRadius: 22, alignItems: 'center', justifyContent: 'center', alignSelf: 'center', marginBottom: 22 },
  iconText: { color: COLORS.orange, fontSize: 38 }, button: { minHeight: 54, paddingHorizontal: 16, paddingVertical: 16, borderRadius: 14, backgroundColor: COLORS.orange, alignItems: 'center', justifyContent: 'center', marginTop: 8 },
  secondary: { backgroundColor: 'transparent', borderWidth: 1, borderColor: COLORS.border }, buttonText: { color: '#FFF9EF', fontSize: 15, fontWeight: '700' },
  hint: { textAlign: 'center', color: COLORS.muted, fontSize: 11, lineHeight: 18, marginTop: 12, marginBottom: 8 },
  benefits: { textAlign: 'center', fontSize: 11, color: COLORS.muted, marginVertical: 8 }, filename: { color: COLORS.brown, fontSize: 14, fontWeight: '600', marginTop: 14, textAlign: 'center' },
  video: { width: '100%', aspectRatio: 16 / 9, borderRadius: 14, backgroundColor: '#211813' },
  label: { color: COLORS.muted, fontSize: 10, fontWeight: '700', letterSpacing: 1, marginBottom: 8 },
  input: { borderWidth: 1, borderColor: COLORS.border, borderRadius: 12, minHeight: 50, padding: 12, color: COLORS.brown, backgroundColor: COLORS.cream, marginBottom: 16 },
  errorBox: { padding: 14, borderRadius: 12, backgroundColor: '#FCE8DF', marginBottom: 18 }, errorText: { color: '#A52A24', lineHeight: 20, fontSize: 13 },
  notice: { color: COLORS.orange, lineHeight: 20, fontSize: 12, marginBottom: 18, textAlign: 'center' },
  progressTrack: { height: 7, backgroundColor: '#F2DFCB', borderRadius: 4, marginTop: 16, overflow: 'hidden' }, progressFill: { height: '100%', backgroundColor: COLORS.orange },
  stage: { color: COLORS.muted, fontSize: 13, paddingVertical: 10 },
  statisticRow: { paddingVertical: 12, borderBottomWidth: 1, borderBottomColor: COLORS.border },
  statisticText: { color: COLORS.brown, fontSize: 15, lineHeight: 23, fontWeight: '600' },
  modelNote: { color: COLORS.muted, fontSize: 10, lineHeight: 17, textAlign: 'center', marginTop: 24 },
  footer: { color: COLORS.muted, fontSize: 10, lineHeight: 18, textAlign: 'center', marginTop: 20 },
});
