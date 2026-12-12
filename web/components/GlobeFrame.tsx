'use client';

import { useEffect, useRef, useState, useCallback } from 'react';
import { useGlobeBridge, GlobeCommands } from '@/lib/gep-bridge';
import { cn } from '@/lib/utils';
import { Maximize, Minimize, Mic, Globe, AlertCircle, RefreshCw, Settings, ChevronLeft, ChevronRight, Layers, MapPin, Video, Camera, Image as ImageIcon } from 'lucide-react';
import { PermissionManager, useMicrophonePermission, type PermissionStatus } from '@/lib/permissions';

interface GlobeFrameProps {
  className?: string;
  url?: string;
  onEvent?: (event: any) => void;
}

export function GlobeFrame({ className, url, onEvent }: GlobeFrameProps) {
  // Build the iframe src URL robustly:
  // - Use provided url prop, or NEXT_PUBLIC_GLOBE_URL env var, or fallback to production URL
  // - Ensure no trailing slash, then append bridge_origin with correct separator (? or &)
  const rawUrl =
    url ||
    (typeof process !== 'undefined' && process.env.NEXT_PUBLIC_GLOBE_URL
      ? process.env.NEXT_PUBLIC_GLOBE_URL
      : 'https://globe.coreai3d.nl/?embed=1');
  
  const baseUrl = rawUrl.replace(/\/$/, '');
  const separator = baseUrl.includes('?') ? '&' : '?';
  const globeUrl = `${baseUrl}${separator}bridge_origin=${encodeURIComponent(typeof window !== 'undefined' ? window.location.origin : '')}`;
  const [fullscreen, setFullscreen] = useState(false);
  const [controlsOpen, setControlsOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const isMobile = typeof window !== 'undefined' && window.innerWidth < 1024;

  const bridge = useGlobeBridge({
    origin: new URL(globeUrl).origin,
    onEvent: (message) => {
      onEvent?.(message);
    },
  });

  const toggleFullscreen = () => {
    const el = containerRef.current;
    if (!el) return;
    if (!fullscreen) {
      void el.requestFullscreen?.().catch(() => {});
    } else {
      void document.exitFullscreen?.().catch(() => {});
    }
  };

  useEffect(() => {
    const onChange = () => setFullscreen(!!document.fullscreenElement);
    document.addEventListener('fullscreenchange', onChange);
    return () => document.removeEventListener('fullscreenchange', onChange);
  }, []);

  // Auto-close controls on mobile when selecting an action
  const handleMobileAction = () => {
    if (isMobile) setControlsOpen(false);
  };

  return (
    <div
      ref={containerRef}
      className={cn(
        'relative bg-black rounded-xl border border-core-border overflow-hidden',
        fullscreen
          ? 'fixed inset-0 z-50 w-screen h-screen bg-black'
          : 'aspect-video lg:aspect-auto lg:h-[calc(100vh-5rem)]',
        className,
      )}
    >
      <iframe
        ref={bridge.iframeRef}
        src={globeUrl}
        title="God's Eye View"
        className="w-full h-full border-0 bg-black touch-none"
        allow="fullscreen; autoplay; microphone; camera; gyroscope; accelerometer"
        loading="eager"
      />
      {!bridge.ready && (
        <div className="absolute inset-0 flex flex-col items-center justify-center bg-black/80 text-text-muted z-10">
          <Globe className="w-12 h-12 mb-2 animate-pulse" />
          <div className="text-sm font-medium">Loading God's Eye View…</div>
          <div className="text-xs text-text-muted mt-2 text-center px-4">
            {bridge.error ? bridge.error : 'Connecting to globe.coreai3d.nl…'}
          </div>
        </div>
      )}

      {/* Mobile Controls Toggle */}
      {isMobile && (
        <button
          onClick={() => setControlsOpen(!controlsOpen)}
          className="absolute top-2 right-2 z-20 p-3 rounded-full bg-black/60 text-white hover:bg-black/80 transition-colors min-h-[48px] min-w-[48px] flex items-center justify-center shadow-lg"
          aria-label={controlsOpen ? 'Close controls' : 'Open controls'}
          aria-expanded={controlsOpen}
        >
          {controlsOpen ? <ChevronLeft className="w-5 h-5" /> : <Settings className="w-5 h-5" />}
        </button>
      )}

      {/* Desktop Fullscreen Button */}
      {!isMobile && (
        <div className="absolute top-2 right-2 flex gap-1 z-20">
          <button
            onClick={toggleFullscreen}
            className="p-2 rounded bg-black/60 text-white hover:bg-black/80 transition-colors min-h-[44px] min-w-[44px]"
            aria-label={fullscreen ? 'Exit fullscreen' : 'Enter fullscreen'}
          >
            {fullscreen ? <Minimize className="w-5 h-5" /> : <Maximize className="w-5 h-5" />}
          </button>
        </div>
      )}

      {/* Mobile Controls Panel - Bottom Sheet */}
      {isMobile && controlsOpen && (
        <div className="fixed bottom-0 left-0 right-0 z-40 animate-slide-up pb-safe">
          <div className="bg-core-bgSecondary border-t border-core-border rounded-t-2xl shadow-mobile-sheet max-h-[70vh] flex flex-col">
            {/* Drag Handle */}
            <div className="flex items-center justify-center py-2">
              <div className="w-10 h-1 bg-core-border rounded-full" />
            </div>
            
            {/* Controls Header */}
            <div className="px-4 py-3 border-b border-core-border flex items-center justify-between">
              <h2 className="text-lg font-semibold text-text-primary flex items-center gap-2">
                <Globe className="w-5 h-5" /> Globe Controls
              </h2>
              <button
                onClick={() => setControlsOpen(false)}
                className="p-2 text-text-muted hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px] min-w-[44px]"
                aria-label="Close controls"
              >
                <ChevronRight className="w-5 h-5" />
              </button>
            </div>

            {/* Controls Content */}
            <div className="flex-1 overflow-y-auto p-3 scroll-touch">
              <GlobeControl 
                send={bridge.send} 
                sendAndAwait={bridge.sendAndAwait} 
                ready={bridge.ready}
                onAction={handleMobileAction}
              />
              <div className="pt-2">
                <GlobeMIC send={bridge.send} ready={bridge.ready} />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Desktop Controls Overlay - Top Right when not in sidebar */}
      {!isMobile && !fullscreen && (
        <div className="absolute top-2 right-2 z-10">
          <div className="bg-core-card/90 backdrop-blur-sm border border-core-border rounded-xl p-2 shadow-lg min-w-[200px]">
            <GlobeControl 
              send={bridge.send} 
              sendAndAwait={bridge.sendAndAwait} 
              ready={bridge.ready}
            />
          </div>
        </div>
      )}
    </div>
  );
}

interface GlobeControlProps {
  send: (message: any) => void;
  sendAndAwait: (message: any, timeoutMs?: number) => Promise<any>;
  ready: boolean;
  onAction?: () => void;
}

export function GlobeControl({ send, sendAndAwait, ready, onAction }: GlobeControlProps) {
  const [last, setLast] = useState<string>('');
  const isMobile = typeof window !== 'undefined' && window.innerWidth < 768;

  const invoke = async (name: keyof typeof GlobeCommands, args: any) => {
    if (!ready) return;
    try {
      const cmdFn = GlobeCommands[name] as (a: any) => any;
      const reply = await sendAndAwait(cmdFn(args), 5000);
      setLast(
        `ok: ${String((reply as any)?.payload?.ok ?? (reply as any)?.ok)}`,
      );
      onAction?.();
    } catch (err) {
      setLast('error: ' + (err as Error)?.message);
    }
  };

  const buttons: Array<{ name: keyof typeof GlobeCommands; args: any; label: string; icon: any }> = [
    { name: 'flyTo', args: { locationId: 'tokyo', viewMode: 'close' }, label: 'Fly to Tokyo', icon: MapPin },
    { name: 'enterCockpit', args: { targetLayer: 'flights' }, label: 'Enter Cockpit', icon: Video },
    { name: 'exitCockpit', args: {}, label: 'Exit Cockpit', icon: Minimize },
    { name: 'applySensorStyle', args: { style: 'thermal' }, label: 'Thermal', icon: Camera },
    { name: 'setLayer', args: { layerId: 'flights', enabled: true }, label: 'Flights On', icon: Layers },
    { name: 'setLayer', args: { layerId: 'flights', enabled: false }, label: 'Flights Off', icon: Layers },
    { name: 'runDirectorScene', args: { action: 'list' }, label: 'Director List', icon: ImageIcon },
    { name: 'captureScreenshot', args: {}, label: 'Screenshot', icon: Camera },
  ];

  return (
    <div className={cn('space-y-2', isMobile && 'p-1')}>
      <h2 className="text-sm font-bold text-text-primary flex items-center gap-2">
        <Globe className="w-4 h-4" /> Globe Control
      </h2>
      <div className={cn('grid gap-2', isMobile ? 'grid-cols-2' : 'grid-cols-1')}>
        {buttons.map((btn) => {
          const Icon = btn.icon;
          return (
            <button
              key={btn.name}
              onClick={() => invoke(btn.name, btn.args)}
              disabled={!ready}
              className={cn(
                'px-3 py-2.5 rounded-lg bg-electric-blue/10 text-electric-blue hover:bg-electric-blue/20 disabled:opacity-50 transition-colors',
                'flex items-center gap-2 font-medium text-sm',
                'min-h-[44px] min-w-[44px]',
                isMobile && 'justify-center px-2 py-3 text-xs'
              )}
            >
              <Icon className="w-4 h-4 flex-shrink-0" />
              <span className={isMobile ? 'hidden sm:inline' : 'inline'}>{btn.label}</span>
              <span className={isMobile ? 'inline sm:hidden' : 'hidden'}>
                {btn.label.split(' ').map(w => w[0]).join('')}
              </span>
            </button>
          );
        })}
      </div>
      {last && (
        <div className="text-xs text-text-muted border-t border-core-border/50 pt-2 text-center">
          {last}
        </div>
      )}
    </div>
  );
}

interface GlobeMICProps {
  send: (message: any) => void;
  ready: boolean;
}

export function GlobeMIC({ send, ready }: GlobeMICProps) {
  const [listening, setListening] = useState(false);
  const [transcript, setTranscript] = useState('');
  const [permissionStatus, setPermissionStatus] = useState<PermissionStatus>({
    granted: false,
    denied: false,
    prompt: false,
    unavailable: false,
  });
  const [error, setError] = useState<string | null>(null);
  const [showPermissionGuide, setShowPermissionGuide] = useState(false);
  const permissionManager = PermissionManager.getInstance();
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const recognitionRef = useRef<any>(null);
  const isMobile = typeof window !== 'undefined' && window.innerWidth < 768;

  useEffect(() => {
    if (!ready) return;
    const checkStatus = async () => {
      try {
        const status = await permissionManager.checkMicrophonePermission();
        setPermissionStatus(status);
      } catch (e) {
        console.error('Permission check failed:', e);
      }
    };
    checkStatus();
  }, [ready]);

  const stopTracks = useCallback(() => {
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach(track => track.stop());
      mediaStreamRef.current = null;
    }
  }, []);

  const handleMicClick = async () => {
    if (!ready) return;

    if (permissionStatus.denied && !permissionStatus.prompt) {
      setShowPermissionGuide(true);
      setError('Microphone access denied. Please enable it in browser settings.');
      return;
    }

    try {
      setError(null);
      const stream = await permissionManager.requestMicrophoneWithUserGesture();
      mediaStreamRef.current = stream;
      setPermissionStatus({ granted: true, denied: false, prompt: false, unavailable: false });
      startSpeechRecognition();
    } catch (err) {
      const errorName = (err as Error)?.name || '';
      const errorMessage = (err as Error)?.message || 'Unknown error';
      let userMessage = '';
      let showGuide = false;

      switch (errorName) {
        case 'NotAllowedError':
          userMessage = 'Microphone permission denied. Please allow microphone access and try again.';
          showGuide = true;
          break;
        case 'NotFoundError':
          userMessage = 'No microphone found. Please connect a microphone and try again.';
          break;
        case 'NotReadableError':
          userMessage = 'Microphone is in use by another application. Please close other apps using the microphone.';
          break;
        case 'SecurityError':
          userMessage = 'Microphone access blocked by security policy. Please use HTTPS and try again.';
          showGuide = true;
          break;
        default:
          if (errorMessage.includes('timeout')) {
            userMessage = 'Permission request timed out. Please tap the microphone button again to retry.';
          } else if (errorMessage.includes('secure context') || errorMessage.includes('HTTPS')) {
            userMessage = 'Microphone requires HTTPS. Please access the site via HTTPS.';
            showGuide = true;
          } else {
            userMessage = `Microphone error: ${errorMessage}`;
          }
      }

      setError(userMessage);
      if (showGuide) setShowPermissionGuide(true);
      
      if (errorName === 'NotAllowedError' || errorName === 'SecurityError') {
        setPermissionStatus({ granted: false, denied: true, prompt: true, unavailable: false });
      } else if (errorName === 'NotFoundError') {
        setPermissionStatus({ granted: false, denied: false, prompt: false, unavailable: true });
      } else if (errorName === 'NotReadableError') {
        setPermissionStatus({ granted: false, denied: true, prompt: false, unavailable: false });
      }
    }
  };

  const startSpeechRecognition = () => {
    const SpeechRecognition =
      typeof window !== 'undefined'
        ? (window as any).SpeechRecognition ||
          (window as any).webkitSpeechRecognition
        : null;
    
    if (!SpeechRecognition) {
      setError('Speech recognition not supported in this browser');
      setPermissionStatus({ granted: false, denied: false, prompt: false, unavailable: true });
      return;
    }

    const rec = new SpeechRecognition();
    rec.continuous = false;
    rec.interimResults = false;
    rec.lang = 'en-US';
    
    rec.onresult = (event: any) => {
      const result = event.results[0][0].transcript;
      setTranscript(result);
    };
    
    rec.onend = () => {
      setListening(false);
      if (transcript && transcript !== 'Listening…') {
        send(GlobeCommands.voiceCommand({ transcript }));
        setTranscript('');
      }
      stopTracks();
    };
    
    rec.onerror = (event: any) => {
      const errorName = event.error || 'unknown';
      setListening(false);
      
      switch (errorName) {
        case 'not-allowed':
          setError('Speech recognition permission denied. Please check browser settings.');
          setShowPermissionGuide(true);
          break;
        case 'no-speech':
          setTranscript('No speech detected. Try speaking louder or closer to the microphone.');
          break;
        case 'audio-capture':
          setError('Audio capture failed. Please check your microphone.');
          break;
        case 'network':
          setError('Network error during speech recognition.');
          break;
        default:
          setError(`Voice error: ${errorName}`);
      }
      stopTracks();
    };
    
    recognitionRef.current = rec;
    setListening(true);
    setTranscript('Listening…');
    rec.start();
  };

  const handleRetry = async () => {
    setShowPermissionGuide(false);
    setError(null);
    await handleMicClick();
  };

  useEffect(() => {
    return () => {
      stopTracks();
      if (recognitionRef.current) {
        try { recognitionRef.current.abort(); } catch {}
      }
    };
  }, [stopTracks]);

  const canRecord = ready && (permissionStatus.granted || permissionStatus.prompt);
  const isDenied = permissionStatus.denied && !permissionStatus.prompt;
  const isUnavailable = permissionStatus.unavailable;

  if (isUnavailable) {
    return (
      <div className="bg-core-card border border-core-border rounded-xl p-3">
        <div className="flex items-center gap-3">
          <div className="p-2 rounded-full bg-gray-700 text-gray-400 min-h-[44px] min-w-[44px] flex items-center justify-center">
            <Mic className="w-5 h-5" />
          </div>
          <div className="flex-1 min-w-0">
            <div className="text-xs font-medium text-text-primary">Microphone unavailable</div>
            <div className="text-[11px] text-text-muted">
              {isMobile ? 'Mobile browser does not support microphone access' : 'Microphone API not supported'}
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-core-card border border-core-border rounded-xl p-3">
      <div className="flex items-center gap-3">
        <button
          onClick={handleMicClick}
          disabled={!canRecord || listening}
          className={cn(
            'p-2 rounded-full transition-colors flex items-center justify-center',
            'min-h-[48px] min-w-[48px]',
            listening && 'bg-red-500 animate-pulse',
            !listening && canRecord && 'bg-electric-blue hover:bg-electric-blue/80',
            !listening && !canRecord && 'bg-gray-700 text-gray-500 cursor-not-allowed',
            isDenied && 'bg-red-500/20 text-red-400',
          )}
          aria-label={listening ? 'Listening' : isDenied ? 'Microphone access denied - click for help' : 'Tap to speak'}
          title={listening 
            ? 'Listening... release to send' 
            : isDenied 
              ? 'Microphone access denied. Click for help.'
              : 'Tap to speak to the globe'}
        >
          <Mic className="w-5 h-5 text-white" />
        </button>
        
        <div className="flex-1 min-w-0">
          <div className="text-xs font-medium text-text-primary truncate">
            {error || transcript || (listening ? 'Listening…' : isDenied ? 'Microphone access denied' : 'Tap mic to speak to the globe')}
          </div>
          <div className="text-[10px] text-text-muted flex items-center gap-2">
            <span>{listening ? 'Listening…' : isDenied ? 'Blocked' : canRecord ? 'Ready' : 'Standby'}</span>
            {isMobile && !permissionStatus.granted && !listening && (
              <span className="px-1.5 py-0.5 text-[9px] bg-amber-500/20 text-amber-400 rounded">
                Mobile: tap to allow
              </span>
            )}
          </div>
        </div>

        {isDenied && (
          <button
            onClick={() => setShowPermissionGuide(true)}
            className="p-1.5 text-text-muted hover:text-amber-400 min-h-[44px] min-w-[44px] flex items-center justify-center"
            aria-label="Permission help"
          >
            <AlertCircle className="w-4 h-4" />
          </button>
        )}

        {showPermissionGuide && (
          <div className="absolute bottom-full left-0 right-0 mb-2 p-3 bg-gray-900 border border-red-500/50 rounded-lg text-xs z-10 animate-slide-up max-w-sm mx-auto">
            <div className="flex items-start gap-2 text-red-300">
              <AlertCircle className="w-4 h-4 mt-0.5 flex-shrink-0" />
              <div className="flex-1">
                <p className="font-medium mb-2">Microphone Access Blocked</p>
                <p className="mb-2 text-text-muted">
                  {permissionStatus.denied && 'Permission was denied. To fix this:'}
                  {permissionStatus.prompt && 'Permission is needed. To grant it:'}
                </p>
                <ul className="space-y-1 text-[11px] text-text-muted">
                  <li>• Chrome/Brave: Click the lock icon 🔒 in address bar → Microphone → Allow</li>
                  <li>• Firefox: Click the shield icon → Permissions → Microphone → Allow</li>
                  <li>• Safari: Safari menu → Settings → Websites → Microphone → Allow</li>
                  <li>• Android: Settings → Apps → Browser → Permissions → Microphone → Allow</li>
                  <li>• Close any overlay apps (screen recorders, etc.) that may block permission</li>
                </ul>
                <div className="flex gap-2 mt-3">
                  <button
                    onClick={handleRetry}
                    className="flex-1 px-2 py-1.5 bg-electric-blue text-white rounded text-xs hover:bg-electric-blue/80 min-h-[44px]"
                  >
                    <RefreshCw className="w-3 h-3 inline mr-1" /> Retry
                  </button>
                  <button
                    onClick={() => setShowPermissionGuide(false)}
                    className="px-2 py-1.5 bg-gray-700 text-white rounded text-xs hover:bg-gray-600 min-h-[44px]"
                  >
                    Dismiss
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        {error && !showPermissionGuide && !isDenied && (
          <div className="absolute bottom-full left-0 right-0 mb-2 p-2 bg-red-500/20 border border-red-500/50 rounded-lg text-xs text-red-300 z-10 animate-slide-up max-w-sm mx-auto">
            {error}
            <button
              onClick={() => setError(null)}
              className="ml-2 text-red-400 hover:text-red-300"
            >
              ✕
            </button>
          </div>
        )}
      </div>
    </div>
  );
}