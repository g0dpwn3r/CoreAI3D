'use client';

import { cn } from '@/lib/utils';
import { useState, useEffect, useRef } from 'react';
import { Copy, Check, Download, RotateCcw, ChevronDown, ChevronUp, FileCode2, Maximize2, Minimize2 } from 'lucide-react';
import { CodeHighlight } from './CodeHighlight';

interface CodeCanvasProps {
  language: string;
  filename: string;
  code: string;
}

const LANGUAGE_LABELS: Record<string, string> = {
  py: 'Python',
  python: 'Python',
  js: 'JavaScript',
  javascript: 'JavaScript',
  jsx: 'JavaScript JSX',
  ts: 'TypeScript',
  typescript: 'TypeScript',
  tsx: 'TypeScript TSX',
  cpp: 'C++',
  c: 'C',
  h: 'C Header',
  hpp: 'C++ Header',
  java: 'Java',
  php: 'PHP',
  go: 'Go',
  rust: 'Rust',
  rs: 'Rust',
  cs: 'C#',
  csharp: 'C#',
  rb: 'Ruby',
  ruby: 'Ruby',
  swift: 'Swift',
  kotlin: 'Kotlin',
  scala: 'Scala',
  sql: 'SQL',
  json: 'JSON',
  xml: 'XML',
  html: 'HTML',
  css: 'CSS',
  scss: 'SCSS',
  less: 'LESS',
  sh: 'Shell',
  bash: 'Bash',
  zsh: 'Zsh',
  ps1: 'PowerShell',
  powershell: 'PowerShell',
  yaml: 'YAML',
  yml: 'YAML',
  toml: 'TOML',
  ini: 'INI',
  md: 'Markdown',
  markdown: 'Markdown',
  r: 'R',
  matlab: 'MATLAB',
  perl: 'Perl',
  lua: 'Lua',
  dart: 'Dart',
  dockerfile: 'Dockerfile',
  graphql: 'GraphQL',
  gql: 'GraphQL',
  text: 'Plain Text',
  txt: 'Plain Text',
};

const getLanguageLabel = (lang: string) => {
  const key = lang.toLowerCase().trim();
  return LANGUAGE_LABELS[key] || lang.toUpperCase();
};

export function CodeCanvas({ language, filename, code }: CodeCanvasProps) {
  const [mounted, setMounted] = useState(false);
  const [edited, setEdited] = useState(code);
  const [expanded, setExpanded] = useState(true);
  const [mode, setMode] = useState<'view' | 'edit'>('view');
  const [copied, setCopied] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const isMobile = typeof window !== 'undefined' && window.innerWidth < 768;

  const codeRef = useRef(code);
  const userEditedRef = useRef(false);

  useEffect(() => {
    if (userEditedRef.current) return;
    codeRef.current = code;
    setEdited(code);
  }, [code]);

  useEffect(() => {
    setMounted(true);
    if (containerRef.current && window.ResizeObserver) {
      const observer = new ResizeObserver(() => {
        // Container resized
      });
      observer.observe(containerRef.current);
      return () => observer.disconnect();
    }
  }, []);

  const label = getLanguageLabel(language);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(edited);
      setCopied(true);
      setMessage('Copied to clipboard');
      setTimeout(() => setCopied(false), 2000);
      setTimeout(() => setMessage(null), 2000);
    } catch {
      setMessage('Copy failed');
      setTimeout(() => setMessage(null), 2000);
    }
  };

  const handleDownload = () => {
    try {
      const blob = new Blob([edited], { type: 'text/plain' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
      setMessage('Downloaded');
      setTimeout(() => setMessage(null), 2000);
    } catch {
      setMessage('Download failed');
      setTimeout(() => setMessage(null), 2000);
    }
  };

  const handleReset = () => {
    userEditedRef.current = false;
    setEdited(code);
    setMessage('Reset to original');
    setTimeout(() => setMessage(null), 2000);
  };

  const handleEditChange = (value: string) => {
    userEditedRef.current = true;
    setEdited(value);
  };

  const handleFullscreenToggle = () => {
    setFullscreen(!fullscreen);
    if (fullscreen) {
      document.body.style.overflow = '';
    } else {
      document.body.style.overflow = 'hidden';
    }
  };

  // Handle escape to exit fullscreen
  useEffect(() => {
    if (!fullscreen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        handleFullscreenToggle();
      }
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [fullscreen]);

  // Prevent body scroll in fullscreen
  useEffect(() => {
    if (fullscreen) {
      document.body.style.overflow = 'hidden';
    }
    return () => {
      document.body.style.overflow = '';
    };
  }, [fullscreen]);

  // Restore body scroll on unmount if fullscreen was active
  useEffect(() => {
    return () => {
      document.body.style.overflow = '';
    };
  }, []);

  const canvasContent = (
    <>
      <div className="flex items-center justify-between px-4 py-2.5 border-b border-core-border bg-core-card flex-wrap gap-2">
        <div className="flex items-center gap-2 text-sm flex-1 min-w-0">
          <FileCode2 className="w-4 h-4 text-electric-blue flex-shrink-0" />
          <span className="font-mono text-text-primary truncate">{filename}</span>
          <span className="px-1.5 py-0.5 text-xs bg-electric-blue/10 text-electric-blue rounded-md border border-electric-blue/30 flex-shrink-0">
            {label}
          </span>
        </div>
        <div className="flex items-center gap-1">
          <button onClick={handleCopy} className="p-2 text-text-muted hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px] min-w-[44px] flex items-center justify-center" aria-label="Copy code">
            {copied ? <Check className="w-4 h-4 text-electric-blue" /> : <Copy className="w-4 h-4" />}
          </button>
          <button onClick={handleDownload} className="p-2 text-text-muted hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px] min-w-[44px] flex items-center justify-center" aria-label="Download code">
            <Download className="w-4 h-4" />
          </button>
          <button onClick={handleReset} className="p-2 text-text-muted hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px] min-w-[44px] flex items-center justify-center" aria-label="Reset code">
            <RotateCcw className="w-4 h-4" />
          </button>
          {isMobile && !fullscreen && (
            <button onClick={handleFullscreenToggle} className="p-2 text-text-muted hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px] min-w-[44px] flex items-center justify-center" aria-label="Open fullscreen editor">
              <Maximize2 className="w-4 h-4" />
            </button>
          )}
          {isMobile && fullscreen && (
            <button onClick={handleFullscreenToggle} className="p-2 text-text-muted hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px] min-w-[44px] flex items-center justify-center" aria-label="Exit fullscreen">
              <Minimize2 className="w-4 h-4" />
            </button>
          )}
          {!isMobile && (
            <button onClick={() => setExpanded((v) => !v)} className="p-2 text-text-muted hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px] min-w-[44px] flex items-center justify-center" aria-label="Toggle canvas">
              {expanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
          )}
        </div>
      </div>
      {expanded && (
        <div className={cn('p-3', fullscreen && 'h-[calc(100vh-80px)] flex flex-col')}>
          <div className="flex items-center gap-2 mb-2 flex-wrap">
            <button
              onClick={() => setMode('view')}
              className={cn('px-3 py-1.5 text-sm rounded-lg transition-colors min-h-[44px]', mode === 'view' ? 'bg-electric-blue text-white' : 'bg-core-card text-text-muted hover:text-text-primary')}
            >
              View
            </button>
            <button
              onClick={() => setMode('edit')}
              className={cn('px-3 py-1.5 text-sm rounded-lg transition-colors min-h-[44px]', mode === 'edit' ? 'bg-electric-blue text-white' : 'bg-core-card text-text-muted hover:text-text-primary')}
            >
              Edit
            </button>
          </div>
          {mode === 'view' ? (
            <div className={cn(
              'bg-core-bg border border-core-border rounded-lg overflow-x-auto',
              fullscreen ? 'flex-1 min-h-0' : 'max-h-[600px]'
            )}>
              <CodeHighlight language={language} code={edited} />
            </div>
          ) : (
            <div className={cn('flex-1 min-h-0 flex flex-col', fullscreen ? 'flex-1' : '')}>
<textarea
                 ref={textareaRef}
                 value={edited}
                 onChange={(e) => handleEditChange(e.target.value)}
                 onKeyDown={(e) => {
                  if (e.key === 'Tab') {
                    e.preventDefault();
                    const target = e.target as HTMLTextAreaElement;
                    const start = target.selectionStart;
                    const end = target.selectionEnd;
                    const newValue = edited.slice(0, start) + '    ' + edited.slice(end);
                    setEdited(newValue);
                    requestAnimationFrame(() => {
                      target.selectionStart = target.selectionEnd = start + 4;
                    });
                  }
                }}
                className={cn(
                  'w-full font-mono text-sm bg-core-bg text-text-primary',
                  'border border-core-border rounded-lg p-3 focus:outline-none focus:ring-1 focus:ring-electric-blue',
                  'resize-none scroll-touch',
                  fullscreen ? 'flex-1 min-h-0' : 'min-h-[200px] max-h-[600px] resize-y'
                )}
                spellCheck={false}
                style={{ fontSize: isMobile ? '14px' : '13px', lineHeight: '1.6' }}
                placeholder="// Edit code here... Press Tab for indentation"
              />
            </div>
          )}
          {message && <p className="mt-2 text-xs text-text-muted text-center">{message}</p>}
        </div>
      )}
    </>
  );

  if (!mounted) {
    return (
      <div className="w-full border border-core-border rounded-xl overflow-hidden bg-core-bgSecondary shadow-lg">
        <div className="p-4 bg-gray-900/50 text-gray-400 rounded-lg animate-pulse">
          Initializing Code Canvas...
        </div>
      </div>
    );
  }

  if (fullscreen) {
    return (
      <div className="fixed inset-0 z-50 bg-core-bgSecondary flex flex-col animate-slide-in-right">
        <div className="pt-safe pb-safe">
          {canvasContent}
        </div>
      </div>
    );
  }

  return (
    <div ref={containerRef} className="relative w-full border border-core-border rounded-xl overflow-hidden bg-core-bgSecondary shadow-lg">
      {canvasContent}
    </div>
  );
}