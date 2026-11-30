'use client';

import { MarkdownRenderer } from './MarkdownRenderer';
import { Copy, Check, ThumbsUp, ThumbsDown, MessageCircle, ShieldCheck, AlertTriangle } from 'lucide-react';
import { cn, formatDateTime } from '@/lib/utils';
import { useState } from 'react';

interface MessageBubbleProps {
  role: 'user' | 'assistant';
  content: string;
  messageId?: string;
  timestamp?: string;
  onCopy?: () => void;
  onFeedback?: (messageId: string, rating: string) => void;
  feedbackRating?: string | null;
  isStreaming?: boolean;
  children?: React.ReactNode;
}

export function MessageBubble({ role, content, messageId, timestamp, isStreaming, onCopy, onFeedback, feedbackRating, children }: MessageBubbleProps) {
  const [copied, setCopied] = useState(false);
  const isMobile = typeof window !== 'undefined' && window.innerWidth < 768;

  const handleCopy = async () => {
    await navigator.clipboard.writeText(content);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
    onCopy?.();
  };

  return (
    <div
      className={cn(
        'flex gap-3 animate-fade-in group',
        role === 'user' ? 'flex-row-reverse' : 'flex-row',
        'max-w-[90%] sm:max-w-[85%] lg:max-w-[75%]'
      )}
    >
      <div
        className={cn(
          'flex-1 min-w-0',
          role === 'user' ? 'text-right' : 'text-left'
        )}
      >
        <div
          className={cn(
            'inline-block px-4 py-3 rounded-2xl',
            role === 'user'
              ? 'bg-electric-blue text-white rounded-tr-sm rounded-bl-2xl'
              : 'bg-core-card border border-core-border rounded-tl-sm rounded-br-2xl'
          )}
        >
          {role === 'assistant' ? (
            <MarkdownRenderer content={content} />
          ) : (
            <div className="whitespace-pre-wrap text-base leading-relaxed">{content}</div>
          )}
          {isStreaming && (
            <span className="inline-block w-1.5 h-5 bg-electric-blue animate-pulse ml-1 align-bottom rounded-sm" />
          )}
          {children}
        </div>

        <div className="flex items-center gap-2 mt-1.5 opacity-0 group-hover:opacity-100 transition-opacity sm:opacity-100">
          {role === 'assistant' && (
            <>
              <button
                onClick={handleCopy}
                className="p-2 text-text-muted hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px] min-w-[44px] flex items-center justify-center"
                aria-label="Copy message"
              >
                {copied ? (
                  <Check className="w-4 h-4 text-electric-blue" />
                ) : (
                  <Copy className="w-4 h-4" />
                )}
              </button>
              {messageId && onFeedback && (
                <div className="flex items-center gap-1">
                  <button
                    onClick={() => onFeedback(messageId, 'helpful')}
                    disabled={feedbackRating === 'helpful'}
                    className={cn(
                      'p-2 rounded-lg transition-colors min-h-[44px] min-w-[44px] flex items-center justify-center',
                      feedbackRating === 'helpful'
                        ? 'text-green-400 bg-green-500/10'
                        : 'text-text-muted hover:text-green-400 hover:bg-green-500/10'
                    )}
                    aria-label="Mark as helpful"
                  >
                    <ThumbsUp className="w-4 h-4" />
                  </button>
                  <button
                    onClick={() => onFeedback(messageId, 'not_helpful')}
                    disabled={feedbackRating === 'not_helpful'}
                    className={cn(
                      'p-2 rounded-lg transition-colors min-h-[44px] min-w-[44px] flex items-center justify-center',
                      feedbackRating === 'not_helpful'
                        ? 'text-yellow-400 bg-yellow-500/10'
                        : 'text-text-muted hover:text-yellow-400 hover:bg-yellow-500/10'
                    )}
                    aria-label="Mark as not helpful"
                  >
                    <ThumbsDown className="w-4 h-4" />
                  </button>
                  <button
                    onClick={() => onFeedback(messageId, 'incorrect')}
                    disabled={feedbackRating === 'incorrect'}
                    className={cn(
                      'p-2 rounded-lg transition-colors min-h-[44px] min-w-[44px] flex items-center justify-center',
                      feedbackRating === 'incorrect'
                        ? 'text-red-400 bg-red-500/10'
                        : 'text-text-muted hover:text-red-400 hover:bg-red-500/10'
                    )}
                    aria-label="Mark as incorrect"
                  >
                    <AlertTriangle className="w-4 h-4" />
                  </button>
                </div>
              )}
            </>
          )}
          {timestamp && (
            <span className="text-xs text-text-muted whitespace-nowrap">
              {formatDateTime(timestamp)}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}