'use client';

import { useState, useRef, useEffect, useCallback } from 'react';
import { Send, Paperclip, Mic, Image, FileText, X, ThumbsUp, ThumbsDown, MessageCircle } from 'lucide-react';
import { MessageBubble } from './MessageBubble';
import { ThinkingIndicator } from './ThinkingIndicator';
import { ModelSelector } from './ModelSelector';
import { cn, generateId } from '@/lib/utils';
import { api, chatApi } from '@/lib/api-client';

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp?: string;
  isStreaming?: boolean;
}

interface ChatWindowProps {
  conversationId: string | null;
  model: string;
  onModelChange: (model: string) => void;
  onConversationChange: (id: string | null) => void;
  models: any[];
}

export function ChatWindow({ 
  conversationId, 
  model, 
  onModelChange, 
  onConversationChange,
  models 
}: ChatWindowProps) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [streamState, setStreamState] = useState<'idle' | 'thinking' | 'generating'>('idle');
  const [attachedFiles, setAttachedFiles] = useState<File[]>([]);
  const [textareaHeight, setTextareaHeight] = useState(52);
  const [feedbackState, setFeedbackState] = useState<Record<string, string>>({}); // messageId -> rating
  const [showFeedbackModal, setShowFeedbackModal] = useState<string | null>(null); // messageId
  const [feedbackComment, setFeedbackComment] = useState('');
  const [feedbackSubmitting, setFeedbackSubmitting] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);
  const scrollAreaRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = useCallback((behavior: ScrollBehavior = 'smooth') => {
    const container = scrollAreaRef.current;
    if (container) {
      container.scrollTo({ top: container.scrollHeight, behavior });
    } else {
      messagesEndRef.current?.scrollIntoView({ behavior });
    }
  }, []);

  useEffect(() => {
    scrollToBottom('smooth');
  }, [messages, scrollToBottom]);

  useEffect(() => {
    if (streamState === 'generating') {
      scrollToBottom('auto');
    }
  }, [streamState, scrollToBottom]);

  useEffect(() => {
    if (conversationId) {
      loadConversation(conversationId);
    } else {
      setMessages([]);
    }
  }, [conversationId]);

  const loadConversation = async (id: string) => {
    try {
      const data = await chatApi.getConversation(id);
      setMessages(data.messages.map((m: any) => ({
        id: m.id,
        role: m.role,
        content: m.content,
        timestamp: m.created_at,
      })));
    } catch (error) {
      console.error('Failed to load conversation:', error);
    }
  };

  const handleSend = async () => {
    if (!input.trim() && attachedFiles.length === 0) return;
    if (isLoading) return;

    const userMessage = input.trim();
    setInput('');
    setAttachedFiles([]);
    setTextareaHeight(52);
    if (textareaRef.current) {
      textareaRef.current.style.height = '52px';
    }
    setIsLoading(true);
    setStreamState('thinking');

    const tempId = generateId();
    setMessages(prev => [...prev, {
      id: tempId,
      role: 'user',
      content: userMessage,
      timestamp: new Date().toISOString(),
    }]);

    try {
      const fileContents = await Promise.all(
        attachedFiles.map(async (file) => {
          // Read images as base64 data URLs, text files as text
          if (file.type.startsWith('image/')) {
            const arrayBuffer = await file.arrayBuffer();
            const base64 = btoa(Array.from(new Uint8Array(arrayBuffer), (byte) => String.fromCharCode(byte)).join(''));
            const dataUrl = `data:${file.type};base64,${base64}`;
            return {
              name: file.name,
              type: file.type,
              content: dataUrl,
              isBase64: true,
            };
          } else {
            const text = await file.text();
            return {
              name: file.name,
              type: file.type,
              content: text,
              isBase64: false,
            };
          }
        })
      );

      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({
          message: userMessage,
          model,
          conversation_id: conversationId,
          files: fileContents,
        }),
      });

      if (!response.ok) throw new Error('Failed to send message');

      const reader = response.body?.getReader();
      if (!reader) throw new Error('No response body');

      let assistantContent = '';
      let assistantId = generateId();

      setMessages(prev => [...prev, {
        id: assistantId,
        role: 'assistant',
        content: '',
        timestamp: new Date().toISOString(),
        isStreaming: true,
      }]);

      const decoder = new TextDecoder();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        const lines = chunk.split('\n').filter(line => line.trim());

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const data = line.substring(6);
            try {
              const parsed = JSON.parse(data);
              
              if (parsed.type === 'thinking') {
                setStreamState('thinking');
                continue;
              }
              
              if (parsed.type === 'generating') {
                setStreamState('generating');
                continue;
              }
              
              if (parsed.type === 'token' && parsed.content) {
                if (streamState !== 'generating') {
                  setStreamState('generating');
                }
                assistantContent += parsed.content;
                setMessages(prev => prev.map(msg => 
                  msg.id === assistantId 
                    ? { ...msg, content: assistantContent, isStreaming: true }
                    : msg
                ));
              } else if (parsed.type === 'done') {
                setMessages(prev => prev.map(msg => 
                  msg.id === assistantId 
                    ? { ...msg, content: assistantContent, isStreaming: false }
                    : msg
                ));
                setStreamState('idle');
                if (parsed.conversation_id && !conversationId) {
                  onConversationChange(parsed.conversation_id);
                }
              } else if (parsed.type === 'error') {
                throw new Error(parsed.error);
              }
            } catch {
              assistantContent += data;
              setStreamState('generating');
              setMessages(prev => prev.map(msg => 
                msg.id === assistantId 
                  ? { ...msg, content: assistantContent, isStreaming: true }
                  : msg
              ));
            }
          }
        }
      }

      setMessages(prev => prev.map(msg =>
          msg.id === assistantId
            ? { ...msg, isStreaming: false }
            : msg
        ));
      setStreamState('idle');
      setIsLoading(false);
    } catch (error) {
      console.error('Chat error:', error);
      setMessages(prev => prev.filter(msg => msg.id !== tempId));
      setMessages(prev => [...prev, {
        id: generateId(),
        role: 'assistant',
        content: 'Sorry, I encountered an error. Please try again.',
        timestamp: new Date().toISOString(),
      }]);
      setStreamState('idle');
    } finally {
      setIsLoading(false);
    }
  };

  const handleFeedback = async (messageId: string, rating: string) => {
    if (feedbackSubmitting) return;
    try {
      setFeedbackSubmitting(true);
      await api.post('/api/feedback', {
        conversation_id: conversationId,
        message_id: messageId,
        rating,
      });
      setFeedbackState(prev => ({ ...prev, [messageId]: rating }));
    } catch (error) {
      console.error('Failed to submit feedback:', error);
    } finally {
      setFeedbackSubmitting(false);
    }
  };

  const handleFeedbackSubmit = async (messageId: string) => {
    if (!feedbackState[messageId]) return;
    if (feedbackSubmitting) return;
    try {
      setFeedbackSubmitting(true);
      await api.post('/api/feedback', {
        conversation_id: conversationId,
        message_id: messageId,
        rating: feedbackState[messageId],
        comment: feedbackComment.trim() || undefined,
      });
      setShowFeedbackModal(null);
      setFeedbackComment('');
    } catch (error) {
      console.error('Failed to submit feedback:', error);
    } finally {
      setFeedbackSubmitting(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleTextareaChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    const value = e.target.value;
    setInput(value);
    
    // Auto-resize textarea
    const textarea = e.target;
    textarea.style.height = '52px';
    const newHeight = Math.min(textarea.scrollHeight, 192);
    setTextareaHeight(newHeight);
    textarea.style.height = `${newHeight}px`;
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      const files = Array.from(e.target.files);
      if (files.length + attachedFiles.length > 5) {
        alert('Maximum 5 files allowed');
        return;
      }
      setAttachedFiles(prev => [...prev, ...files]);
    }
  };

  const removeFile = (index: number) => {
    setAttachedFiles(prev => prev.filter((_, i) => i !== index));
  };

  const isMobile = typeof window !== 'undefined' && window.innerWidth < 768;

  return (
    <div className="flex flex-col h-full bg-core-bg">
      {/* Header */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 h-16 sm:h-auto px-4 py-3 border-b border-core-border bg-core-bgSecondary sticky top-0 z-20">
        <div className="flex items-center gap-3 flex-1 min-w-0">
          <ModelSelector
            models={models}
            selectedModel={model}
            onSelect={onModelChange}
          />
          {conversationId && (
            <span className="text-sm text-text-muted truncate sm:hidden">Conversation: {conversationId.slice(0, 8)}...</span>
          )}
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <span className={cn(
            'px-2 py-1 rounded-full text-xs font-medium whitespace-nowrap',
            streamState === 'thinking' && 'bg-yellow-500/20 text-yellow-400',
            streamState === 'generating' && 'bg-electric-blue/20 text-electric-blue',
            streamState === 'idle' && 'bg-green-500/20 text-green-400'
          )}>
            {streamState === 'thinking' && 'Thinking'}
            {streamState === 'generating' && 'Generating'}
            {streamState === 'idle' && 'Ready'}
          </span>
        </div>
      </div>

      {/* Messages Area */}
      <div 
        ref={scrollAreaRef}
        className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-4 scroll-touch"
        role="log"
        aria-live="polite"
        aria-label="Chat messages"
      >
        {messages.length === 0 && !conversationId && (
          <div className="flex flex-col items-center justify-center h-full min-h-[300px] text-center px-4">
            <div className="w-16 h-16 bg-electric-blue/10 rounded-2xl flex items-center justify-center mb-6">
              <span className="text-3xl">🤖</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold text-text-primary mb-2">Welcome to CoreAI3D</h1>
            <p className="text-text-muted max-w-md mb-8 text-base sm:text-lg">
              Start a conversation by selecting a model and typing a message below.
            </p>
            <div className="flex flex-wrap gap-2 justify-center text-sm text-text-muted">
              <span className="px-3 py-1 bg-core-cardHover border border-core-border rounded-full">Try: "Explain calculus activation"</span>
              <span className="px-3 py-1 bg-core-cardHover border border-core-border rounded-full">Try: "Write a Python script"</span>
            </div>
          </div>
        )}

        {messages.map((message) => (
          <MessageBubble
            key={message.id}
            role={message.role}
            messageId={message.id}
            content={message.content}
            timestamp={message.timestamp}
            isStreaming={message.isStreaming}
            onFeedback={handleFeedback}
            feedbackRating={feedbackState[message.id] || null}
          >
            {message.isStreaming && (message.content ?? '') === '' && (
              <div className="mt-2">
                <ThinkingIndicator state={streamState as 'thinking' | 'generating'} detail={streamState === 'thinking' ? 'Reasoning' : 'Writing'} />
              </div>
            )}
          </MessageBubble>
        ))}
        <div ref={messagesEndRef} />
      </div>

      {/* Composer - Sticky at bottom */}
      <div className="border-t border-core-border bg-core-bgSecondary sticky bottom-0 z-10 pb-safe">
        {attachedFiles.length > 0 && (
          <div className="flex flex-wrap gap-2 p-3 border-b border-core-border">
            {attachedFiles.map((file, index) => (
              <span key={index} className="flex items-center gap-1 px-2 py-1 bg-core-card border border-core-border rounded-lg text-sm min-h-[36px]">
                <FileText className="w-4 h-4 text-electric-blue flex-shrink-0" />
                <span className="truncate max-w-[120px]">{file.name}</span>
                <button onClick={() => removeFile(index)} className="text-text-muted hover:text-red-400 p-1 min-w-[36px] min-h-[36px] flex items-center justify-center" aria-label={`Remove ${file.name}`}>
                  <X className="w-3 h-3" />
                </button>
              </span>
            ))}
          </div>
        )}

        <div className="p-3 sm:p-4 space-y-3">
          <div className="flex items-end gap-2 sm:gap-3">
            {/* Attachment buttons */}
            <div className="flex items-center gap-1 p-1 bg-core-card border border-core-border rounded-lg flex-shrink-0">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="p-2 text-text-muted hover:text-electric-blue cursor-pointer min-h-[44px] min-w-[44px] flex items-center justify-center"
                aria-label="Attach file"
              >
                <Paperclip className="w-5 h-5" />
              </button>
              <input
                ref={fileInputRef}
                type="file"
                multiple
                onChange={handleFileChange}
                className="hidden"
                accept=".txt,.md,.py,.js,.ts,.jsx,.tsx,.json,.pdf,.csv,.xml,.yaml,.yml,.cpp,.c,.h,.java,.go,.rs,.php,.rb,.sh,.sql"
              />
              <button
                type="button"
                onClick={() => imageInputRef.current?.click()}
                className="p-2 text-text-muted hover:text-electric-blue cursor-pointer min-h-[44px] min-w-[44px] flex items-center justify-center"
                aria-label="Attach image"
              >
                <Image className="w-5 h-5" />
              </button>
              <input
                ref={imageInputRef}
                type="file"
                multiple
                onChange={handleFileChange}
                className="hidden"
                accept="image/*"
              />
              <button
                type="button"
                className="p-2 text-text-muted hover:text-electric-blue cursor-pointer min-h-[44px] min-w-[44px] flex items-center justify-center"
                aria-label="Voice input"
              >
                <Mic className="w-5 h-5" />
              </button>
            </div>

            {/* Textarea */}
            <div className="flex-1 relative min-w-0">
              <textarea
                ref={textareaRef}
                value={input}
                onChange={handleTextareaChange}
                onKeyDown={handleKeyDown}
                placeholder="Message CoreAI3D..."
                className={cn(
                  'w-full px-4 py-3 pr-12 bg-core-card border border-core-border rounded-xl',
                  'text-text-primary placeholder-text-muted',
                  'focus:border-electric-blue focus:outline-none focus:ring-1 focus:ring-electric-blue',
                  'resize-none font-medium min-h-[52px] max-h-48 sm:max-h-64',
                  'scroll-touch'
                )}
                rows={1}
                disabled={isLoading}
                style={{ height: `${textareaHeight}px` }}
                aria-label="Message input"
              />
              <button
                onClick={handleSend}
                disabled={!input.trim() && attachedFiles.length === 0 || isLoading}
                className={cn(
                  'absolute right-2 bottom-2 p-2 rounded-lg transition-colors',
                  'flex items-center justify-center min-h-[44px] min-w-[44px]',
                  isLoading || (!input.trim() && attachedFiles.length === 0)
                    ? 'text-text-muted cursor-not-allowed'
                    : 'text-electric-blue hover:bg-electric-blue/10'
                )}
                aria-label="Send message"
              >
                <Send className="w-5 h-5" />
              </button>
            </div>
          </div>

          <p className="text-xs text-text-muted text-center">
            Press Enter to send, Shift+Enter for new line. CoreAI3D may make mistakes.
          </p>
        </div>
      </div>

      {/* Feedback Modal */}
      {showFeedbackModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/50">
          <div className="bg-core-card border border-core-border rounded-xl w-full max-w-md animate-slide-up">
            <div className="p-4 md:p-6 border-b border-core-border flex items-center justify-between">
              <h3 className="text-lg font-bold text-text-primary">Feedback Details</h3>
              <button
                onClick={() => { setShowFeedbackModal(null); setFeedbackComment(''); }}
                className="p-2 text-text-muted hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px] min-w-[44px]"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="p-4 md:p-6 space-y-4">
              <p className="text-text-secondary">Add an optional comment to help improve CoreAI3D</p>
              <textarea
                value={feedbackComment}
                onChange={(e) => setFeedbackComment(e.target.value)}
                placeholder="What could be better? (optional)"
                rows={4}
                className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50 resize-y"
              />
              <div className="flex justify-end gap-3">
                <button
                  onClick={() => { setShowFeedbackModal(null); setFeedbackComment(''); }}
                  className="px-4 py-2.5 text-text-secondary hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px]"
                >
                  Cancel
                </button>
                <button
                  onClick={() => handleFeedbackSubmit(showFeedbackModal)}
                  disabled={feedbackSubmitting}
                  className="px-4 py-2.5 bg-electric-blue text-core-bg font-medium rounded-lg hover:bg-electric-blue/90 transition-colors min-h-[44px] disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  {feedbackSubmitting ? 'Submitting...' : 'Submit Feedback'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}