'use client';

import { useEffect, useState } from 'react';
import { useAuth } from '@/lib/auth-context';
import { modelsApi } from '@/lib/api-client';
import { Loader2, Sparkles, Zap, Brain, Check, ArrowRight, ChevronDown, ChevronUp } from 'lucide-react';
import { cn } from '@/lib/utils';

interface Model {
  id: string;
  name: string;
  description: string;
  capabilities: string[];
  context_window: number;
  max_output: number;
  is_default: boolean;
}

export default function ModelsPage() {
  const { user, loading: authLoading } = useAuth();
  const [models, setModels] = useState<Model[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedModel, setSelectedModel] = useState<string>('coreai3d');
  const [expandedModel, setExpandedModel] = useState<string | null>(null);
  const [isMobile, setIsMobile] = useState(false);

  useEffect(() => {
    if (!authLoading && !user) return;
  }, [user, authLoading]);

  useEffect(() => {
    if (user) {
      loadModels();
    }
  }, [user]);

  useEffect(() => {
    const checkMobile = () => setIsMobile(window.innerWidth < 768);
    checkMobile();
    window.addEventListener('resize', checkMobile);
    return () => window.removeEventListener('resize', checkMobile);
  }, []);

  const loadModels = async () => {
    try {
      const data = await modelsApi.list();
      setModels(data.models);
      setSelectedModel(data.models.find((m: Model) => m.is_default)?.id || data.models[0]?.id);
    } catch (error) {
      console.error('Failed to load models:', error);
    } finally {
      setLoading(false);
    }
  };

  const getCapabilityIcon = (cap: string) => {
    switch (cap) {
      case 'reasoning': return <Brain className="w-4 h-4" />;
      case 'code': return <Zap className="w-4 h-4" />;
      default: return <Sparkles className="w-4 h-4" />;
    }
  };

  const getCapabilityBadgeBg = (cap: string) => {
    switch (cap) {
      case 'reasoning': return 'bg-electric-blue-light/20';
      case 'code': return 'bg-electric-blue/20';
      case 'multimodal': return 'bg-electric-blue/20';
      default: return 'bg-electric-blue/20';
    }
  };

  const getCapabilityColor = (cap: string) => {
    switch (cap) {
      case 'reasoning': return 'text-electric-blue-light';
      case 'code': return 'text-electric-blue';
      case 'multimodal': return 'text-electric-blue';
      default: return 'text-electric-blue';
    }
  };

  if (authLoading || loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-core-bg">
        <Loader2 className="w-8 h-8 text-electric-blue animate-spin" />
      </div>
    );
  }

  if (!user) return null;

  return (
    <div className="min-h-screen bg-core-bg pt-16 pb-12 px-4">
      <div className="max-w-6xl mx-auto">
        <div className="mb-8 md:mb-12">
          <h1 className="text-2xl md:text-3xl md:text-4xl font-bold text-text-primary mb-4">Available Models</h1>
          <p className="text-text-muted text-base md:text-lg">
            Choose the right model for your task. Each model has unique capabilities and trade-offs.
          </p>
        </div>

        <div className="grid gap-4 md:gap-6 md:grid-cols-2 lg:grid-cols-3">
          {models.map((model) => (
            <div
              key={model.id}
              className={cn(
                'relative bg-core-card border rounded-xl overflow-hidden transition-all',
                selectedModel === model.id
                  ? 'border-electric-blue/50 shadow-blue-glow'
                  : 'border-core-border hover:border-electric-blue/30'
              )}
            >
              {model.is_default && (
                <div className="absolute -top-3 left-4 z-10 px-3 py-1 bg-electric-blue text-white text-xs font-medium rounded-full">
                  Default
                </div>
              )}

              <div className="p-4 md:p-6">
                <div className="flex items-start justify-between mb-4">
                  <div className="min-w-0">
                    <h3 className="text-lg md:text-xl font-bold text-text-primary truncate pr-8">{model.name}</h3>
                    <p className="text-text-muted text-sm mt-1 line-clamp-2 md:line-clamp-none">{model.description}</p>
                  </div>
                  {selectedModel === model.id && (
                    <div className="w-6 h-6 bg-electric-blue rounded-full flex items-center justify-center flex-shrink-0">
                      <Check className="w-4 h-4 text-white" />
                    </div>
                  )}
                </div>

                {/* Capabilities */}
                <div className="flex flex-wrap gap-2 mb-4 md:mb-6">
                  {model.capabilities.map((cap) => (
                    <span
                      key={cap}
                      className={cn(
                        'flex items-center gap-1.5 px-2.5 py-1 text-xs rounded-full',
                        getCapabilityBadgeBg(cap),
                        getCapabilityColor(cap)
                      )}
                    >
                      {getCapabilityIcon(cap)}
                      <span className="capitalize">{cap.replace('-', ' ')}</span>
                    </span>
                  ))}
                </div>

                {/* Expandable details on mobile */}
                {isMobile ? (
                  <button
                    onClick={() => setExpandedModel(expandedModel === model.id ? null : model.id)}
                    className="w-full py-2 px-3 rounded-lg bg-core-bgSecondary border border-core-border text-sm font-medium text-text-secondary flex items-center justify-between hover:bg-core-cardHover transition-colors min-h-[44px]"
                  >
                    <span>Model Details</span>
                    {expandedModel === model.id ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                  </button>
                ) : null}

                {(!isMobile || expandedModel === model.id) && (
                  <div className={cn(
                    'space-y-2 md:space-y-3 mb-4 md:mb-6 pt-3 md:pt-4 border-t border-core-border',
                    isMobile && 'animate-slide-down'
                  )}>
                    <div className="flex justify-between text-sm md:text-base">
                      <span className="text-text-muted">Context Window</span>
                      <span className="font-medium text-text-primary">{model.context_window.toLocaleString()} tokens</span>
                    </div>
                    <div className="flex justify-between text-sm md:text-base">
                      <span className="text-text-muted">Max Output</span>
                      <span className="font-medium text-text-primary">{model.max_output.toLocaleString()} tokens</span>
                    </div>
                  </div>
                )}

                <button
                  onClick={() => setSelectedModel(model.id)}
                  className={cn(
                    'w-full py-3 px-4 rounded-lg font-medium transition-colors flex items-center justify-center gap-2 min-h-[48px]',
                    selectedModel === model.id
                      ? 'bg-electric-blue/10 text-electric-blue border border-electric-blue/30 cursor-default'
                      : 'bg-electric-blue text-white hover:bg-electric-blue/90'
                  )}
                  disabled={selectedModel === model.id}
                >
                  {selectedModel === model.id ? (
                    <>
                      <Check className="w-4 h-4" />
                      Selected
                    </>
                  ) : (
                    <>
                      Use this model
                      <ArrowRight className="w-4 h-4" />
                    </>
                  )}
                </button>
              </div>
            </div>
          ))}
        </div>

        {models.length === 0 && (
          <div className="text-center py-12">
            <Loader2 className="w-8 h-8 text-electric-blue animate-spin mx-auto mb-4" />
            <p className="text-text-muted">No models available</p>
          </div>
        )}
      </div>
    </div>
  );
}