'use client';

import { cn } from '@/lib/utils';
import { ChevronDown, Sparkles, Zap, Brain } from 'lucide-react';
import { useState, useRef, useEffect, useCallback } from 'react';
import { createPortal } from 'react-dom';

interface Model {
  id: string;
  name: string;
  description: string;
  capabilities: string[];
  context_window: number;
  max_output: number;
  is_default: boolean;
  provider?: string;
}

interface ModelSelectorProps {
  models: Model[];
  selectedModel: string;
  onSelect: (modelId: string) => void;
  className?: string;
}

export function ModelSelector({ models, selectedModel, onSelect, className }: ModelSelectorProps) {
  const [open, setOpen] = useState(false);
  const [search, setSearch] = useState('');
  const dropdownRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const isMobile = typeof window !== 'undefined' && window.innerWidth < 768;

  useEffect(() => {
    function handleClickOutside(event: MouseEvent) {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target as Node) &&
          buttonRef.current && !buttonRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  // Close on escape
  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false);
        buttonRef.current?.focus();
      }
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [open]);

  const selected = models.find(m => m.id === selectedModel) || models[0];
  const filteredModels = models.filter(m => 
    m.name.toLowerCase().includes(search.toLowerCase()) ||
    (m.description?.toLowerCase().includes(search.toLowerCase()) ?? false)
  );

  const getCapabilityIcon = (cap: string) => {
    switch (cap) {
      case 'reasoning': return <Brain className="w-3 h-3" />;
      case 'code': return <Zap className="w-3 h-3" />;
      default: return <Sparkles className="w-3 h-3" />;
    }
  };

  const positionDropdown = useCallback(() => {
    if (!buttonRef.current) return { top: 0, left: 0, width: 0 };
    const rect = buttonRef.current.getBoundingClientRect();
    return {
      top: rect.bottom + window.scrollY,
      left: rect.left + window.scrollX,
      width: isMobile ? Math.max(rect.width, 320) : 288,
    };
  }, [isMobile]);

  const [dropdownPosition, setDropdownPosition] = useState({ top: 0, left: 0, width: 0 });

  const handleOpen = useCallback(() => {
    setOpen(true);
    requestAnimationFrame(() => {
      setDropdownPosition(positionDropdown());
    });
  }, [positionDropdown]);

  // Reposition on resize/scroll
  useEffect(() => {
    if (!open) return;
    const handleResize = () => {
      if (buttonRef.current) {
        setDropdownPosition(positionDropdown());
      }
    };
    window.addEventListener('resize', handleResize);
    window.addEventListener('scroll', handleResize, true);
    return () => {
      window.removeEventListener('resize', handleResize);
      window.removeEventListener('scroll', handleResize, true);
    };
  }, [open, positionDropdown]);

  const renderDropdown = () => (
    <div
      ref={dropdownRef}
      className={cn(
        'fixed bg-core-card border border-core-border rounded-xl shadow-blue-glow overflow-hidden z-50 animate-slide-up',
        isMobile ? 'w-full' : 'w-[288px]'
      )}
      style={{
        top: `${dropdownPosition.top}px`,
        left: `${dropdownPosition.left}px`,
        width: `${dropdownPosition.width}px`,
        maxHeight: '320px',
      }}
      role="listbox"
    >
      <div className="p-2 border-b border-core-border">
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search models..."
          className="w-full px-3 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary placeholder-text-muted focus:border-electric-blue focus:outline-none focus:ring-1 focus:ring-electric-blue min-h-[44px]"
          autoFocus
        />
      </div>
      <div className="max-h-60 sm:max-h-80 overflow-y-auto scroll-touch">
        {filteredModels.map((model) => (
          <button
            key={model.id}
            onClick={() => { onSelect(model.id); setOpen(false); }}
            className={cn(
              'w-full px-3 py-3 text-left hover:bg-core-cardHover transition-colors',
              'flex flex-col gap-1',
              selectedModel === model.id && 'bg-electric-blue/10 border-l-2 border-electric-blue',
              'min-h-[44px]'
            )}
            role="option"
            aria-selected={selectedModel === model.id}
          >
            <div className="flex items-center gap-2 flex-wrap">
              <span className="font-medium text-text-primary truncate">{model.name}</span>
              {model.is_default && (
                <span className="px-1.5 py-0.5 text-xs bg-electric-blue/20 text-electric-blue rounded-full flex-shrink-0">
                  Default
                </span>
              )}
              {model.provider === 'freellm' && (
                <span className="px-1.5 py-0.5 text-xs bg-green-900/30 text-green-400 border border-green-900/50 rounded-full flex-shrink-0">
                  FreeLLM
                </span>
              )}
            </div>
            <p className="text-xs text-text-muted line-clamp-1">{model.description}</p>
            <div className="flex flex-wrap gap-1 mt-1">
              {model.capabilities.slice(0, 4).map((cap) => (
                <span key={cap} className="flex items-center gap-1 px-2 py-0.5 text-xs bg-core-bgSecondary text-text-muted rounded-full">
                  {getCapabilityIcon(cap)}
                  <span className="capitalize">{cap}</span>
                </span>
              ))}
              {model.capabilities.length > 4 && (
                <span className="px-2 py-0.5 text-xs text-text-muted">+{model.capabilities.length - 4} more</span>
              )}
            </div>
            <div className="flex flex-wrap gap-4 mt-2 text-xs text-text-muted">
              <span>Context: {model.context_window?.toLocaleString?.() ?? '—'}</span>
              <span>Max output: {(model.max_output ?? model.context_window ?? '—').toLocaleString?.() ?? '—'}</span>
            </div>
          </button>
        ))}
        {filteredModels.length === 0 && (
          <div className="px-3 py-4 text-center text-text-muted text-sm">No models match your search</div>
        )}
      </div>
    </div>
  );

  return (
    <div className={cn('relative', className)}>
      <button
        ref={buttonRef}
        onClick={handleOpen}
        className={cn(
          'flex items-center gap-2 px-3 py-2.5 bg-core-cardHover border border-core-border rounded-lg',
          'hover:border-electric-blue/50 transition-colors',
          'text-sm font-medium text-text-primary',
          'min-h-[44px] min-w-[44px]',
          isMobile && 'w-full sm:w-auto'
        )}
        aria-haspopup="listbox"
        aria-expanded={open}
      >
        <span className="flex items-center gap-1 text-electric-blue">
          {selected.is_default && <Sparkles className="w-4 h-4" />}
        </span>
        <span className={cn('truncate', isMobile ? 'flex-1' : 'max-w-[150px]')}>{selected.name}</span>
        <ChevronDown className={cn('w-4 h-4 text-text-muted transition-transform flex-shrink-0', open && 'rotate-180')} />
      </button>

      {open && typeof document !== 'undefined' && createPortal(renderDropdown(), document.body)}
    </div>
  );
}
