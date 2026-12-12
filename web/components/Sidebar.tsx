'use client';

import { cn, formatDateTime } from '@/lib/utils';
import { 
  MessageSquare, 
  Plus, 
  X, 
  Trash2, 
  ChevronLeft,
  Settings,
  LayoutDashboard,
  BookOpen,
  CreditCard,
  Users,
  Key,
  LogOut,
  Globe,
  Menu,
  Search,
} from 'lucide-react';
import { useState, useEffect, useRef, useCallback } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';

interface Conversation {
  id: string;
  title: string;
  model: string;
  created_at: string;
  updated_at: string;
  last_message?: string;
  message_count?: number;
}

interface SidebarProps {
  conversations: Conversation[];
  currentConversationId: string | null;
  onSelectConversation: (id: string) => void;
  onNewConversation: () => void;
  onDeleteConversation: (id: string) => void;
  user?: { role: string } | null;
  collapsed?: boolean;
  onToggleCollapse?: () => void;
  mobileOpen?: boolean;
  onMobileClose?: () => void;
}

const NAV_ITEMS = [
  { href: '/chat', label: 'Chat', icon: MessageSquare },
  { href: '/globe', label: 'Globe', icon: Globe },
  { href: '/models', label: 'Models', icon: BookOpen },
  { href: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
] as const;

const ADMIN_NAV_ITEMS = [
  { href: '/dashboard?tab=users', label: 'Users', icon: Users },
  { href: '/dashboard?tab=beta-keys', label: 'Beta Keys', icon: Key },
] as const;

export function Sidebar({
  conversations,
  currentConversationId,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  user,
  collapsed = false,
  onToggleCollapse,
  mobileOpen = false,
  onMobileClose,
}: SidebarProps) {
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const pathname = usePathname();
  const sidebarRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);

  // Handle escape key to close mobile sidebar
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && mobileOpen) {
        onMobileClose?.();
      }
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [mobileOpen, onMobileClose]);

  // Focus search input on mobile open
  useEffect(() => {
    if (mobileOpen && searchInputRef.current) {
      setTimeout(() => searchInputRef.current?.focus(), 300);
    }
  }, [mobileOpen]);

  // Filter conversations
  const filteredConversations = conversations.filter(conv =>
    conv.title.toLowerCase().includes(searchQuery.toLowerCase())
  );

// Trap focus in mobile drawer
  const handleFocusTrap = useCallback((e: KeyboardEvent) => {
    if (!mobileOpen || e.key !== 'Tab') return;
    const focusableElements = sidebarRef.current?.querySelectorAll(
      'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
    );
    if (!focusableElements?.length) return;
    const firstElement = focusableElements[0] as HTMLElement;
    const lastElement = focusableElements[focusableElements.length - 1] as HTMLElement;
    if (e.shiftKey && document.activeElement === firstElement) {
      e.preventDefault();
      lastElement.focus();
    } else if (!e.shiftKey && document.activeElement === lastElement) {
      e.preventDefault();
      firstElement.focus();
    }
  }, [mobileOpen]);

  // Separate handler for React onKeyDown
  const handleFocusTrapReact = useCallback((e: React.KeyboardEvent<HTMLDivElement>) => {
    handleFocusTrap(e.nativeEvent);
  }, [handleFocusTrap]);

  useEffect(() => {
    if (mobileOpen) {
      document.addEventListener('keydown', handleFocusTrap);
    }
    return () => {
      document.removeEventListener('keydown', handleFocusTrap);
    };
  }, [mobileOpen, handleFocusTrap]);

  // Prevent body scroll when mobile sidebar is open
  useEffect(() => {
    if (mobileOpen) {
      document.body.style.overflow = 'hidden';
    }
    return () => {
      document.body.style.overflow = '';
    };
  }, [mobileOpen]);

  const isMobile = typeof window !== 'undefined' && window.innerWidth < 1024;

  return (
    <>
      {/* Mobile Overlay */}
      {isMobile && mobileOpen && (
        <div
          className="fixed inset-0 bg-black/50 z-40 transition-opacity duration-300 animate-fade-in"
          onClick={onMobileClose}
          aria-hidden="true"
        />
      )}

      {/* Sidebar / Mobile Drawer */}
      <aside
        ref={sidebarRef}
        className={cn(
          'fixed left-0 top-0 h-full bg-core-bgSecondary border-r border-core-border',
          'flex flex-col transition-all duration-300 z-50',
          isMobile
            ? 'w-full max-w-sm translate-x-[-100%] lg:translate-x-0'
            : collapsed
              ? 'w-16'
              : 'w-72',
          mobileOpen && isMobile && 'translate-x-0 animate-slide-in-right',
          !isMobile && 'lg:translate-x-0'
        )}
        onKeyDown={handleFocusTrapReact}
      >
        {/* Header */}
        <div className="flex items-center justify-between h-16 px-4 border-b border-core-border">
          <div className={cn('flex items-center gap-2', isMobile && 'flex-1')}>
            {!collapsed && !isMobile && (
              <Link href="/chat" className="flex items-center gap-2">
                <div className="w-8 h-8 bg-electric-blue rounded-lg flex items-center justify-center">
                  <span className="text-white font-bold text-lg">CA</span>
                </div>
                <span className="font-semibold text-xl text-text-primary">CoreAI3D</span>
              </Link>
            )}
            {isMobile && (
              <Link href="/chat" className="flex items-center gap-2">
                <div className="w-8 h-8 bg-electric-blue rounded-lg flex items-center justify-center">
                  <span className="text-white font-bold text-lg">CA</span>
                </div>
                <span className="font-semibold text-xl text-text-primary">CoreAI3D</span>
              </Link>
            )}
          </div>
          
          <div className="flex items-center gap-1">
            {/* Desktop collapse toggle */}
            {!isMobile && onToggleCollapse && (
              <button
                onClick={onToggleCollapse}
                className={cn(
                  'p-2 rounded-lg text-text-muted hover:text-text-primary hover:bg-core-cardHover transition-colors',
                  collapsed && 'ml-auto'
                )}
                aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              >
                {collapsed ? <ChevronLeft className="w-5 h-5 rotate-180" /> : <ChevronLeft className="w-5 h-5" />}
              </button>
            )}
            
            {/* Mobile close button */}
            {isMobile && onMobileClose && (
              <button
                onClick={onMobileClose}
                className="p-2 rounded-lg text-text-muted hover:text-text-primary hover:bg-core-cardHover transition-colors lg:hidden"
                aria-label="Close sidebar"
              >
                <X className="w-5 h-5" />
              </button>
            )}
          </div>
        </div>

        {/* Navigation & Conversations */}
        {!collapsed || isMobile ? (
          <nav className="flex-1 overflow-y-auto p-3 space-y-1 pt-safe pb-safe" role="navigation" aria-label="Main navigation">
            {/* New Chat Button */}
            <div className="mb-4">
              <button
                onClick={() => {
                  onNewConversation();
                  onMobileClose?.();
                }}
                className="w-full flex items-center justify-center gap-2 px-3 py-3 bg-electric-blue text-white rounded-lg hover:bg-electric-blue/90 transition-colors font-medium min-h-[48px] lg:py-2"
              >
                <Plus className="w-5 h-5" />
                <span className="hidden sm:inline">New Chat</span>
                <span className="sm:hidden">New</span>
              </button>
            </div>

            {/* Search Conversations */}
            {conversations.length > 0 && (
              <div className="relative mb-3">
                <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-text-muted" />
                <input
                  ref={searchInputRef}
                  type="search"
                  placeholder="Search conversations..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-full pl-10 pr-4 py-2.5 bg-core-card border border-core-border rounded-lg text-text-primary placeholder-text-muted focus:border-electric-blue focus:outline-none focus:ring-1 focus:ring-electric-blue min-h-[44px]"
                  aria-label="Search conversations"
                />
              </div>
            )}

            {/* Conversations List */}
            <div className="border-t border-core-border pt-3">
              <h3 className="px-3 text-xs font-semibold text-text-muted uppercase tracking-wider mb-2">
                Conversations
              </h3>
              {filteredConversations.length === 0 ? (
                <p className="px-3 py-4 text-center text-text-muted text-sm">
                  {searchQuery ? 'No conversations match your search.' : 'No conversations yet. Start a new chat!'}
                </p>
              ) : (
                <ul className="space-y-1" role="listbox">
                  {filteredConversations.map((conv) => (
                    <li key={conv.id} role="option" aria-selected={currentConversationId === conv.id}>
                      <button
                        onClick={() => {
                          onSelectConversation(conv.id);
                          onMobileClose?.();
                        }}
                        onMouseEnter={() => setHoveredId(conv.id)}
                        onMouseLeave={() => setHoveredId(null)}
                        className={cn(
                          'w-full px-3 py-2.5 rounded-lg text-left transition-colors',
                          'group flex items-start gap-2',
                          currentConversationId === conv.id
                            ? 'bg-electric-blue/10 border border-electric-blue/30'
                            : 'hover:bg-core-cardHover'
                        )}
                      >
                        <div className="flex-1 min-w-0">
                          <p className={cn(
                            'font-medium truncate',
                            currentConversationId === conv.id ? 'text-electric-blue' : 'text-text-primary'
                          )}>
                            {conv.title || 'Untitled'}
                          </p>
                          <div className="flex items-center gap-2 mt-1 text-xs text-text-muted">
                            <span className="truncate flex-1">{conv.last_message || 'No messages'}</span>
                          </div>
                          <div className="flex items-center gap-2 mt-1 text-xs text-text-muted">
                            <span>{formatDateTime(conv.updated_at)}</span>
                            <span className="px-1.5 py-0.5 bg-core-bg text-text-muted rounded">{conv.message_count || 0} msgs</span>
                          </div>
                        </div>
                        {(hoveredId === conv.id || isMobile) && currentConversationId !== conv.id && (
                          <button
                            onClick={(e) => { e.stopPropagation(); onDeleteConversation(conv.id); }}
                            className="p-2 text-text-muted hover:text-red-400 hover:bg-red-400/10 rounded transition-colors opacity-0 group-hover:opacity-100 lg:opacity-100 min-w-[44px] min-h-[44px]"
                            aria-label={`Delete "${conv.title}"`}
                          >
                            <Trash2 className="w-4 h-4" />
                          </button>
                        )}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </nav>
        ) : null}

        {/* Bottom Navigation - Desktop collapsed or Mobile */}
        <nav className={cn('p-3 space-y-1 border-t border-core-border', collapsed && 'items-center', isMobile && 'pt-2')}>
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = pathname === item.href || (item.href !== '/chat' && pathname.startsWith(item.href));
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={onMobileClose}
                className={cn(
                  'flex items-center gap-3 px-3 py-2.5 rounded-lg transition-colors',
                  'group',
                  isActive
                    ? 'bg-electric-blue/10 text-electric-blue border border-electric-blue/30'
                    : 'text-text-muted hover:text-text-primary hover:bg-core-cardHover',
                  'min-h-[44px]'
                )}
                title={collapsed && !isMobile ? item.label : undefined}
              >
                <Icon className="w-5 h-5 flex-shrink-0" />
                {!collapsed && <span className="font-medium">{item.label}</span>}
                {isMobile && <span className="font-medium">{item.label}</span>}
              </Link>
            );
          })}

          {user?.role === 'admin' && (
            <>
              <div className="border-t border-core-border my-2" />
              {ADMIN_NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const isActive = pathname.includes(item.href.split('=')[1] || '');
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    onClick={onMobileClose}
                    className={cn(
                      'flex items-center gap-3 px-3 py-2.5 rounded-lg transition-colors',
                      'group',
                      isActive
                        ? 'bg-electric-blue/10 text-electric-blue border border-electric-blue/30'
                        : 'text-text-muted hover:text-text-primary hover:bg-core-cardHover',
                      'min-h-[44px]'
                    )}
                    title={collapsed && !isMobile ? item.label : undefined}
                  >
                    <Icon className="w-5 h-5 flex-shrink-0" />
                    {!collapsed && <span className="font-medium">{item.label}</span>}
                    {isMobile && <span className="font-medium">{item.label}</span>}
                  </Link>
                );
              })}
            </>
          )}

          <div className="border-t border-core-border mt-2 pt-2" />
          <Link
            href="/login"
            onClick={onMobileClose}
            className={cn(
              'flex items-center gap-3 px-3 py-2.5 rounded-lg transition-colors',
              'group text-text-muted hover:text-red-400 hover:bg-red-400/10 min-h-[44px]'
            )}
            title={collapsed && !isMobile ? 'Logout' : undefined}
          >
            <LogOut className="w-5 h-5 flex-shrink-0" />
            {!collapsed && <span className="font-medium">Logout</span>}
            {isMobile && <span className="font-medium">Logout</span>}
          </Link>
        </nav>
      </aside>
    </>
  );
}