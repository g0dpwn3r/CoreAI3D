'use client';

import { useState, useEffect } from 'react';
import { 
  User, 
  Mail, 
  Key, 
  Copy, 
  Check, 
  Loader2,
  Shield,
  Settings
} from 'lucide-react';
import { cn, formatDateTime } from '@/lib/utils';
import { api, userApi } from '@/lib/api-client';

interface ProfileCardProps {
  user: {
    id: string;
    email: string;
    role: string;
    name: string | null;
    avatar_url: string | null;
    api_key: string | null;
    created_at: string;
  } | null;
  stats: {
    conversations_count: number;
    messages_count: number;
  } | null;
  onUpdate: (user: any) => void;
}

export function ProfileCard({ user, stats, onUpdate }: ProfileCardProps) {
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState(user?.name || '');
  const [showApiKey, setShowApiKey] = useState(false);
  const [copied, setCopied] = useState(false);
  const [regenerating, setRegenerating] = useState(false);
  const [isMobile, setIsMobile] = useState(false);

  useEffect(() => {
    const checkMobile = () => setIsMobile(window.innerWidth < 768);
    checkMobile();
    window.addEventListener('resize', checkMobile);
    return () => window.removeEventListener('resize', checkMobile);
  }, []);

  const handleSave = async () => {
    try {
      const data = await userApi.updateProfile({ name });
      onUpdate(data.user);
      setEditing(false);
    } catch (error) {
      console.error('Failed to update profile:', error);
      alert('Failed to update profile');
    }
  };

  const handleCopyApiKey = async () => {
    if (user?.api_key) {
      await navigator.clipboard.writeText(user.api_key);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleRegenerateApiKey = async () => {
    if (!confirm('Regenerate API key? This will invalidate your current key.')) return;
    setRegenerating(true);
    try {
      const res = await fetch('/api/user/regenerate-api-key', {
        method: 'POST',
        credentials: 'include',
      });
      const data = await res.json();
      if (data.api_key) {
        onUpdate({ ...user, api_key: data.api_key });
      }
    } catch (error) {
      console.error('Failed to regenerate API key:', error);
      alert('Failed to regenerate API key');
    } finally {
      setRegenerating(false);
    }
  };

  const getInitials = (name: string | null, email: string) => {
    if (name) return name.split(' ').map(n => n[0]).join('').toUpperCase().slice(0, 2);
    return email.slice(0, 2).toUpperCase();
  };

  return (
    <div className="space-y-4 md:space-y-6">
      <div className="bg-core-card border border-core-border rounded-xl p-4 md:p-6">
        <div className="flex flex-col sm:flex-row items-start sm:items-center gap-4">
          <div className="w-14 h-14 md:w-16 md:h-16 bg-electric-blue/20 rounded-xl flex items-center justify-center flex-shrink-0">
            {user?.avatar_url ? (
              <img src={user.avatar_url} alt={user.name || user.email} className="w-14 h-14 md:w-16 md:h-16 rounded-xl" />
            ) : (
              <span className="text-xl md:text-2xl font-bold text-electric-blue">
                {getInitials(user?.name || null, user?.email || '')}
              </span>
            )}
          </div>
          <div className="flex-1 min-w-0 text-center sm:text-left">
            {editing ? (
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="px-3 py-2 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:border-electric-blue focus:outline-none focus:ring-1 focus:ring-electric-blue w-full text-base"
                autoFocus
              />
            ) : (
              <h2 className="text-lg md:text-xl font-bold text-text-primary">{user?.name || 'Unnamed User'}</h2>
            )}
            <p className="text-text-muted flex items-center gap-2 mt-1 justify-center sm:justify-start">
              <Mail className="w-4 h-4 md:w-5 md:h-5" />
              {user?.email}
            </p>
            <div className="flex flex-wrap items-center gap-2 md:gap-4 mt-2 justify-center sm:justify-start">
              <span className={cn(
                'px-2 py-1 text-xs md:text-sm rounded-full',
                user?.role === 'admin'
                  ? 'bg-purple-500/20 text-purple-400'
                  : 'bg-electric-blue/20 text-electric-blue'
              )}>
                {user?.role}
              </span>
              <span className="text-sm text-text-muted">
                Member since {formatDateTime(user?.created_at || '')}
              </span>
            </div>
          </div>
          {editing ? (
            <div className="flex gap-2 w-full sm:w-auto">
              <button onClick={handleSave} className="flex-1 sm:flex-none px-4 py-2 bg-electric-blue text-white rounded-lg hover:bg-electric-blue/90 transition-colors min-h-[44px]">
                Save
              </button>
              <button onClick={() => { setName(user?.name || ''); setEditing(false); }} className="flex-1 sm:flex-none px-4 py-2 bg-core-cardHover text-text-primary rounded-lg hover:bg-core-border transition-colors min-h-[44px]">
                Cancel
              </button>
            </div>
          ) : (
            <button onClick={() => setEditing(true)} className="w-full sm:w-auto px-4 py-2 bg-core-cardHover text-text-primary rounded-lg hover:bg-core-border transition-colors flex items-center gap-2 justify-center min-h-[44px]">
              <Settings className="w-4 h-4 md:w-5 md:h-5" />
              Edit
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 md:gap-4">
        <div className="bg-core-card border border-core-border rounded-xl p-4">
          <p className="text-text-muted text-sm">Conversations</p>
          <p className="text-xl md:text-2xl font-bold text-text-primary">{stats?.conversations_count || 0}</p>
        </div>
        <div className="bg-core-card border border-core-border rounded-xl p-4">
          <p className="text-text-muted text-sm">Messages</p>
          <p className="text-xl md:text-2xl font-bold text-text-primary">{stats?.messages_count || 0}</p>
        </div>
        <div className="bg-core-card border border-core-border rounded-xl p-4">
          <p className="text-text-muted text-sm">API Requests</p>
          <p className="text-xl md:text-2xl font-bold text-text-primary">—</p>
        </div>
      </div>

      <div className="bg-core-card border border-core-border rounded-xl p-4 md:p-6">
        <h3 className="text-base md:text-lg font-bold text-text-primary mb-4 flex items-center gap-2">
          <Key className="w-4 h-4 md:w-5 md:h-5 text-electric-blue" />
          API Key
        </h3>
        <div className="space-y-3 md:space-y-4">
          <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
            <div className="flex items-center gap-3 w-full sm:w-auto">
              <div className="w-10 h-10 bg-electric-blue/10 rounded-lg flex items-center justify-center flex-shrink-0">
                <Key className="w-5 h-5 text-electric-blue" />
              </div>
              <div className="min-w-0">
                <p className="font-medium text-text-primary">CoreAI3D API Key</p>
                <p className="text-sm text-text-muted">Used for programmatic access</p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2 w-full sm:w-auto justify-end">
              <button
                onClick={handleCopyApiKey}
                className={cn(
                  'px-3 py-2 rounded-lg transition-colors flex items-center gap-2 min-h-[44px]',
                  copied ? 'bg-green-500/20 text-green-400' : 'text-text-muted hover:text-text-primary hover:bg-core-cardHover'
                )}
              >
                {copied ? <Check className="w-4 h-4" /> : <Copy className="w-4 h-4" />}
                <span className="hidden sm:inline">{copied ? 'Copied!' : 'Copy'}</span>
              </button>
              <button
                onClick={() => setShowApiKey(!showApiKey)}
                className="p-2 rounded-lg text-text-muted hover:text-text-primary hover:bg-core-cardHover transition-colors min-h-[44px] min-w-[44px] flex items-center justify-center"
                aria-label={showApiKey ? 'Hide API key' : 'Show API key'}
              >
                <Shield className="w-4 h-4 md:w-5 md:h-5" />
              </button>
              <button
                onClick={handleRegenerateApiKey}
                disabled={regenerating}
                className="px-3 py-2 text-sm bg-core-cardHover border border-core-border text-text-muted hover:text-red-400 hover:border-red-500/50 rounded-lg transition-colors disabled:opacity-50 min-h-[44px]"
              >
                {regenerating ? <Loader2 className="w-4 h-4 animate-spin" /> : 'Regenerate'}
              </button>
            </div>
          </div>
          <div className={cn(
            'font-mono text-sm md:text-base bg-core-bgSecondary border border-core-border rounded-lg p-3 md:p-4',
            'break-all overflow-x-auto'
          )}>
            {showApiKey && user?.api_key ? user.api_key : '••••••••••••••••••••••••••••••••'}
          </div>
          <p className="text-xs text-text-muted mt-2">
            Keep your API key secret. Anyone with this key can make requests on your behalf.
          </p>
        </div>
      </div>
    </div>
  );
}