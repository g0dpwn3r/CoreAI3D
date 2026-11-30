'use client';

import { useEffect, useState } from 'react';
import { api } from '@/lib/api-client';
import { Plus, Search, Edit, Trash2, Check, Eye, Loader2, MoreVertical, Save, X, Shield, Database } from 'lucide-react';
import { cn } from '@/lib/utils';

interface KnowledgeEntry {
  id: string;
  topic: string;
  content: string;
  source_url: string | null;
  source_type: string;
  verified: number;
  retrieval_count: number;
  last_verified_at: string | null;
  metadata: Record<string, any>;
  created_at: string;
}

export function KnowledgeManager() {
  const [entries, setEntries] = useState<KnowledgeEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [searchQuery, setSearchQuery] = useState('');
  const [showVerifiedOnly, setShowVerifiedOnly] = useState(true);
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [editingEntry, setEditingEntry] = useState<KnowledgeEntry | null>(null);
  const [formData, setFormData] = useState({
    topic: '',
    content: '',
    source_url: '',
    source_type: 'manual',
    verified: false,
  });
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    loadEntries();
  }, [searchQuery, showVerifiedOnly]);

  const loadEntries = async () => {
    try {
      setLoading(true);
      const params = new URLSearchParams();
      if (searchQuery) params.set('q', searchQuery);
      params.set('verified', showVerifiedOnly.toString());
      params.set('limit', '50');
      
      const res = await api.get<{ entries: KnowledgeEntry[] }>(`/api/knowledge?${params}`);
      setEntries(res.entries);
    } catch (error) {
      console.error('Failed to load knowledge:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = async () => {
    if (!formData.topic.trim() || !formData.content.trim()) return;
    
    try {
      setSubmitting(true);
      if (editingEntry) {
        await api.put('/api/knowledge', {
          id: editingEntry.id,
          ...formData,
        });
      } else {
        await api.post('/api/knowledge', formData);
      }
      setShowCreateModal(false);
      setEditingEntry(null);
      resetForm();
      loadEntries();
    } catch (error) {
      console.error('Failed to save knowledge:', error);
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (id: string) => {
    if (!confirm('Delete this knowledge entry?')) return;
    // Note: No DELETE endpoint yet, would need to add
    console.log('Delete not yet implemented for knowledge');
  };

  const handleEdit = (entry: KnowledgeEntry) => {
    setEditingEntry(entry);
    setFormData({
      topic: entry.topic,
      content: entry.content,
      source_url: entry.source_url || '',
      source_type: entry.source_type,
      verified: entry.verified === 1,
    });
    setShowCreateModal(true);
  };

  const resetForm = () => {
    setFormData({
      topic: '',
      content: '',
      source_url: '',
      source_type: 'manual',
      verified: false,
    });
  };

  const openCreateModal = () => {
    setEditingEntry(null);
    resetForm();
    setShowCreateModal(true);
  };

  const toggleVerified = async (entry: KnowledgeEntry) => {
    try {
      await api.put('/api/knowledge', {
        id: entry.id,
        verified: !entry.verified,
      });
      loadEntries();
    } catch (error) {
      console.error('Failed to toggle verified:', error);
    }
  };

  const sourceTypeColors: Record<string, string> = {
    manual: 'bg-gray-500/20 text-gray-400',
    web_search: 'bg-blue-500/20 text-blue-400',
    documentation: 'bg-green-500/20 text-green-400',
    user_provided: 'bg-purple-500/20 text-purple-400',
    api: 'bg-orange-500/20 text-orange-400',
  };

  return (
    <>
    <div className="bg-core-card border border-core-border rounded-xl overflow-hidden">
      <div className="p-4 md:p-6 border-b border-core-border flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-lg md:text-xl font-bold text-text-primary">Knowledge Base</h2>
          <p className="text-sm text-text-muted mt-1">Manage verified knowledge for RAG-powered responses</p>
        </div>
        <button
          onClick={openCreateModal}
          className="flex items-center gap-2 px-4 py-2 bg-electric-blue text-core-bg font-medium rounded-lg hover:bg-electric-blue/90 transition-colors min-h-[44px]"
        >
          <Plus className="w-4 h-4" />
          Add Entry
        </button>
      </div>

      <div className="p-4 md:p-6 border-b border-core-border">
        <div className="flex flex-col sm:flex-row gap-4 items-center">
          <div className="relative flex-1">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-text-muted" />
            <input
              type="text"
              placeholder="Search knowledge base..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full pl-10 pr-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary placeholder-text-muted focus:outline-none focus:ring-2 focus:ring-electric-blue/50"
            />
          </div>
          <label className="flex items-center gap-2 text-sm text-text-secondary cursor-pointer">
            <input
              type="checkbox"
              checked={showVerifiedOnly}
              onChange={(e) => setShowVerifiedOnly(e.target.checked)}
              className="w-4 h-4 accent-electric-blue rounded border-core-border bg-core-bgSecondary"
            />
            <Shield className="w-4 h-4" />
            Verified only
          </label>
        </div>
      </div>

      <div className="max-h-[60vh] overflow-y-auto">
        {loading ? (
          <div className="flex items-center justify-center py-12">
            <Loader2 className="w-8 h-8 text-electric-blue animate-spin" />
          </div>
        ) : entries.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-12 text-center px-4">
            <Database className="w-12 h-12 text-text-muted mb-4" />
            <h3 className="text-text-secondary mb-2">No knowledge entries</h3>
            <p className="text-text-muted text-sm">Add verified knowledge to improve CoreAI3D's responses</p>
          </div>
        ) : (
          <ul className="divide-y divide-core-border">
            {entries.map((entry) => (
              <li key={entry.id} className="p-4 md:p-6 hover:bg-core-cardHover/50 transition-colors">
                <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4">
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 mb-2 flex-wrap">
                      <span className="text-sm font-medium text-text-primary">{entry.topic}</span>
                      <span className={cn(
                        'px-2 py-0.5 text-xs rounded-full font-medium',
                        sourceTypeColors[entry.source_type] || 'bg-gray-500/20 text-gray-400'
                      )}>
                        {entry.source_type.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase())}
                      </span>
                      {entry.verified ? (
                        <span className="flex items-center gap-1 px-2 py-0.5 text-xs rounded-full bg-green-500/20 text-green-400 font-medium">
                          <Check className="w-3 h-3" /> Verified
                        </span>
                      ) : (
                        <span className="px-2 py-0.5 text-xs rounded-full bg-yellow-500/20 text-yellow-400 font-medium">
                          Unverified
                        </span>
                      )}
                      <span className="text-xs text-text-muted">
                        Retrievals: {entry.retrieval_count}
                      </span>
                    </div>
                    <p className="text-text-primary whitespace-pre-wrap break-words line-clamp-3">{entry.content}</p>
                    {entry.source_url && (
                      <a 
                        href={entry.source_url} 
                        target="_blank" 
                        rel="noopener noreferrer"
                        className="text-xs text-electric-blue hover:underline mt-1 inline-flex items-center gap-1"
                      >
                        <Eye className="w-3 h-3" /> Source
                      </a>
                    )}
                    <p className="text-xs text-text-muted mt-1">
                      Created: {new Date(entry.created_at).toLocaleDateString()}
                      {entry.last_verified_at && (
                        <> • Verified: {new Date(entry.last_verified_at).toLocaleDateString()}</>
                      )}
                    </p>
                  </div>
                  <div className="flex items-center gap-2 sm:ml-4">
                    <button
                      onClick={() => toggleVerified(entry)}
                      className={cn(
                        'p-2 rounded-lg transition-colors min-h-[44px] min-w-[44px]',
                        entry.verified
                          ? 'text-green-400 bg-green-500/10 hover:bg-green-500/20'
                          : 'text-yellow-400 bg-yellow-500/10 hover:bg-yellow-500/20'
                      )}
                      title={entry.verified ? 'Mark unverified' : 'Mark verified'}
                    >
                      <Shield className="w-4 h-4" />
                    </button>
                    <button
                      onClick={() => handleEdit(entry)}
                      className="p-2 text-text-muted hover:text-electric-blue hover:bg-electric-blue/10 rounded-lg transition-colors min-h-[44px] min-w-[44px]"
                      title="Edit"
                    >
                      <Edit className="w-4 h-4" />
                    </button>
                    <button
                      onClick={() => handleDelete(entry.id)}
                      className="p-2 text-text-muted hover:text-red-400 hover:bg-red-400/10 rounded-lg transition-colors min-h-[44px] min-w-[44px]"
                      title="Delete"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>

    {/* Create/Edit Modal */}
    {showCreateModal && (
      <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/50">
        <div className="bg-core-card border border-core-border rounded-xl w-full max-w-2xl max-h-[90vh] overflow-y-auto animate-slide-up">
          <div className="p-4 md:p-6 border-b border-core-border flex items-center justify-between">
            <h3 className="text-lg font-bold text-text-primary">
              {editingEntry ? 'Edit Knowledge Entry' : 'Add Knowledge Entry'}
            </h3>
            <button
              onClick={() => { setShowCreateModal(false); setEditingEntry(null); resetForm(); }}
              className="p-2 text-text-muted hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px] min-w-[44px]"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
          <div className="p-4 md:p-6 space-y-4">
            <div>
              <label className="block text-sm font-medium text-text-secondary mb-1">Topic</label>
              <input
                type="text"
                placeholder="e.g., CoreAI3D Architecture, C++ Best Practices"
                value={formData.topic}
                onChange={(e) => setFormData({...formData, topic: e.target.value})}
                className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-text-secondary mb-1">Source Type</label>
              <select
                value={formData.source_type}
                onChange={(e) => setFormData({...formData, source_type: e.target.value})}
                className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50"
              >
                <option value="manual">Manual Entry</option>
                <option value="web_search">Web Search</option>
                <option value="documentation">Documentation</option>
                <option value="user_provided">User Provided</option>
                <option value="api">API</option>
              </select>
            </div>
            <div>
              <label className="block text-sm font-medium text-text-secondary mb-1">Source URL (optional)</label>
              <input
                type="url"
                placeholder="https://example.com/source"
                value={formData.source_url}
                onChange={(e) => setFormData({...formData, source_url: e.target.value})}
                className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-text-secondary mb-1">Content</label>
              <textarea
                placeholder="Knowledge content..."
                value={formData.content}
                onChange={(e) => setFormData({...formData, content: e.target.value})}
                rows={8}
                className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50 resize-y font-mono text-sm"
              />
            </div>
            <label className="flex items-center gap-2 text-sm text-text-secondary cursor-pointer">
              <input
                type="checkbox"
                checked={formData.verified}
                onChange={(e) => setFormData({...formData, verified: e.target.checked})}
                className="w-4 h-4 accent-electric-blue rounded border-core-border bg-core-bgSecondary"
              />
              <Shield className="w-4 h-4" />
              Mark as verified
            </label>
            <div className="flex justify-end gap-3 pt-4">
              <button
                onClick={() => { setShowCreateModal(false); setEditingEntry(null); resetForm(); }}
                className="px-4 py-2.5 text-text-secondary hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px]"
              >
                Cancel
              </button>
              <button
                onClick={handleSubmit}
                disabled={submitting}
                className="px-4 py-2.5 bg-electric-blue text-core-bg font-medium rounded-lg hover:bg-electric-blue/90 transition-colors min-h-[44px] disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {submitting ? 'Saving...' : (editingEntry ? 'Save Changes' : 'Add Entry')}
              </button>
            </div>
          </div>
        </div>
      </div>
    )}
    </>
  );
}