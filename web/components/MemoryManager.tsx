'use client';

import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import { api } from '@/lib/api-client';
import { Plus, Search, Trash2, Edit, Save, X, MoreVertical, Tag, Loader2, Filter, Brain } from 'lucide-react';
import { cn } from '@/lib/utils';

interface Memory {
  id: string;
  category: string;
  key_name: string | null;
  content: string;
  metadata: Record<string, any>;
  source_conversation_id: string | null;
  confidence: number;
  verified: number;
  created_at: string;
  updated_at: string;
}

const CATEGORIES = [
  'preference',
  'personal_context',
  'project',
  'technical_config',
  'troubleshooting',
  'decision',
  'solved_problem',
  'ongoing_task',
];

export function MemoryManager() {
  const [memories, setMemories] = useState<Memory[]>([]);
  const [loading, setLoading] = useState(true);
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedCategory, setSelectedCategory] = useState('');
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [editingMemory, setEditingMemory] = useState<Memory | null>(null);
  const [formData, setFormData] = useState({
    category: 'preference',
    key_name: '',
    content: '',
    confidence: 1.0,
  });
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    loadMemories();
  }, [searchQuery, selectedCategory]);

  const loadMemories = async () => {
    try {
      setLoading(true);
      const params = new URLSearchParams();
      if (searchQuery) params.set('q', searchQuery);
      if (selectedCategory) params.set('category', selectedCategory);
      params.set('limit', '100');
      
      const res = await api.get<{ memories: Memory[] }>(`/api/memory?${params}`);
      setMemories(res.memories);
    } catch (error) {
      console.error('Failed to load memories:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = async () => {
    if (!formData.category || !formData.content.trim()) return;
    
    try {
      setSubmitting(true);
      if (editingMemory) {
        await api.put(`/api/memory`, {
          id: editingMemory.id,
          ...formData,
        });
      } else {
        await api.post('/api/memory', formData);
      }
      setShowCreateModal(false);
      setEditingMemory(null);
      resetForm();
      loadMemories();
    } catch (error) {
      console.error('Failed to save memory:', error);
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (id: string) => {
    if (!confirm('Delete this memory?')) return;
    
    try {
      await api.delete(`/api/memory?id=${id}`);
      loadMemories();
    } catch (error) {
      console.error('Failed to delete memory:', error);
    }
  };

  const handleEdit = (memory: Memory) => {
    setEditingMemory(memory);
    setFormData({
      category: memory.category,
      key_name: memory.key_name || '',
      content: memory.content,
      confidence: memory.confidence,
    });
    setShowCreateModal(true);
  };

  const resetForm = () => {
    setFormData({
      category: 'preference',
      key_name: '',
      content: '',
      confidence: 1.0,
    });
  };

  const openCreateModal = () => {
    setEditingMemory(null);
    resetForm();
    setShowCreateModal(true);
  };

  const categoryColors: Record<string, string> = {
    preference: 'bg-blue-500/20 text-blue-400',
    personal_context: 'bg-green-500/20 text-green-400',
    project: 'bg-purple-500/20 text-purple-400',
    technical_config: 'bg-orange-500/20 text-orange-400',
    troubleshooting: 'bg-red-500/20 text-red-400',
    decision: 'bg-yellow-500/20 text-yellow-400',
    solved_problem: 'bg-teal-500/20 text-teal-400',
    ongoing_task: 'bg-pink-500/20 text-pink-400',
  };

  return (
    <>
    <div className="bg-core-card border border-core-border rounded-xl overflow-hidden">
      <div className="p-4 md:p-6 border-b border-core-border flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-lg md:text-xl font-bold text-text-primary">Conversation Memory</h2>
          <p className="text-sm text-text-muted mt-1">Manage persistent memories across conversations</p>
        </div>
        <button
          onClick={openCreateModal}
          className="flex items-center gap-2 px-4 py-2 bg-electric-blue text-core-bg font-medium rounded-lg hover:bg-electric-blue/90 transition-colors min-h-[44px]"
        >
          <Plus className="w-4 h-4" />
          Add Memory
        </button>
      </div>

      {/* Search and Filter */}
      <div className="p-4 md:p-6 border-b border-core-border">
        <div className="flex flex-col sm:flex-row gap-4">
          <div className="relative flex-1">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-text-muted" />
            <input
              type="text"
              placeholder="Search memories..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full pl-10 pr-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary placeholder-text-muted focus:outline-none focus:ring-2 focus:ring-electric-blue/50"
            />
          </div>
          <div className="relative">
            <Filter className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-text-muted" />
            <select
              value={selectedCategory}
              onChange={(e) => setSelectedCategory(e.target.value)}
              className="pl-10 pr-10 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50 appearance-none"
            >
              <option value="">All Categories</option>
              {CATEGORIES.map(cat => (
                <option key={cat} value={cat}>{cat.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase())}</option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Memories List */}
      <div className="max-h-[60vh] overflow-y-auto">
        {loading ? (
          <div className="flex items-center justify-center py-12">
            <Loader2 className="w-8 h-8 text-electric-blue animate-spin" />
          </div>
        ) : memories.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-12 text-center px-4">
            <Brain className="w-12 h-12 text-text-muted mb-4" />
            <h3 className="text-text-secondary mb-2">No memories yet</h3>
            <p className="text-text-muted text-sm">Add your first memory to help CoreAI3D remember important information</p>
          </div>
        ) : (
          <ul className="divide-y divide-core-border">
            {memories.map((memory) => (
              <li key={memory.id} className="p-4 md:p-6 hover:bg-core-cardHover/50 transition-colors">
                <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4">
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 mb-2">
                      <span className={cn(
                        'px-2 py-0.5 text-xs rounded-full font-medium',
                        categoryColors[memory.category] || 'bg-gray-500/20 text-gray-400'
                      )}>
                        {memory.category.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase())}
                      </span>
                      {memory.key_name && (
                        <span className="text-xs text-text-muted font-mono">{memory.key_name}</span>
                      )}
                      <span className="text-xs text-text-muted">
                        Confidence: {Math.round(memory.confidence * 100)}%
                      </span>
                      {memory.verified && (
                        <span className="px-2 py-0.5 text-xs rounded-full bg-green-500/20 text-green-400 font-medium">
                          Verified
                        </span>
                      )}
                    </div>
                    <p className="text-text-primary whitespace-pre-wrap break-words">{memory.content}</p>
                    {memory.source_conversation_id && (
                      <p className="text-xs text-text-muted mt-2">
                        From conversation: {memory.source_conversation_id.slice(0, 8)}...
                      </p>
                    )}
                    <p className="text-xs text-text-muted mt-1">
                      Created: {new Date(memory.created_at).toLocaleDateString()}
                      {memory.updated_at !== memory.created_at && (
                        <> • Updated: {new Date(memory.updated_at).toLocaleDateString()}</>
                      )}
                    </p>
                  </div>
                  <div className="flex items-center gap-2 sm:ml-4">
                    <button
                      onClick={() => handleEdit(memory)}
                      className="p-2 text-text-muted hover:text-electric-blue hover:bg-electric-blue/10 rounded-lg transition-colors min-h-[44px] min-w-[44px]"
                      title="Edit"
                    >
                      <Edit className="w-4 h-4" />
                    </button>
                    <button
                      onClick={() => handleDelete(memory.id)}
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
              {editingMemory ? 'Edit Memory' : 'Create Memory'}
            </h3>
            <button
              onClick={() => { setShowCreateModal(false); setEditingMemory(null); resetForm(); }}
              className="p-2 text-text-muted hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px] min-w-[44px]"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
          <div className="p-4 md:p-6 space-y-4">
            <div>
              <label className="block text-sm font-medium text-text-secondary mb-1">Category</label>
              <select
                value={formData.category}
                onChange={(e) => setFormData({...formData, category: e.target.value})}
                className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50"
              >
                {CATEGORIES.map(cat => (
                  <option key={cat} value={cat}>{cat.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase())}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-sm font-medium text-text-secondary mb-1">Key (optional)</label>
              <input
                type="text"
                placeholder="Short identifier for this memory"
                value={formData.key_name}
                onChange={(e) => setFormData({...formData, key_name: e.target.value})}
                className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-text-secondary mb-1">Content</label>
              <textarea
                placeholder="What should CoreAI3D remember?"
                value={formData.content}
                onChange={(e) => setFormData({...formData, content: e.target.value})}
                rows={6}
                className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50 resize-y font-mono text-sm"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-text-secondary mb-1">Confidence: {Math.round(formData.confidence * 100)}%</label>
              <input
                type="range"
                min="0"
                max="1"
                step="0.1"
                value={formData.confidence}
                onChange={(e) => setFormData({...formData, confidence: parseFloat(e.target.value)})}
                className="w-full h-2 bg-core-bgSecondary rounded-lg appearance-none accent-electric-blue"
              />
            </div>
            <div className="flex justify-end gap-3 pt-4">
              <button
                onClick={() => { setShowCreateModal(false); setEditingMemory(null); resetForm(); }}
                className="px-4 py-2.5 text-text-secondary hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px]"
              >
                Cancel
              </button>
              <button
                onClick={handleSubmit}
                disabled={submitting}
                className="px-4 py-2.5 bg-electric-blue text-core-bg font-medium rounded-lg hover:bg-electric-blue/90 transition-colors min-h-[44px] disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {submitting ? 'Saving...' : (editingMemory ? 'Save Changes' : 'Create Memory')}
              </button>
            </div>
          </div>
        </div>
      </div>
    )}
    </>
  );
}