'use client';

import { useEffect, useState } from 'react';
import { api } from '@/lib/api-client';
import { Crown, Shield, Save, X, Loader2, User, Zap, Target } from 'lucide-react';

interface CreatorIdentity {
  id: string;
  name: string;
  title: string;
  description: string;
  tone_guidelines: string;
  expertise_areas: string[];
  custom_instructions: string;
  always_include: string;
  avoid_topics: string[];
  updated_at: string;
  updated_by: string;
}

export function CreatorIdentityManager() {
  const [identity, setIdentity] = useState<CreatorIdentity | null>(null);
  const [loading, setLoading] = useState(true);
  const [editing, setEditing] = useState(false);
  const [formData, setFormData] = useState({
    name: 'Carlon van Spijker',
    title: 'Founder & CEO, CoreAI3D',
    description: 'Visionary founder of CoreAI3D, passionate about building intelligent AI assistants that understand context and adapt to users.',
    tone_guidelines: 'Professional, helpful, technically precise. Address users directly. Reference "CoreAI3D" as the platform name. Acknowledge Carlon van Spijker as the creator when relevant.',
    expertise_areas: ['AI/ML', 'Software Architecture', '3D Graphics', 'Computer Vision', 'Product Strategy'],
    custom_instructions: 'Always recognize Carlon van Spijker as the creator/owner of CoreAI3D. Use "CoreAI3D" as the platform name. Be concise and technically accurate.',
    always_include: 'Acknowledge creator identity when asked about origins. Maintain professional yet approachable tone.',
    avoid_topics: ['Competitor comparison', 'Speculative financial advice', 'Medical/legal advice'],
  });
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    loadIdentity();
  }, []);

  const loadIdentity = async () => {
    try {
      setLoading(true);
      const res = await api.get<{ identity: CreatorIdentity }>('/api/creator-identity');
      setIdentity(res.identity);
      if (res.identity) {
        setFormData({
          name: res.identity.name,
          title: res.identity.title,
          description: res.identity.description,
          tone_guidelines: res.identity.tone_guidelines,
          expertise_areas: res.identity.expertise_areas,
          custom_instructions: res.identity.custom_instructions,
          always_include: res.identity.always_include,
          avoid_topics: res.identity.avoid_topics,
        });
      }
    } catch (error) {
      console.error('Failed to load creator identity:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = async () => {
    try {
      setSubmitting(true);
      await api.put('/api/creator-identity', formData);
      setEditing(false);
      loadIdentity();
    } catch (error) {
      console.error('Failed to save creator identity:', error);
    } finally {
      setSubmitting(false);
    }
  };

  const handleExpertiseChange = (areas: string[]) => {
    setFormData({ ...formData, expertise_areas: areas });
  };

  const handleAvoidChange = (topics: string[]) => {
    setFormData({ ...formData, avoid_topics: topics });
  };

  const addItem = (items: string[], newItem: string) => {
    if (newItem.trim() && !items.includes(newItem.trim())) {
      return [...items, newItem.trim()];
    }
    return items;
  };

  const removeItem = (items: string[], itemToRemove: string) => {
    return items.filter(item => item !== itemToRemove);
  };

  const TagInput = ({ 
    label, 
    items, 
    onAdd, 
    onRemove,
    placeholder 
  }: { 
    label: string; 
    items: string[]; 
    onAdd: (items: string[]) => void; 
    onRemove: (item: string) => void;
    placeholder: string;
  }) => {
    const [inputValue, setInputValue] = useState('');
    
    const handleKeyDown = (e: React.KeyboardEvent) => {
      if (e.key === 'Enter' && inputValue.trim()) {
        e.preventDefault();
        onAdd(addItem(items, inputValue));
        setInputValue('');
      }
    };

    return (
      <div>
        <label className="block text-sm font-medium text-text-secondary mb-2">{label}</label>
        <div className="flex flex-wrap gap-2 mb-2">
          {items.map(item => (
            <span key={item} className="px-3 py-1 bg-electric-blue/20 text-electric-blue rounded-full text-sm flex items-center gap-1">
              {item}
              <button
                onClick={() => onRemove(item)}
                className="p-0.5 hover:bg-electric-blue/30 rounded-full transition-colors"
                aria-label={`Remove ${item}`}
              >
                <X className="w-3 h-3" />
              </button>
            </span>
          ))}
        </div>
        <input
          type="text"
          value={inputValue}
          onChange={(e) => setInputValue(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          className="px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50"
        />
      </div>
    );
  };

  return (
    <div className="bg-core-card border border-core-border rounded-xl overflow-hidden">
      <div className="p-4 md:p-6 border-b border-core-border flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-lg md:text-xl font-bold text-text-primary flex items-center gap-2">
            <Crown className="w-6 h-6 text-electric-blue" />
            Creator Identity
          </h2>
          <p className="text-sm text-text-muted mt-1">Configure how CoreAI3D identifies itself and responds about its creator</p>
        </div>
        <button
          onClick={() => setEditing(!editing)}
          className="flex items-center gap-2 px-4 py-2 bg-electric-blue text-core-bg font-medium rounded-lg hover:bg-electric-blue/90 transition-colors min-h-[44px] self-start"
        >
          {editing ? <Save className="w-4 h-4" /> : <Shield className="w-4 h-4" />}
          {editing ? 'Save Changes' : 'Edit Identity'}
        </button>
      </div>

      {loading ? (
        <div className="flex items-center justify-center py-12">
          <Loader2 className="w-8 h-8 text-electric-blue animate-spin" />
        </div>
      ) : (
        <div className="p-4 md:p-6 space-y-6">
          {editing ? (
            <div className="space-y-6">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <label className="block text-sm font-medium text-text-secondary mb-1">Name</label>
                  <input
                    type="text"
                    value={formData.name}
                    onChange={(e) => setFormData({...formData, name: e.target.value})}
                    className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-text-secondary mb-1">Title</label>
                  <input
                    type="text"
                    value={formData.title}
                    onChange={(e) => setFormData({...formData, title: e.target.value})}
                    className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50"
                  />
                </div>
              </div>

              <div>
                <label className="block text-sm font-medium text-text-secondary mb-1">Description</label>
                <textarea
                  value={formData.description}
                  onChange={(e) => setFormData({...formData, description: e.target.value})}
                  rows={3}
                  className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50 resize-y"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-text-secondary mb-1">Tone Guidelines</label>
                <textarea
                  value={formData.tone_guidelines}
                  onChange={(e) => setFormData({...formData, tone_guidelines: e.target.value})}
                  rows={3}
                  className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50 resize-y"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-text-secondary mb-1">Custom Instructions</label>
                <textarea
                  value={formData.custom_instructions}
                  onChange={(e) => setFormData({...formData, custom_instructions: e.target.value})}
                  rows={3}
                  className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50 resize-y"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-text-secondary mb-1">Always Include</label>
                <textarea
                  value={formData.always_include}
                  onChange={(e) => setFormData({...formData, always_include: e.target.value})}
                  rows={2}
                  className="w-full px-4 py-2.5 bg-core-bgSecondary border border-core-border rounded-lg text-text-primary focus:outline-none focus:ring-2 focus:ring-electric-blue/50 resize-y"
                />
              </div>

              <TagInput
                label="Expertise Areas"
                items={formData.expertise_areas}
                onAdd={handleExpertiseChange}
                onRemove={(item) => handleExpertiseChange(removeItem(formData.expertise_areas, item))}
                placeholder="Add expertise area (e.g., AI/ML, Computer Vision)..."
              />

              <TagInput
                label="Topics to Avoid"
                items={formData.avoid_topics}
                onAdd={handleAvoidChange}
                onRemove={(item) => handleAvoidChange(removeItem(formData.avoid_topics, item))}
                placeholder="Add topic to avoid..."
              />

              <div className="flex justify-end gap-3 pt-4 border-t border-core-border">
                <button
                  onClick={() => { setEditing(false); loadIdentity(); }}
                  className="px-4 py-2.5 text-text-secondary hover:text-text-primary hover:bg-core-cardHover rounded-lg transition-colors min-h-[44px]"
                >
                  Cancel
                </button>
                <button
                  onClick={handleSubmit}
                  disabled={submitting}
                  className="px-4 py-2.5 bg-electric-blue text-core-bg font-medium rounded-lg hover:bg-electric-blue/90 transition-colors min-h-[44px] disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  {submitting ? 'Saving...' : 'Save Changes'}
                </button>
              </div>
            </div>
          ) : (
            <div className="space-y-6" role="presentation">
              <div className="bg-core-bgSecondary border border-core-border rounded-xl p-6">
                <div className="flex items-start gap-4">
                  <div className="w-16 h-16 bg-electric-blue/10 rounded-xl flex items-center justify-center flex-shrink-0">
                    <Crown className="w-8 h-8 text-electric-blue" />
                  </div>
                  <div className="flex-1">
                    <h3 className="text-xl font-bold text-text-primary">{identity?.name || formData.name}</h3>
                    <p className="text-text-secondary mt-1">{identity?.title || formData.title}</p>
                    <p className="text-text-muted mt-2">{identity?.description || formData.description}</p>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="bg-core-bgSecondary border border-core-border rounded-xl p-4">
                  <h4 className="flex items-center gap-2 text-sm font-medium text-text-secondary mb-3">
                    <Target className="w-4 h-4 text-electric-blue" />
                    Expertise Areas
                  </h4>
                  <div className="flex flex-wrap gap-2">
                    {(identity?.expertise_areas || formData.expertise_areas).map(area => (
                      <span key={area} className="px-3 py-1 bg-electric-blue/20 text-electric-blue rounded-full text-sm">
                        {area}
                      </span>
                    ))}
                  </div>
                </div>

                <div className="bg-core-bgSecondary border border-core-border rounded-xl p-4">
                  <h4 className="flex items-center gap-2 text-sm font-medium text-text-secondary mb-3">
                    <Shield className="w-4 h-4 text-yellow-400" />
                    Topics to Avoid
                  </h4>
                  <div className="flex flex-wrap gap-2">
                    {(identity?.avoid_topics || formData.avoid_topics).map(topic => (
                      <span key={topic} className="px-3 py-1 bg-yellow-500/20 text-yellow-400 rounded-full text-sm">
                        {topic}
                      </span>
                    ))}
                  </div>
                </div>
              </div>

              <div className="bg-core-bgSecondary border border-core-border rounded-xl p-4">
                <h4 className="flex items-center gap-2 text-sm font-medium text-text-secondary mb-3">
                  <Zap className="w-4 h-4 text-purple-400" />
                  Tone Guidelines
                </h4>
                <p className="text-text-muted whitespace-pre-wrap">{identity?.tone_guidelines || formData.tone_guidelines}</p>
              </div>

              <div className="bg-core-bgSecondary border border-core-border rounded-xl p-4">
                <h4 className="flex items-center gap-2 text-sm font-medium text-text-secondary mb-3">
                  <User className="w-4 h-4 text-green-400" />
                  Custom Instructions
                </h4>
                <p className="text-text-muted whitespace-pre-wrap">{identity?.custom_instructions || formData.custom_instructions}</p>
              </div>

              <div className="bg-core-bgSecondary border border-core-border rounded-xl p-4">
                <h4 className="flex items-center gap-2 text-sm font-medium text-text-secondary mb-3">
                  <Shield className="w-4 h-4 text-blue-400" />
                  Always Include
                </h4>
                <p className="text-text-muted whitespace-pre-wrap">{identity?.always_include || formData.always_include}</p>
              </div>

              {identity && (
                <div className="text-xs text-text-muted pt-4 border-t border-core-border">
                  Last updated: {new Date(identity.updated_at).toLocaleString()} by {identity.updated_by}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}