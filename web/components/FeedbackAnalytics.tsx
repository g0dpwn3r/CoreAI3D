'use client';

import { useEffect, useState } from 'react';
import { api } from '@/lib/api-client';
import { Loader2, ThumbsUp, ThumbsDown, X, AlertTriangle, Clock, BarChart2, TrendingUp, TrendingDown, ChevronDown } from 'lucide-react';
import { cn } from '@/lib/utils';

interface Feedback {
  id: string;
  user_id: string;
  conversation_id: string;
  message_id: string;
  rating: string;
  comment: string | null;
  answer_snapshot: string | null;
  created_at: string;
}

const RATINGS = [
  { id: 'helpful', label: 'Helpful', icon: ThumbsUp, color: 'text-green-400 bg-green-500/10' },
  { id: 'not_helpful', label: 'Not Helpful', icon: ThumbsDown, color: 'text-yellow-400 bg-yellow-500/10' },
  { id: 'incorrect', label: 'Incorrect', icon: AlertTriangle, color: 'text-red-400 bg-red-500/10' },
  { id: 'incomplete', label: 'Incomplete', icon: X, color: 'text-orange-400 bg-orange-500/10' },
  { id: 'outdated', label: 'Outdated', icon: Clock, color: 'text-purple-400 bg-purple-500/10' },
];

export function FeedbackAnalytics() {
  const [feedbacks, setFeedbacks] = useState<Feedback[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedRating, setSelectedRating] = useState<string | null>(null);
  const [showDetails, setShowDetails] = useState<string | null>(null);

  useEffect(() => {
    loadFeedbacks();
  }, []);

  const loadFeedbacks = async () => {
    try {
      setLoading(true);
      const res = await api.get<{ feedbacks: Feedback[] }>('/api/feedback?limit=100');
      setFeedbacks(res.feedbacks);
    } catch (error) {
      console.error('Failed to load feedback:', error);
    } finally {
      setLoading(false);
    }
  };

  const getRatingStats = () => {
    const stats: Record<string, number> = {};
    feedbacks.forEach(f => {
      stats[f.rating] = (stats[f.rating] || 0) + 1;
    });
    return stats;
  };

  const stats = getRatingStats();
  const total = feedbacks.length;
  const positive = (stats.helpful || 0);
  const negative = total - positive;
  const positiveRate = total > 0 ? Math.round((positive / total) * 100) : 0;

  const filteredFeedbacks = selectedRating
    ? feedbacks.filter(f => f.rating === selectedRating)
    : feedbacks;

  return (
    <div className="bg-core-card border border-core-border rounded-xl overflow-hidden">
      <div className="p-4 md:p-6 border-b border-core-border flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-lg md:text-xl font-bold text-text-primary">Feedback Analytics</h2>
          <p className="text-sm text-text-muted mt-1">Analyze user feedback to improve answer quality</p>
        </div>
      </div>

      {/* Summary Stats */}
      <div className="p-4 md:p-6 border-b border-core-border">
        <div className="grid grid-cols-2 md:grid-cols-6 gap-4">
          <div className="bg-core-bgSecondary border border-core-border rounded-xl p-4 md:col-span-2">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-text-muted">Total Feedback</p>
                <p className="text-3xl font-bold text-text-primary">{total}</p>
              </div>
              <BarChart2 className="w-10 h-10 text-text-muted/30" />
            </div>
          </div>
          <div className="bg-core-bgSecondary border border-core-border rounded-xl p-4">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-text-muted">Positive Rate</p>
                <p className="text-3xl font-bold text-green-400">{positiveRate}%</p>
              </div>
              <TrendingUp className="w-10 h-10 text-green-400/30" />
            </div>
          </div>
          <div className="bg-core-bgSecondary border border-core-border rounded-xl p-4">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-text-muted">Helpful</p>
                <p className="text-3xl font-bold text-green-400">{stats.helpful || 0}</p>
              </div>
              <ThumbsUp className="w-10 h-10 text-green-400/30" />
            </div>
          </div>
          <div className="bg-core-bgSecondary border border-core-border rounded-xl p-4">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-text-muted">Negative</p>
                <p className="text-3xl font-bold text-red-400">{negative}</p>
              </div>
              <TrendingDown className="w-10 h-10 text-red-400/30" />
            </div>
          </div>
          <div className="bg-core-bgSecondary border border-core-border rounded-xl p-4 md:col-span-2">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-text-muted">By Rating</p>
                <div className="flex flex-wrap gap-2 mt-2">
                  {RATINGS.map(r => (
                    <span key={r.id} className={cn('px-2 py-1 text-xs rounded-full font-medium', r.color)}>
                      {r.label}: {stats[r.id] || 0}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Rating Filters */}
      <div className="p-4 md:p-6 border-b border-core-border">
        <div className="flex flex-wrap gap-2">
          <button
            onClick={() => setSelectedRating(null)}
            className={cn(
              'px-3 py-1.5 text-sm rounded-full font-medium transition-colors',
              selectedRating === null
                ? 'bg-electric-blue text-core-bg'
                : 'bg-core-bgSecondary text-text-secondary hover:bg-core-cardHover'
            )}
          >
            All
          </button>
          {RATINGS.map(r => (
            <button
              key={r.id}
              onClick={() => setSelectedRating(selectedRating === r.id ? null : r.id)}
              className={cn(
                'px-3 py-1.5 text-sm rounded-full font-medium transition-colors flex items-center gap-1',
                selectedRating === r.id
                  ? r.color.replace('bg-', 'bg-').replace('text-', 'text-')
                  : 'bg-core-bgSecondary text-text-secondary hover:bg-core-cardHover'
              )}
            >
              <r.icon className="w-3 h-3" />
              {r.label} ({stats[r.id] || 0})
            </button>
          ))}
        </div>
      </div>

      {/* Feedback List */}
      <div className="max-h-[60vh] overflow-y-auto">
        {loading ? (
          <div className="flex items-center justify-center py-12">
            <Loader2 className="w-8 h-8 text-electric-blue animate-spin" />
          </div>
        ) : filteredFeedbacks.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-12 text-center px-4">
            <BarChart2 className="w-12 h-12 text-text-muted mb-4" />
            <h3 className="text-text-secondary mb-2">No feedback found</h3>
            <p className="text-text-muted text-sm">
              {selectedRating ? 'No feedback with this rating' : 'User feedback will appear here'}
            </p>
          </div>
        ) : (
          <ul className="divide-y divide-core-border">
            {filteredFeedbacks.map((feedback) => (
              <li key={feedback.id} className="p-4 md:p-6 hover:bg-core-cardHover/50 transition-colors">
                <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4">
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 mb-2 flex-wrap">
                      {RATINGS.map(r => (
                        r.id === feedback.rating && (
                          <span key={r.id} className={cn(
                            'px-2 py-0.5 text-xs rounded-full font-medium flex items-center gap-1',
                            r.color
                          )}>
                            <r.icon className="w-3 h-3" />
                            {r.label}
                          </span>
                        )
                      ))}
                      <span className="text-xs text-text-muted">
                        Conversation: {feedback.conversation_id.slice(0, 8)}...
                      </span>
                    </div>
                    {feedback.comment && (
                      <p className="text-text-primary whitespace-pre-wrap break-words mb-2">{feedback.comment}</p>
                    )}
                    {feedback.answer_snapshot && (
                      <details className="group">
                        <summary className="text-xs text-text-muted cursor-pointer flex items-center gap-1">
                          Show answer snapshot
                          <ChevronDown className="w-3 h-3 transition-transform group-open:rotate-180" />
                        </summary>
                        <pre className="mt-2 p-3 bg-core-bgSecondary border border-core-border rounded-lg text-xs text-text-secondary overflow-x-auto whitespace-pre-wrap break-words max-h-48 overflow-y-auto">
                          {feedback.answer_snapshot.slice(0, 2000)}
                        </pre>
                      </details>
                    )}
                    <p className="text-xs text-text-muted mt-2">
                      {new Date(feedback.created_at).toLocaleString()}
                    </p>
                  </div>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

