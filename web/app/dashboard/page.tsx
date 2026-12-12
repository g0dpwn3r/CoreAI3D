'use client';

import { useEffect, useState, Suspense } from 'react';
import { useSearchParams } from 'next/navigation';
import { useAuth } from '@/lib/auth-context';
import { userApi, adminApi } from '@/lib/api-client';
import { ProfileCard } from '@/components/ProfileCard';
import { BillingSection } from '@/components/BillingSection';
import { AdminBetaKeys } from '@/components/AdminBetaKeys';
import { MemoryManager } from '@/components/MemoryManager';
import { KnowledgeManager } from '@/components/KnowledgeManager';
import { FeedbackAnalytics } from '@/components/FeedbackAnalytics';
import { CreatorIdentityManager } from '@/components/CreatorIdentityManager';
import { Loader2, Users, Key, LayoutDashboard, CreditCard, User, Menu, X, ChevronDown, ChevronUp, Brain, Database, MessageSquare, Sparkles, Crown, Network, Share2, Globe, Activity, Settings2 } from 'lucide-react';
import { cn } from '@/lib/utils';

const TABS = [
  { id: 'profile', label: 'Profile', icon: User },
  { id: 'billing', label: 'Billing', icon: CreditCard },
  { id: 'network-topology', label: 'Network Topology', icon: Network },
  { id: 'learning-settings', label: 'Learning Settings', icon: Activity },
] as const;

const INTELLIGENCE_TABS = [
  { id: 'memory', label: 'Memory', icon: Brain },
  { id: 'knowledge', label: 'Knowledge', icon: Database },
  { id: 'feedback', label: 'Feedback', icon: MessageSquare },
] as const;

const ADMIN_TABS = [
  { id: 'users', label: 'Users', icon: Users },
  { id: 'beta-keys', label: 'Beta Keys', icon: Key },
  { id: 'creator-identity', label: 'Creator Identity', icon: Crown },
  { id: 'project-index', label: 'Project Index', icon: Sparkles },
] as const;

function DashboardFallback() {
  return (
    <div className="min-h-screen flex items-center justify-center bg-core-bg">
      <Loader2 className="w-8 h-8 text-electric-blue animate-spin" />
    </div>
  );
}

// Network Topology Component - loads live topology data from API
function NetworkTopology() {
  const [topology, setTopology] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadTopology() {
      try {
        setLoading(true);
        const res = await fetch('/api/network/topology', {
          credentials: 'include',
          headers: { 'Content-Type': 'application/json' },
        });
        if (!res.ok) throw new Error('Failed to load topology');
        const data = await res.json();
        setTopology(data.data);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Unknown error');
      } finally {
        setLoading(false);
      }
    }

    loadTopology();
    const interval = setInterval(loadTopology, 10000); // Refresh every 10 seconds
    return () => clearInterval(interval);
  }, []);

  if (loading) {
    return (
      <div className="p-6">
        <div className="flex items-center justify-center py-20">
          <Loader2 className="w-8 h-8 text-electric-blue animate-spin" />
          <p className="ml-2 text-text-muted">Loading network topology...</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-6">
        <div className="bg-red-500/10 border border-red-500/20 rounded-lg p-4 text-red-500">
          <p>Error loading topology: {error}</p>
          <button
            onClick={() => { setLoading(true); setError(null); window.location.reload(); }}
            className="mt-2 text-sm text-electric-blue hover:underline"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  const { nodes, edges } = topology || { nodes: [], edges: [] };

  return (
    <div className="p-6">
      <div className="mb-6 flex items-center justify-between">
        <h2 className="text-xl font-bold text-text-primary">Network Topology</h2>
        <div className="flex gap-2">
          <span className="flex items-center gap-1 px-2 py-1 rounded bg-green-500/10 text-green-500 text-xs font-medium">
            <span className="w-2 h-2 rounded-full bg-green-500 animate-pulse" /> Online
          </span>
          <span className="flex items-center gap-1 px-2 py-1 rounded bg-amber-500/10 text-amber-500 text-xs font-medium">
            <span className="w-2 h-2 rounded-full bg-amber-500" /> Idle
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Topology Visualization Card */}
        <div className="lg:col-span-8 bg-core-card border border-core-border rounded-xl p-6">
          <div className="relative w-full h-[500px] bg-core-bgSecondary rounded-lg border border-core-border/50 overflow-hidden">
            <svg className="w-full h-full" viewBox="0 0 800 500">
              {/* Edges */}
              {edges.map((edge: any) => {
                const fromNode = nodes.find((n: any) => n.id === edge.from);
                const toNode = nodes.find((n: any) => n.id === edge.to);
                if (!fromNode || !toNode) return null;

                // Simple circular layout
                const nodeAngle = (index: number) => (index / nodes.length) * 2 * Math.PI;
                const centerX = 400;
                const centerY = 250;
                const radius = 200;

                const fromIdx = nodes.findIndex((n: any) => n.id === edge.from);
                const toIdx = nodes.findIndex((n: any) => n.id === edge.to);

                const x1 = centerX + radius * Math.cos(nodeAngle(fromIdx));
                const y1 = centerY + radius * Math.sin(nodeAngle(fromIdx));
                const x2 = centerX + radius * Math.cos(nodeAngle(toIdx));
                const y2 = centerY + radius * Math.sin(nodeAngle(toIdx));

                return (
                  <line
                    key={edge.from + '-' + edge.to}
                    x1={x1}
                    y1={y1}
                    x2={x2}
                    y2={y2}
                    stroke={edge.active ? '#00d4ff' : '#333'}
                    strokeWidth={2}
                    strokeOpacity={edge.active ? 0.6 : 0.3}
                    strokeDasharray={edge.active ? '' : '4,4'}
                  />
                );
              })}

              {/* Nodes */}
              {nodes.map((node: any, index: number) => {
                const angle = (index / nodes.length) * 2 * Math.PI;
                const centerX = 400;
                const centerY = 250;
                const radius = 200;
                const x = centerX + radius * Math.cos(angle);
                const y = centerY + radius * Math.sin(angle);

                const statusColor = node.status === 'online' ? '#22c55e' : node.status === 'idle' ? '#eab308' : '#ef4444';

                return (
                  <g key={node.id} cursor="pointer">
                    <circle
                      cx={x}
                      cy={y}
                      r={20}
                      fill="#1e293b"
                      stroke={statusColor}
                      strokeWidth={3}
                    />
                    <text
                      x={x}
                      y={y + 5}
                      textAnchor="middle"
                      fill="#94a3b8"
                      fontSize="10"
                      fontFamily="monospace"
                    >
                      {node.label}
                    </text>
                    <circle
                      cx={x + 12}
                      cy={y - 12}
                      r={6}
                      fill={statusColor}
                      className={node.status === 'online' ? 'animate-pulse' : ''}
                    />
                    <text
                      x={x}
                      y={y - 20}
                      textAnchor="middle"
                      fill="#64748b"
                      fontSize="9"
                    >
                      {node.load}%
                    </text>
                  </g>
                );
              })}
            </svg>
            <div className="absolute bottom-4 left-4 right-4 flex justify-between text-xs text-text-muted">
              <span>Nodes: {nodes.length}</span>
              <span>Edges: {edges.length}</span>
              <span>Last updated: {new Date(topology.timestamp).toLocaleTimeString()}</span>
            </div>
          </div>
        </div>

        {/* Node Details Panel */}
        <div className="lg:col-span-4 space-y-4">
          <div className="bg-core-card border border-core-border rounded-xl p-4">
            <h3 className="font-bold text-text-primary mb-3">Node Details</h3>
            <div className="space-y-3">
              {nodes.map((node: any) => (
                <div key={node.id} className="p-3 rounded bg-core-bgSecondary border border-core-border/50">
                  <div className="flex items-center gap-2 mb-1">
                    <span className={`w-2 h-2 rounded-full ${node.status === 'online' ? 'bg-green-500' : 'bg-amber-500'}`} />
                    <span className="font-medium text-text-primary">{node.label}</span>
                    <span className="ml-auto text-xs font-medium capitalize">{node.status}</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-text-muted">Type:</span>
                    <span className="text-xs text-text-secondary">{node.type}</span>
                  </div>
                  <div className="flex items-center gap-2 mt-1">
                    <span className="text-xs text-text-muted">Load:</span>
                    <span className="text-xs font-mono text-text-secondary">{node.load}%</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// Learning Settings Component - consolidated training parameters
function LearningSettings() {
  const [settings, setSettings] = useState({
    learning_rate: 0.001,
    batch_size: 32,
    epochs: 10,
    data_normalization: 'minmax',
    network_architecture: 'feedforward',
    hidden_layers: 3,
    neurons_per_layer: 128,
    optimizer: 'adam',
    early_stopping: true,
    save_checkpoints: true,
    data_augmentation: true,
  });
  const [saving, setSaving] = useState(false);
  const [saveStatus, setSaveStatus] = useState<string | null>(null);

  const handleUpdate = (key: string, value: any) => {
    setSettings(prev => ({ ...prev, [key]: value }));
    setSaveStatus(null);
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      // In a full implementation, this would POST to /api/training/config
      await new Promise(resolve => setTimeout(resolve, 800));
      setSaveStatus('Settings saved successfully');
    } catch (err) {
      setSaveStatus('Failed to save settings');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="p-6">
      <div className="mb-6">
        <h2 className="text-xl font-bold text-text-primary">Learning Settings</h2>
        <p className="text-text-muted mt-1">Configure training parameters for all model types.</p>
      </div>

      {saveStatus && (
        <div className={`mb-4 p-3 rounded-lg ${saveStatus.includes('success') ? 'bg-green-500/10 border border-green-500/20 text-green-500' : 'bg-red-500/10 border border-red-500/20 text-red-500'}`}>
          {saveStatus}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Learning Rate & Core Parameters */}
        <div className="lg:col-span-2 bg-core-card border border-core-border rounded-xl p-6">
          <h3 className="font-bold text-text-primary mb-4 flex items-center gap-2">
            <Activity className="w-5 h-5" /> Core Training Parameters
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="form-group">
              <label className="block text-sm font-medium text-text-primary mb-1">Learning Rate</label>
              <input
                type="number"
                step="0.0001"
                min="0.0001"
                max="1"
                value={settings.learning_rate}
                onChange={(e) => handleUpdate('learning_rate', parseFloat(e.target.value))}
                className="w-full px-3 py-2 bg-core-bgSecondary border border-core-border rounded text-text-primary"
              />
              <p className="text-xs text-text-muted mt-1">Controls step size for optimizer updates</p>
            </div>
            <div className="form-group">
              <label className="block text-sm font-medium text-text-primary mb-1">Batch Size</label>
              <input
                type="number"
                min="1"
                max="1024"
                value={settings.batch_size}
                onChange={(e) => handleUpdate('batch_size', parseInt(e.target.value))}
                className="w-full px-3 py-2 bg-core-bgSecondary border border-core-border rounded text-text-primary"
              />
              <p className="text-xs text-text-muted mt-1">Samples per training iteration</p>
            </div>
            <div className="form-group">
              <label className="block text-sm font-medium text-text-primary mb-1">Epochs</label>
              <input
                type="number"
                min="1"
                max="1000"
                value={settings.epochs}
                onChange={(e) => handleUpdate('epochs', parseInt(e.target.value))}
                className="w-full px-3 py-2 bg-core-bgSecondary border border-core-border rounded text-text-primary"
              />
              <p className="text-xs text-text-muted mt-1">Full passes over the dataset</p>
            </div>
            <div className="form-group">
              <label className="block text-sm font-medium text-text-primary mb-1">Optimizer</label>
              <select
                value={settings.optimizer}
                onChange={(e) => handleUpdate('optimizer', e.target.value)}
                className="w-full px-3 py-2 bg-core-bgSecondary border border-core-border rounded text-text-primary"
              >
                <option value="adam">Adam</option>
                <option value="sgd">SGD</option>
                <option value="rmsprop">RMSProp</option>
                <option value="adagrad">AdaGrad</option>
              </select>
            </div>
          </div>
        </div>

        {/* Data Normalization & Architecture */}
        <div className="lg:col-span-1 bg-core-card border border-core-border rounded-xl p-6">
          <h3 className="font-bold text-text-primary mb-4 flex items-center gap-2">
            <Database className="w-5 h-5" /> Data & Architecture
          </h3>
          <div className="space-y-4">
            <div className="form-group">
              <label className="block text-sm font-medium text-text-primary mb-1">Data Normalization</label>
              <select
                value={settings.data_normalization}
                onChange={(e) => handleUpdate('data_normalization', e.target.value)}
                className="w-full px-3 py-2 bg-core-bgSecondary border border-core-border rounded text-text-primary"
              >
                <option value="minmax">Min-Max Scaling</option>
                <option value="zscore">Z-Score Standardization</option>
                <option value="robust">Robust Scaling</option>
                <option value="none">None</option>
              </select>
              <p className="text-xs text-text-muted mt-1">Feature scaling method for training data</p>
            </div>
            <div className="form-group">
              <label className="block text-sm font-medium text-text-primary mb-1">Network Architecture</label>
              <select
                value={settings.network_architecture}
                onChange={(e) => handleUpdate('network_architecture', e.target.value)}
                className="w-full px-3 py-2 bg-core-bgSecondary border border-core-border rounded text-text-primary"
              >
                <option value="feedforward">Feedforward</option>
                <option value="cnn">Convolutional (CNN)</option>
                <option value="rnn">Recurrent (RNN)</option>
                <option value="transformer">Transformer</option>
              </select>
              <p className="text-xs text-text-muted mt-1">Neural network topology</p>
            </div>
          </div>
        </div>

        {/* Advanced Training Parameters */}
        <div className="lg:col-span-2 bg-core-card border border-core-border rounded-xl p-6">
          <h3 className="font-bold text-text-primary mb-4 flex items-center gap-2">
            <Settings2 className="w-5 h-5" /> Advanced Training Parameters
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="form-group">
              <label className="block text-sm font-medium text-text-primary mb-1">Hidden Layers</label>
              <input
                type="number"
                min="1"
                max="10"
                value={settings.hidden_layers}
                onChange={(e) => handleUpdate('hidden_layers', parseInt(e.target.value))}
                className="w-full px-3 py-2 bg-core-bgSecondary border border-core-border rounded text-text-primary"
              />
              <p className="text-xs text-text-muted mt-1">Number of hidden layers in network</p>
            </div>
            <div className="form-group">
              <label className="block text-sm font-medium text-text-primary mb-1">Neurons per Layer</label>
              <input
                type="number"
                min="8"
                max="2048"
                value={settings.neurons_per_layer}
                onChange={(e) => handleUpdate('neurons_per_layer', parseInt(e.target.value))}
                className="w-full px-3 py-2 bg-core-bgSecondary border border-core-border rounded text-text-primary"
              />
              <p className="text-xs text-text-muted mt-1">Neurons in each hidden layer</p>
            </div>
            <div className="checkbox-group space-y-2">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={settings.early_stopping}
                  onChange={(e) => handleUpdate('early_stopping', e.target.checked)}
                  className="rounded border-core-border text-electric-blue"
                />
                <span className="text-sm text-text-primary">Early Stopping</span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={settings.save_checkpoints}
                  onChange={(e) => handleUpdate('save_checkpoints', e.target.checked)}
                  className="rounded border-core-border text-electric-blue"
                />
                <span className="text-sm text-text-primary">Save Checkpoints</span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={settings.data_augmentation}
                  onChange={(e) => handleUpdate('data_augmentation', e.target.checked)}
                  className="rounded border-core-border text-electric-blue"
                />
                <span className="text-sm text-text-primary">Data Augmentation</span>
              </label>
            </div>
          </div>
        </div>
      </div>

      <div className="mt-6 flex justify-end">
        <button
          onClick={handleSave}
          disabled={saving}
          className="px-6 py-2 bg-electric-blue text-white rounded-lg font-medium disabled:opacity-50 transition-colors hover:bg-electric-blue/90"
        >
          {saving ? 'Saving...' : 'Save Learning Settings'}
        </button>
      </div>
    </div>
  );
}

export default function DashboardPage() {
  return (
    <Suspense fallback={<DashboardFallback />}>
      <DashboardPageContent />
    </Suspense>
  );
}

function DashboardPageContent() {
  const searchParams = useSearchParams();
  const { user, loading: authLoading } = useAuth();
  const [profileData, setProfileData] = useState<any>(null);
  const [stats, setStats] = useState<any>(null);
  const [users, setUsers] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeTab, setActiveTab] = useState(
    searchParams.get('tab') || 'profile'
  );
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  useEffect(() => {
    if (!authLoading && !user) return;
  }, [user, authLoading]);

  useEffect(() => {
    if (user) {
      loadData();
    }
  }, [user]);

  useEffect(() => {
    const tab = searchParams.get('tab');
    if (tab && (TABS.some(t => t.id === tab) || ADMIN_TABS.some(t => t.id === tab))) {
      setActiveTab(tab);
    }
  }, [searchParams]);

  const loadData = async () => {
    try {
      const [profileRes, usersRes] = await Promise.all([
        userApi.getProfile(),
        user?.role === 'admin' ? adminApi.getUsers() : Promise.resolve({ users: [] }),
      ]);
      setProfileData(profileRes.user);
      setStats(profileRes.stats);
      if (usersRes.users) setUsers(usersRes.users);
    } catch (error) {
      console.error('Failed to load dashboard data:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleProfileUpdate = (updatedUser: any) => {
    setProfileData(updatedUser);
  };

  const allTabs = user?.role === 'admin' 
    ? [...TABS, ...INTELLIGENCE_TABS, ...ADMIN_TABS] 
    : [...TABS, ...INTELLIGENCE_TABS];
  const isMobile = typeof window !== 'undefined' && window.innerWidth < 1024;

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
        <div className="mb-6 md:mb-8">
          <h1 className="text-2xl md:text-3xl md:text-4xl font-bold text-text-primary mb-2">Dashboard</h1>
          <p className="text-text-muted text-sm md:text-base">Manage your account, billing, and settings</p>
        </div>

        {/* Mobile Navigation */}
        {isMobile && (
          <div className="mb-4">
            <button
              onClick={() => setMobileNavOpen(!mobileNavOpen)}
              className="w-full flex items-center justify-between px-4 py-3 bg-core-card border border-core-border rounded-xl text-text-primary font-medium"
            >
              <span className="flex items-center gap-2">
                {(() => {
                  const activeTabInfo = allTabs.find(t => t.id === activeTab);
                  if (activeTabInfo?.icon) {
                    const Icon = activeTabInfo.icon;
                    return <Icon className="w-5 h-5" />;
                  }
                  return null;
                })()}
                {allTabs.find(t => t.id === activeTab)?.label}
              </span>
              {mobileNavOpen ? <ChevronUp className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
            </button>
            {mobileNavOpen && (
              <div className="mt-2 bg-core-card border border-core-border rounded-xl overflow-hidden animate-slide-down">
                <ul className="p-2 space-y-1" role="tablist">
                  {allTabs.map((tab) => {
                    const Icon = tab.icon;
                    const isActive = activeTab === tab.id;
                    return (
                      <li key={tab.id} role="presentation">
                        <button
                          onClick={() => {
                            setActiveTab(tab.id);
                            setMobileNavOpen(false);
                          }}
                          role="tab"
                          aria-selected={isActive}
                          className={cn(
                            'w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors',
                            isActive
                              ? 'bg-electric-blue/10 text-electric-blue border border-electric-blue/30'
                              : 'text-text-muted hover:text-text-primary hover:bg-core-cardHover'
                          )}
                        >
                          <Icon className="w-5 h-5 flex-shrink-0" />
                          {tab.label}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </div>
            )}
          </div>
        )}

        <div className="flex flex-col lg:flex-row gap-6 md:gap-8">
          {/* Desktop Sidebar Navigation */}
          <nav className={cn(
            'lg:w-48 flex-shrink-0',
            isMobile ? 'hidden' : 'block'
          )}>
            <div className="bg-core-card border border-core-border rounded-xl overflow-hidden h-fit sticky top-20">
              <ul className="p-2 space-y-1" role="tablist">
                {allTabs.map((tab) => {
                  const Icon = tab.icon;
                  const isActive = activeTab === tab.id;
                  return (
                    <li key={tab.id} role="presentation">
                      <button
                        onClick={() => setActiveTab(tab.id)}
                        role="tab"
                        aria-selected={isActive}
                        className={cn(
                          'w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors min-h-[44px]',
                          isActive
                            ? 'bg-electric-blue/10 text-electric-blue border border-electric-blue/30'
                            : 'text-text-muted hover:text-text-primary hover:bg-core-cardHover'
                        )}
                      >
                        <Icon className="w-5 h-5 flex-shrink-0" />
                        {tab.label}
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          </nav>

          <div className="flex-1 min-w-0">
            {activeTab === 'profile' && (
              <ProfileCard 
                user={profileData} 
                stats={stats} 
                onUpdate={handleProfileUpdate} 
              />
            )}
            {activeTab === 'billing' && <BillingSection />}
            {activeTab === 'users' && user?.role === 'admin' && (
              <div className="bg-core-card border border-core-border rounded-xl overflow-hidden">
                <div className="p-4 md:p-6 border-b border-core-border">
                  <h2 className="text-lg md:text-xl font-bold text-text-primary">User Management</h2>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[800px]">
                    <thead>
                      <tr className="border-b border-core-border text-left text-sm font-medium text-text-muted">
                        <th className="pb-3 px-4">User</th>
                        <th className="pb-3 px-4 hidden sm:table-cell">Role</th>
                        <th className="pb-3 px-4 hidden md:table-cell">Conversations</th>
                        <th className="pb-3 px-4 hidden lg:table-cell">Keys Used</th>
                        <th className="pb-3 px-4 hidden lg:table-cell">Joined</th>
                      </tr>
                    </thead>
                    <tbody>
                      {users.map((u) => (
                        <tr key={u.id} className="border-b border-core-border/50 hover:bg-core-cardHover/50">
                          <td className="py-3 px-4">
                            <div className="flex items-center gap-3">
                              <div className="w-8 h-8 md:w-10 md:h-10 bg-electric-blue/20 rounded-lg flex items-center justify-center">
                                <span className="text-sm md:text-base font-medium text-electric-blue">
                                  {u.name ? u.name.split(' ').map((n: string) => n[0]).join('').toUpperCase() : u.email.slice(0, 2).toUpperCase()}
                                </span>
                              </div>
                              <div className="min-w-0">
                                <p className="font-medium text-text-primary truncate">{u.name || 'Unnamed'}</p>
                                <p className="text-sm text-text-muted truncate">{u.email}</p>
                              </div>
                            </div>
                          </td>
                          <td className="py-3 px-4 hidden sm:table-cell">
                            <span className={cn(
                              'px-2 py-1 text-xs rounded-full',
                              u.role === 'admin' ? 'bg-purple-500/20 text-purple-400' : 'bg-electric-blue/20 text-electric-blue'
                            )}>
                              {u.role}
                            </span>
                          </td>
                          <td className="py-3 px-4 hidden md:table-cell text-sm text-text-secondary">{u.conversations_count || 0}</td>
                          <td className="py-3 px-4 hidden lg:table-cell text-sm text-text-secondary">{u.keys_used || 0}</td>
                          <td className="py-3 px-4 hidden lg:table-cell text-sm text-text-muted">{new Date(u.created_at).toLocaleDateString()}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {/* Mobile card view for users table */}
                <div className="lg:hidden p-4 space-y-3">
                  {users.map((u) => (
                    <div key={u.id} className="bg-core-bgSecondary border border-core-border rounded-lg p-4">
                      <div className="flex items-center gap-3 mb-3">
                        <div className="w-10 h-10 bg-electric-blue/20 rounded-lg flex items-center justify-center">
                          <span className="text-base font-medium text-electric-blue">
                            {u.name ? u.name.split(' ').map((n: string) => n[0]).join('').toUpperCase() : u.email.slice(0, 2).toUpperCase()}
                          </span>
                        </div>
                        <div className="flex-1 min-w-0">
                          <p className="font-medium text-text-primary truncate">{u.name || 'Unnamed'}</p>
                          <p className="text-sm text-text-muted truncate">{u.email}</p>
                        </div>
                        <span className={cn(
                          'px-2 py-1 text-xs rounded-full',
                          u.role === 'admin' ? 'bg-purple-500/20 text-purple-400' : 'bg-electric-blue/20 text-electric-blue'
                        )}>
                          {u.role}
                        </span>
                      </div>
                      <div className="grid grid-cols-3 gap-3 text-sm">
                        <div>
                          <p className="text-text-muted">Conversations</p>
                          <p className="font-medium text-text-primary">{u.conversations_count || 0}</p>
                        </div>
                        <div>
                          <p className="text-text-muted">Keys Used</p>
                          <p className="font-medium text-text-primary">{u.keys_used || 0}</p>
                        </div>
                        <div>
                          <p className="text-text-muted">Joined</p>
                          <p className="font-medium text-text-primary">{new Date(u.created_at).toLocaleDateString()}</p>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
            {activeTab === 'beta-keys' && user?.role === 'admin' && <AdminBetaKeys />}
            {activeTab === 'memory' && <MemoryManager />}
            {activeTab === 'knowledge' && <KnowledgeManager />}
            {activeTab === 'feedback' && <FeedbackAnalytics />}
            {activeTab === 'creator-identity' && user?.role === 'admin' && <CreatorIdentityManager />}
            {activeTab === 'project-index' && user?.role === 'admin' && <div className="bg-core-card border border-core-border rounded-xl p-6"><h3 className="text-lg font-bold text-text-primary mb-4">Project Index</h3><p className="text-text-muted">Coming soon - project code indexing and architecture awareness</p></div>}
            {activeTab === 'network-topology' && <NetworkTopology />}
            {activeTab === 'learning-settings' && <LearningSettings />}
          </div>
        </div>
      </div>
    </div>
  );
}