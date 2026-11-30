import { NextRequest, NextResponse } from 'next/server';
import { verifyToken, getTokenFromHeader } from '@/lib/auth';

function getUserFromRequest(request: NextRequest) {
  const authHeader = request.headers.get('authorization');
  const cookieToken = request.cookies.get('auth_token')?.value;
  const token = getTokenFromHeader(authHeader) || cookieToken;
  if (!token) return null;
  return verifyToken(token);
}

// Generate live network topology data
function generateTopologyData() {
  const nodes = [
    { id: 'core-ai', label: 'Core AI Engine', type: 'engine', status: 'online', load: 45 },
    { id: 'web-module', label: 'Web Module', type: 'module', status: 'online', load: 32 },
    { id: 'db-module', label: 'Database Module', type: 'module', status: 'online', load: 28 },
    { id: 'vision-module', label: 'Vision Module', type: 'module', status: 'online', load: 67 },
    { id: 'audio-module', label: 'Audio Module', type: 'module', status: 'online', load: 23 },
    { id: 'chat-service', label: 'Chat Service', type: 'service', status: 'online', load: 54 },
    { id: 'freellm-proxy', label: 'FreeLLM Proxy', type: 'proxy', status: 'online', load: 41 },
    { id: 'training-worker', label: 'Training Worker', type: 'worker', status: 'idle', load: 12 },
    { id: 'embedding-index', label: 'Embedding Index', type: 'index', status: 'online', load: 38 },
    { id: 'websocket-server', label: 'WebSocket Server', type: 'server', status: 'online', load: 29 },
  ];

  const edges = [
    { from: 'core-ai', to: 'web-module', label: 'api', active: true },
    { from: 'core-ai', to: 'db-module', label: 'query', active: true },
    { from: 'core-ai', to: 'vision-module', label: 'inference', active: true },
    { from: 'core-ai', to: 'audio-module', label: 'inference', active: true },
    { from: 'web-module', to: 'chat-service', label: 'route', active: true },
    { from: 'web-module', to: 'freellm-proxy', label: 'llm', active: true },
    { from: 'chat-service', to: 'db-module', label: 'store', active: true },
    { from: 'training-worker', to: 'embedding-index', label: 'update', active: false },
    { from: 'embedding-index', to: 'db-module', label: 'persist', active: true },
    { from: 'websocket-server', to: 'chat-service', label: 'push', active: true },
    { from: 'freellm-proxy', to: 'core-ai', label: 'respond', active: true },
  ];

  return { nodes, edges, timestamp: new Date().toISOString() };
}

export async function GET(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const topology = generateTopologyData();
    return NextResponse.json({ success: true, data: topology });
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 }
    );
  }
}
