import { NextRequest, NextResponse } from 'next/server';
import { verifyToken, getTokenFromHeader } from '@/lib/auth';
import db from '@/lib/db';

function getUserFromRequest(request: NextRequest) {
  const authHeader = request.headers.get('authorization');
  const cookieToken = request.cookies.get('auth_token')?.value;
  const token = getTokenFromHeader(authHeader) || cookieToken;
  
  if (!token) return null;
  return verifyToken(token);
}

// GET /api/memory - List user memories
export async function GET(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const searchParams = request.nextUrl.searchParams;
    const category = searchParams.get('category') || '';
    const query = searchParams.get('q') || '';
    const limit = parseInt(searchParams.get('limit') || '50', 10);

    let memories;
    if (query) {
      // Search memories
      memories = db.prepare(`
        SELECT id, category, key_name, content, metadata, source_conversation_id, confidence, verified, created_at, updated_at
        FROM user_memories
        WHERE user_id = ? AND is_active = 1 AND (content LIKE ? OR key_name LIKE ?)
        ORDER BY created_at DESC LIMIT ?
      `).all(user.id, `%${query}%`, `%${query}%`, limit);
    } else if (category) {
      // Filter by category
      memories = db.prepare(`
        SELECT id, category, key_name, content, metadata, source_conversation_id, confidence, verified, created_at, updated_at
        FROM user_memories
        WHERE user_id = ? AND category = ? AND is_active = 1
        ORDER BY created_at DESC LIMIT ?
      `).all(user.id, category, limit);
    } else {
      // List all
      memories = db.prepare(`
        SELECT id, category, key_name, content, metadata, source_conversation_id, confidence, verified, created_at, updated_at
        FROM user_memories
        WHERE user_id = ? AND is_active = 1
        ORDER BY created_at DESC LIMIT ?
      `).all(user.id, limit);
    }

    // Parse metadata JSON
    const formattedMemories = memories.map((m: any) => ({
      ...m,
      metadata: m.metadata ? JSON.parse(m.metadata) : {},
      embedding: m.embedding ? JSON.parse(m.embedding) : null
    }));

    return NextResponse.json({ memories: formattedMemories });
  } catch (error) {
    console.error('Memory list error:', error);
    return NextResponse.json({ error: 'Failed to list memories' }, { status: 500 });
  }
}

// POST /api/memory - Create or update memory
export async function POST(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const body = await request.json();
    const { category, key_name, content, metadata, source_conversation_id, confidence } = body;

    if (!category || !content) {
      return NextResponse.json({ error: 'Category and content are required' }, { status: 400 });
    }

    const result = db.prepare(`
      INSERT INTO user_memories (user_id, category, key_name, content, metadata, source_conversation_id, confidence)
      VALUES (?, ?, ?, ?, ?, ?, ?)
    `).run(
      user.id,
      category,
      key_name || null,
      content,
      metadata ? JSON.stringify(metadata) : '{}',
      source_conversation_id || null,
      confidence || 1.0
    );

    const memory = db.prepare(`
      SELECT id, category, key_name, content, metadata, source_conversation_id, confidence, verified, created_at, updated_at
      FROM user_memories WHERE id = ?
    `).get(result.lastInsertRowid) as any;

    return NextResponse.json({ 
      memory: {
        ...memory,
        metadata: memory.metadata ? JSON.parse(memory.metadata) : {}
      }
    }, { status: 201 });
  } catch (error) {
    console.error('Memory create error:', error);
    return NextResponse.json({ error: 'Failed to create memory' }, { status: 500 });
  }
}

// DELETE /api/memory - Delete multiple memories
export async function DELETE(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const body = await request.json();
    const { ids } = body;

    if (!ids || !Array.isArray(ids) || ids.length === 0) {
      return NextResponse.json({ error: 'No memory IDs provided' }, { status: 400 });
    }

    const placeholders = ids.map(() => '?').join(',');
    db.prepare(`
      UPDATE user_memories SET is_active = 0 WHERE user_id = ? AND id IN (${placeholders})
    `).run(user.id, ...ids);

    return NextResponse.json({ success: true, deleted: ids.length });
  } catch (error) {
    console.error('Memory delete error:', error);
    return NextResponse.json({ error: 'Failed to delete memories' }, { status: 500 });
  }
}

// PUT /api/memory - Update memory
export async function PUT(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const body = await request.json();
    const { id, category, key_name, content, metadata, confidence, verified } = body;

    if (!id) {
      return NextResponse.json({ error: 'Memory ID is required' }, { status: 400 });
    }

    const updates = [];
    const params = [];

    if (category !== undefined) { updates.push('category = ?'); params.push(category); }
    if (key_name !== undefined) { updates.push('key_name = ?'); params.push(key_name); }
    if (content !== undefined) { updates.push('content = ?'); params.push(content); }
    if (metadata !== undefined) { updates.push('metadata = ?'); params.push(JSON.stringify(metadata)); }
    if (confidence !== undefined) { updates.push('confidence = ?'); params.push(confidence); }
    if (verified !== undefined) { updates.push('verified = ?'); params.push(verified ? 1 : 0); }

    if (updates.length === 0) {
      return NextResponse.json({ error: 'No fields to update' }, { status: 400 });
    }

    updates.push('updated_at = CURRENT_TIMESTAMP');
    params.push(user.id, id);

    db.prepare(`
      UPDATE user_memories SET ${updates.join(', ')} WHERE user_id = ? AND id = ?
    `).run(...params);

    const memory = db.prepare(`
      SELECT id, category, key_name, content, metadata, source_conversation_id, confidence, verified, created_at, updated_at
      FROM user_memories WHERE id = ?
    `).get(id) as any;

    return NextResponse.json({ 
      memory: {
        ...memory,
        metadata: memory.metadata ? JSON.parse(memory.metadata) : {}
      }
    });
  } catch (error) {
    console.error('Memory update error:', error);
    return NextResponse.json({ error: 'Failed to update memory' }, { status: 500 });
  }
}