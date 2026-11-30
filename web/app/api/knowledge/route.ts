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

function isAdmin(user: any) {
  return user && (user.role === 'admin' || user.email === process.env.COREAI3D_ADMIN_EMAIL);
}

// GET /api/knowledge - Search knowledge base
export async function GET(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const searchParams = request.nextUrl.searchParams;
    const query = searchParams.get('q') || '';
    const topic = searchParams.get('topic') || '';
    const limit = parseInt(searchParams.get('limit') || '20', 10);
    const verifiedOnly = searchParams.get('verified') !== 'false';

    let entries;
    if (query) {
      entries = db.prepare(`
        SELECT id, topic, content, source_url, source_type, verified, retrieval_count, last_verified_at, metadata, created_at
        FROM knowledge_base
        WHERE (topic LIKE ? OR content LIKE ?) ${verifiedOnly ? 'AND verified = 1' : ''}
        ORDER BY retrieval_count DESC, created_at DESC LIMIT ?
      `).all(`%${query}%`, `%${query}%`, limit);
    } else if (topic) {
      entries = db.prepare(`
        SELECT id, topic, content, source_url, source_type, verified, retrieval_count, last_verified_at, metadata, created_at
        FROM knowledge_base
        WHERE topic = ? ${verifiedOnly ? 'AND verified = 1' : ''}
        ORDER BY created_at DESC LIMIT ?
      `).all(topic, limit);
    } else {
      entries = db.prepare(`
        SELECT id, topic, content, source_url, source_type, verified, retrieval_count, last_verified_at, metadata, created_at
        FROM knowledge_base
        ${verifiedOnly ? 'WHERE verified = 1' : ''}
        ORDER BY retrieval_count DESC, created_at DESC LIMIT ?
      `).all(limit);
    }

    const formatted = entries.map((e: any) => ({
      ...e,
      metadata: e.metadata ? JSON.parse(e.metadata) : {}
    }));

    return NextResponse.json({ entries: formatted });
  } catch (error) {
    console.error('Knowledge search error:', error);
    return NextResponse.json({ error: 'Failed to search knowledge' }, { status: 500 });
  }
}

// POST /api/knowledge - Add knowledge entry (admin only)
export async function POST(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user || !isAdmin(user)) {
      return NextResponse.json({ error: 'Admin access required' }, { status: 403 });
    }

    const body = await request.json();
    const { topic, content, source_url, source_type, verified, metadata } = body;

    if (!topic || !content) {
      return NextResponse.json({ error: 'Topic and content are required' }, { status: 400 });
    }

    const result = db.prepare(`
      INSERT INTO knowledge_base (topic, content, source_url, source_type, verified, metadata)
      VALUES (?, ?, ?, ?, ?, ?)
    `).run(
      topic,
      content,
      source_url || null,
      source_type || 'manual',
      verified ? 1 : 0,
      metadata ? JSON.stringify(metadata) : '{}'
    );

    const entry = db.prepare(`
      SELECT id, topic, content, source_url, source_type, verified, retrieval_count, last_verified_at, metadata, created_at
      FROM knowledge_base WHERE id = ?
    `).get(result.lastInsertRowid) as any;

    return NextResponse.json({ 
      entry: {
        ...entry,
        metadata: entry.metadata ? JSON.parse(entry.metadata) : {}
      }
    }, { status: 201 });
  } catch (error) {
    console.error('Knowledge create error:', error);
    return NextResponse.json({ error: 'Failed to create knowledge entry' }, { status: 500 });
  }
}

// PUT /api/knowledge - Update/verify knowledge (admin only)
export async function PUT(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user || !isAdmin(user)) {
      return NextResponse.json({ error: 'Admin access required' }, { status: 403 });
    }

    const body = await request.json();
    const { id, topic, content, source_url, source_type, verified, metadata } = body;

    if (!id) {
      return NextResponse.json({ error: 'Knowledge ID is required' }, { status: 400 });
    }

    const updates = [];
    const params = [];

    if (topic !== undefined) { updates.push('topic = ?'); params.push(topic); }
    if (content !== undefined) { updates.push('content = ?'); params.push(content); }
    if (source_url !== undefined) { updates.push('source_url = ?'); params.push(source_url); }
    if (source_type !== undefined) { updates.push('source_type = ?'); params.push(source_type); }
    if (verified !== undefined) { 
      updates.push('verified = ?'); 
      params.push(verified ? 1 : 0);
      if (verified) updates.push('last_verified_at = CURRENT_TIMESTAMP');
    }
    if (metadata !== undefined) { updates.push('metadata = ?'); params.push(JSON.stringify(metadata)); }

    if (updates.length === 0) {
      return NextResponse.json({ error: 'No fields to update' }, { status: 400 });
    }

    updates.push('updated_at = CURRENT_TIMESTAMP');
    params.push(id);

    db.prepare(`
      UPDATE knowledge_base SET ${updates.join(', ')} WHERE id = ?
    `).run(...params);

    const entry = db.prepare(`
      SELECT id, topic, content, source_url, source_type, verified, retrieval_count, last_verified_at, metadata, created_at
      FROM knowledge_base WHERE id = ?
    `).get(id) as any;

    return NextResponse.json({ 
      entry: {
        ...entry,
        metadata: entry.metadata ? JSON.parse(entry.metadata) : {}
      }
    });
  } catch (error) {
    console.error('Knowledge update error:', error);
    return NextResponse.json({ error: 'Failed to update knowledge' }, { status: 500 });
  }
}