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

// GET /api/project-index - Search project files
export async function GET(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const searchParams = request.nextUrl.searchParams;
    const query = searchParams.get('q') || '';
    const language = searchParams.get('language') || '';
    const limit = parseInt(searchParams.get('limit') || '20', 10);

    let entries;
    if (query && language) {
      entries = db.prepare(`
        SELECT id, file_path, file_type, language, summary, symbols, dependencies, last_indexed, content_hash
        FROM project_index
        WHERE (file_path LIKE ? OR summary LIKE ?) AND language = ?
        ORDER BY last_indexed DESC LIMIT ?
      `).all(`%${query}%`, `%${query}%`, language, limit);
    } else if (query) {
      entries = db.prepare(`
        SELECT id, file_path, file_type, language, summary, symbols, dependencies, last_indexed, content_hash
        FROM project_index
        WHERE file_path LIKE ? OR summary LIKE ?
        ORDER BY last_indexed DESC LIMIT ?
      `).all(`%${query}%`, `%${query}%`, limit);
    } else if (language) {
      entries = db.prepare(`
        SELECT id, file_path, file_type, language, summary, symbols, dependencies, last_indexed, content_hash
        FROM project_index
        WHERE language = ?
        ORDER BY file_path LIMIT ?
      `).all(language, limit);
    } else {
      entries = db.prepare(`
        SELECT id, file_path, file_type, language, summary, symbols, dependencies, last_indexed, content_hash
        FROM project_index
        ORDER BY last_indexed DESC LIMIT ?
      `).all(limit);
    }

    const formatted = entries.map((e: any) => ({
      ...e,
      symbols: e.symbols ? JSON.parse(e.symbols) : [],
      dependencies: e.dependencies ? JSON.parse(e.dependencies) : []
    }));

    return NextResponse.json({ entries: formatted });
  } catch (error) {
    console.error('Project index search error:', error);
    return NextResponse.json({ error: 'Failed to search project index' }, { status: 500 });
  }
}

// POST /api/project-index - Add/update project file (admin only)
export async function POST(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user || !isAdmin(user)) {
      return NextResponse.json({ error: 'Admin access required' }, { status: 403 });
    }

    const body = await request.json();
    const { file_path, file_type, language, summary, symbols, dependencies, content_hash } = body;

    if (!file_path) {
      return NextResponse.json({ error: 'file_path is required' }, { status: 400 });
    }

    db.prepare(`
      INSERT INTO project_index (file_path, file_type, language, summary, symbols, dependencies, content_hash)
      VALUES (?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(file_path) DO UPDATE SET
        file_type = excluded.file_type,
        language = excluded.language,
        summary = excluded.summary,
        symbols = excluded.symbols,
        dependencies = excluded.dependencies,
        last_indexed = CURRENT_TIMESTAMP,
        content_hash = excluded.content_hash
    `).run(
      file_path,
      file_type || null,
      language || null,
      summary || null,
      symbols ? JSON.stringify(symbols) : '[]',
      dependencies ? JSON.stringify(dependencies) : '[]',
      content_hash || null
    );

    const entry = db.prepare(`
      SELECT id, file_path, file_type, language, summary, symbols, dependencies, last_indexed, content_hash
      FROM project_index WHERE file_path = ?
    `).get(file_path) as any;

    return NextResponse.json({ 
      entry: {
        ...entry,
        symbols: entry.symbols ? JSON.parse(entry.symbols) : [],
        dependencies: entry.dependencies ? JSON.parse(entry.dependencies) : []
      }
    }, { status: 201 });
  } catch (error) {
    console.error('Project index create error:', error);
    return NextResponse.json({ error: 'Failed to create project index entry' }, { status: 500 });
  }
}