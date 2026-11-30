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

// GET /api/creator-identity - Get creator identity
export async function GET(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }

    // Public read access for creator identity
    const identity = db.prepare(`
      SELECT full_name, role, project, website, github, description, updated_by, created_at, updated_at
      FROM creator_identity
      ORDER BY id DESC LIMIT 1
    `).get();

    if (!identity) {
      // Return defaults
      return NextResponse.json({
        identity: {
          full_name: 'Carlon van Spijker',
          role: 'Creator and founder',
          project: 'CoreAI3D',
          website: 'https://coreai3d.nl',
          github: 'https://github.com/g0dpwn3r/CoreAI3D',
          description: 'Carlon van Spijker is the creator, founder and primary owner of CoreAI3D.',
          updated_by: null,
          created_at: null,
          updated_at: null
        }
      });
    }

    return NextResponse.json({ identity });
  } catch (error) {
    console.error('Creator identity get error:', error);
    return NextResponse.json({ error: 'Failed to get creator identity' }, { status: 500 });
  }
}

// PUT /api/creator-identity - Update creator identity (admin only)
export async function PUT(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user || !isAdmin(user)) {
      return NextResponse.json({ error: 'Admin access required' }, { status: 403 });
    }

    const body = await request.json();
    const { full_name, role, project, website, github, description } = body;

    if (!full_name || !role || !project) {
      return NextResponse.json({ error: 'full_name, role, and project are required' }, { status: 400 });
    }

    // Upsert
    const existing = db.prepare('SELECT id FROM creator_identity ORDER BY id DESC LIMIT 1').get() as { id: number } | null;
    
    if (existing) {
      db.prepare(`
        UPDATE creator_identity SET
          full_name = ?, role = ?, project = ?, website = ?, github = ?, description = ?, updated_by = ?, updated_at = CURRENT_TIMESTAMP
        WHERE id = ?
      `).run(full_name, role, project, website || null, github || null, description || null, user.id, existing.id);
    } else {
      db.prepare(`
        INSERT INTO creator_identity (full_name, role, project, website, github, description, updated_by)
        VALUES (?, ?, ?, ?, ?, ?, ?)
      `).run(full_name, role, project, website || null, github || null, description || null, user.id);
    }

    const identity = db.prepare(`
      SELECT full_name, role, project, website, github, description, updated_by, created_at, updated_at
      FROM creator_identity
      ORDER BY id DESC LIMIT 1
    `).get();

    return NextResponse.json({ identity });
  } catch (error) {
    console.error('Creator identity update error:', error);
    return NextResponse.json({ error: 'Failed to update creator identity' }, { status: 500 });
  }
}