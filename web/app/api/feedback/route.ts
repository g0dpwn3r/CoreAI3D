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

const VALID_RATINGS = ['helpful', 'not_helpful', 'incorrect', 'incomplete', 'outdated'];

// POST /api/feedback - Submit feedback
export async function POST(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const body = await request.json();
    const { conversation_id, message_id, rating, comment, answer_snapshot } = body;

    if (!conversation_id || !message_id || !rating) {
      return NextResponse.json({ error: 'conversation_id, message_id, and rating are required' }, { status: 400 });
    }

    if (!VALID_RATINGS.includes(rating)) {
      return NextResponse.json({ error: `Invalid rating. Must be one of: ${VALID_RATINGS.join(', ')}` }, { status: 400 });
    }

    const result = db.prepare(`
      INSERT INTO answer_feedback (user_id, conversation_id, message_id, rating, comment, answer_snapshot)
      VALUES (?, ?, ?, ?, ?, ?)
    `).run(user.id, conversation_id, message_id, rating, comment || null, answer_snapshot || null);

    return NextResponse.json({ 
      feedback: {
        id: result.lastInsertRowid,
        user_id: user.id,
        conversation_id,
        message_id,
        rating,
        comment,
        answer_snapshot,
        created_at: new Date().toISOString()
      }
    }, { status: 201 });
  } catch (error) {
    console.error('Feedback create error:', error);
    return NextResponse.json({ error: 'Failed to submit feedback' }, { status: 500 });
  }
}

// GET /api/feedback - Get feedback for conversation or user
export async function GET(request: NextRequest) {
  try {
    const user = getUserFromRequest(request);
    if (!user) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const searchParams = request.nextUrl.searchParams;
    const conversationId = searchParams.get('conversation_id');
    const userId = searchParams.get('user_id');
    const limit = parseInt(searchParams.get('limit') || '50', 10);

    let feedbacks;
    if (conversationId) {
      feedbacks = db.prepare(`
        SELECT id, user_id, conversation_id, message_id, rating, comment, answer_snapshot, created_at
        FROM answer_feedback
        WHERE conversation_id = ?
        ORDER BY created_at DESC LIMIT ?
      `).all(conversationId, limit);
    } else if (userId) {
      // Admin can view any user's feedback, users only their own
      const isAdmin = user.role === 'admin' || user.email === process.env.COREAI3D_ADMIN_EMAIL;
      const targetUserId = isAdmin ? userId : user.id;
      feedbacks = db.prepare(`
        SELECT id, user_id, conversation_id, message_id, rating, comment, answer_snapshot, created_at
        FROM answer_feedback
        WHERE user_id = ?
        ORDER BY created_at DESC LIMIT ?
      `).all(targetUserId, limit);
    } else {
      feedbacks = db.prepare(`
        SELECT id, user_id, conversation_id, message_id, rating, comment, answer_snapshot, created_at
        FROM answer_feedback
        WHERE user_id = ?
        ORDER BY created_at DESC LIMIT ?
      `).all(user.id, limit);
    }

    return NextResponse.json({ feedbacks });
  } catch (error) {
    console.error('Feedback list error:', error);
    return NextResponse.json({ error: 'Failed to list feedback' }, { status: 500 });
  }
}