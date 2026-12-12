import { NextRequest } from 'next/server';
import { GET, POST } from '@/app/api/feedback/route';
import { db } from '@/lib/db';

function createMockRequest(method: string, body?: any, headers?: Record<string, string>, url?: string) {
    const req = {
        method,
        headers: new Headers(headers),
        json: async () => body,
        nextUrl: new URL(url || 'http://localhost:3000/api/feedback'),
    } as unknown as NextRequest;
    return req;
}

describe('Feedback API', () => {
    beforeAll(() => {
        db.exec(`
            CREATE TABLE IF NOT EXISTS chat_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                message_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                rating INTEGER NOT NULL CHECK (rating >= 1 AND rating <= 5),
                feedback_text TEXT,
                category TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        `);
    });

    afterAll(() => {
        db.exec('DELETE FROM chat_feedback WHERE user_id = "test_user"');
    });

    test('POST - submits feedback for a message', async () => {
        const req = createMockRequest('POST', {
            conversation_id: 'conv_123',
            message_id: 'msg_456',
            user_id: 'test_user',
            rating: 5,
            feedback_text: 'Great response!',
            category: 'helpful',
        });

        const response = await POST(req);
        const data = await response.json();

        expect(response.status).toBe(201);
        expect(data.success).toBe(true);
        expect(data.feedback.id).toBeDefined();
        expect(data.feedback.rating).toBe(5);
    });

    test('POST - validates rating range', async () => {
        const req = createMockRequest('POST', {
            conversation_id: 'conv_123',
            message_id: 'msg_456',
            user_id: 'test_user',
            rating: 6, // Invalid - should be 1-5
        });

        const response = await POST(req);
        const data = await response.json();

        expect(response.status).toBe(400);
        expect(data.success).toBe(false);
    });

    test('GET - retrieves feedback analytics', async () => {
        const req = createMockRequest('GET', undefined, undefined, 'http://localhost:3000/api/feedback?user_id=test_user');
        const response = await GET(req);
        const data = await response.json();

        expect(response.status).toBe(200);
        expect(data.success).toBe(true);
        expect(data.analytics).toBeDefined();
        expect(typeof data.analytics.average_rating).toBe('number');
        expect(typeof data.analytics.total_feedback).toBe('number');
        expect(typeof data.analytics.rating_distribution).toBe('object');
    });

    test('GET - retrieves feedback for a conversation', async () => {
        const req = createMockRequest('GET', undefined, undefined, 'http://localhost:3000/api/feedback?conversation_id=conv_123');
        const response = await GET(req);
        const data = await response.json();

        expect(response.status).toBe(200);
        expect(data.success).toBe(true);
        expect(Array.isArray(data.feedback)).toBe(true);
    });
});