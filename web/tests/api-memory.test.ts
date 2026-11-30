import { NextRequest } from 'next/server';
import { GET, POST, DELETE } from '@/app/api/memory/route';
import { db } from '@/lib/db';

// Mock NextRequest
function createMockRequest(method: string, body?: any, headers?: Record<string, string>) {
    const req = {
        method,
        headers: new Headers(headers),
        json: async () => body,
        nextUrl: new URL('http://localhost:3000/api/memory?user_id=test_user'),
    } as unknown as NextRequest;
    return req;
}

describe('Memory API', () => {
    beforeAll(() => {
        // Setup test database
        db.exec(`
            CREATE TABLE IF NOT EXISTS user_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                category TEXT NOT NULL,
                key_name TEXT NOT NULL,
                content TEXT NOT NULL,
                confidence REAL DEFAULT 0.5,
                verified INTEGER DEFAULT 0,
                is_active INTEGER DEFAULT 1,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        `);
    });

    afterAll(() => {
        // Cleanup
        db.exec('DELETE FROM user_memories WHERE user_id = "test_user"');
    });

    test('POST - creates a new memory', async () => {
        const req = createMockRequest('POST', {
            user_id: 'test_user',
            category: 'preference',
            key_name: 'test_key',
            content: 'Test memory content',
            confidence: 0.8,
        });

        const response = await POST(req);
        const data = await response.json();

        expect(response.status).toBe(201);
        expect(data.success).toBe(true);
        expect(data.memory.id).toBeDefined();
        expect(data.memory.content).toBe('Test memory content');
    });

    test('GET - retrieves memories for a user', async () => {
        const req = createMockRequest('GET');
        const response = await GET(req);
        const data = await response.json();

        expect(response.status).toBe(200);
        expect(data.success).toBe(true);
        expect(Array.isArray(data.memories)).toBe(true);
    });

    test('DELETE - removes a memory', async () => {
        // First create a memory
        const createReq = createMockRequest('POST', {
            user_id: 'test_user',
            category: 'test',
            key_name: 'to_delete',
            content: 'Delete me',
        });
        const createRes = await POST(createReq);
        const createData = await createRes.json();

        // Then delete it
        const deleteReq = createMockRequest('DELETE', undefined, {
            'content-type': 'application/json',
        });
        // Mock the URL with ID
        Object.defineProperty(deleteReq, 'nextUrl', {
            value: new URL(`http://localhost:3000/api/memory?id=${createData.memory.id}`),
        });

        const deleteRes = await DELETE(deleteReq);
        const deleteData = await deleteRes.json();

        expect(deleteRes.status).toBe(200);
        expect(deleteData.success).toBe(true);
    });
});