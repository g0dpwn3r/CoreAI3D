import { NextRequest } from 'next/server';
import { GET, POST, DELETE } from '@/app/api/knowledge/route';
import { db } from '@/lib/db';

function createMockRequest(method: string, body?: any, headers?: Record<string, string>, url?: string) {
    const req = {
        method,
        headers: new Headers(headers),
        json: async () => body,
        nextUrl: new URL(url || 'http://localhost:3000/api/knowledge'),
    } as unknown as NextRequest;
    return req;
}

describe('Knowledge API', () => {
    beforeAll(() => {
        db.exec(`
            CREATE TABLE IF NOT EXISTS knowledge_base (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                category TEXT NOT NULL,
                tags TEXT,
                source TEXT,
                source_url TEXT,
                verified INTEGER DEFAULT 0,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        `);
    });

    afterAll(() => {
        db.exec('DELETE FROM knowledge_base WHERE title LIKE "Test%"');
    });

    test('POST - creates a new knowledge entry', async () => {
        const req = createMockRequest('POST', {
            title: 'Test Knowledge Entry',
            content: 'This is test knowledge content',
            category: 'technical',
            tags: ['test', 'api'],
            source: 'test_suite',
        });

        const response = await POST(req);
        const data = await response.json();

        expect(response.status).toBe(201);
        expect(data.success).toBe(true);
        expect(data.knowledge.id).toBeDefined();
        expect(data.knowledge.title).toBe('Test Knowledge Entry');
    });

    test('GET - retrieves knowledge entries', async () => {
        const req = createMockRequest('GET', undefined, undefined, 'http://localhost:3000/api/knowledge?category=technical&limit=10');
        const response = await GET(req);
        const data = await response.json();

        expect(response.status).toBe(200);
        expect(data.success).toBe(true);
        expect(Array.isArray(data.knowledge)).toBe(true);
    });

    test('GET - search knowledge by query', async () => {
        const req = createMockRequest('GET', undefined, undefined, 'http://localhost:3000/api/knowledge?q=test&limit=5');
        const response = await GET(req);
        const data = await response.json();

        expect(response.status).toBe(200);
        expect(data.success).toBe(true);
    });

    test('DELETE - removes a knowledge entry', async () => {
        // First create a knowledge entry
        const createReq = createMockRequest('POST', {
            title: 'Test Delete Entry',
            content: 'Delete me',
            category: 'test',
        });
        const createRes = await POST(createReq);
        const createData = await createRes.json();

        // Then delete it
        const deleteReq = createMockRequest('DELETE', undefined, undefined, `http://localhost:3000/api/knowledge?id=${createData.knowledge.id}`);
        const deleteRes = await DELETE(deleteReq);
        const deleteData = await deleteRes.json();

        expect(deleteRes.status).toBe(200);
        expect(deleteData.success).toBe(true);
    });
});