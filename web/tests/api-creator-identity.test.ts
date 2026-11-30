import { NextRequest } from 'next/server';
import { GET, POST, PUT } from '@/app/api/creator-identity/route';
import { db } from '@/lib/db';

function createMockRequest(method: string, body?: any, headers?: Record<string, string>, url?: string) {
    const req = {
        method,
        headers: new Headers(headers),
        json: async () => body,
        nextUrl: new URL(url || 'http://localhost:3000/api/creator-identity'),
    } as unknown as NextRequest;
    return req;
}

describe('Creator Identity API', () => {
    beforeAll(() => {
        db.exec(`
            CREATE TABLE IF NOT EXISTS creator_identity (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL,
                organization TEXT,
                website TEXT,
                github_url TEXT,
                bio TEXT,
                public_key TEXT,
                avatar_url TEXT,
                verified INTEGER DEFAULT 0,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        `);
    });

    afterAll(() => {
        db.exec('DELETE FROM creator_identity WHERE full_name LIKE "Test%"');
    });

    test('GET - retrieves creator identity', async () => {
        const req = createMockRequest('GET');
        const response = await GET(req);
        const data = await response.json();

        expect(response.status).toBe(200);
        expect(data.success).toBe(true);
        expect(data.identity).toBeDefined();
        expect(typeof data.identity.full_name).toBe('string');
    });

    test('POST - creates creator identity', async () => {
        const req = createMockRequest('POST', {
            full_name: 'Test Creator',
            role: 'Developer',
            organization: 'Test Org',
            website: 'https://test.example.com',
            github_url: 'https://github.com/test',
            bio: 'Test bio',
        });

        const response = await POST(req);
        const data = await response.json();

        expect(response.status).toBe(201);
        expect(data.success).toBe(true);
        expect(data.identity.id).toBeDefined();
        expect(data.identity.full_name).toBe('Test Creator');
    });

    test('PUT - updates creator identity', async () => {
        // First create
        const createReq = createMockRequest('POST', {
            full_name: 'Test Creator Update',
            role: 'Tester',
        });
        const createRes = await POST(createReq);
        const createData = await createRes.json();

        // Then update
        const updateReq = createMockRequest('PUT', {
            id: createData.identity.id,
            role: 'Senior Developer',
            bio: 'Updated bio',
        });
        const updateRes = await PUT(updateReq);
        const updateData = await updateRes.json();

        expect(updateRes.status).toBe(200);
        expect(updateData.success).toBe(true);
        expect(updateData.identity.role).toBe('Senior Developer');
        expect(updateData.identity.bio).toBe('Updated bio');
    });
});