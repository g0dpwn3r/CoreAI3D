import { NextRequest } from 'next/server';
import { GET, POST } from '@/app/api/project-index/route';
import { db } from '@/lib/db';

function createMockRequest(method: string, body?: any, headers?: Record<string, string>, url?: string) {
    const req = {
        method,
        headers: new Headers(headers),
        json: async () => body,
        nextUrl: new URL(url || 'http://localhost:3000/api/project-index'),
    } as unknown as NextRequest;
    return req;
}

describe('Project Index API', () => {
    beforeAll(() => {
        db.exec(`
            CREATE TABLE IF NOT EXISTS project_index (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                language TEXT,
                symbols TEXT,
                summary TEXT,
                last_indexed DATETIME DEFAULT CURRENT_TIMESTAMP,
                is_active INTEGER DEFAULT 1
            )
        `);
    });

    afterAll(() => {
        db.exec('DELETE FROM project_index WHERE project_name = "TestProject"');
    });

    test('POST - indexes a project file', async () => {
        const req = createMockRequest('POST', {
            project_name: 'TestProject',
            file_path: '/src/test/file.ts',
            content_hash: 'abc123hash',
            language: 'typescript',
            symbols: JSON.stringify(['function test()', 'class TestClass']),
            summary: 'Test file for unit testing',
        });

        const response = await POST(req);
        const data = await response.json();

        expect(response.status).toBe(201);
        expect(data.success).toBe(true);
        expect(data.file.id).toBeDefined();
        expect(data.file.project_name).toBe('TestProject');
    });

    test('GET - retrieves indexed files for a project', async () => {
        const req = createMockRequest('GET', undefined, undefined, 'http://localhost:3000/api/project-index?project_name=TestProject');
        const response = await GET(req);
        const data = await response.json();

        expect(response.status).toBe(200);
        expect(data.success).toBe(true);
        expect(Array.isArray(data.files)).toBe(true);
    });

    test('GET - searches project files by query', async () => {
        const req = createMockRequest('GET', undefined, undefined, 'http://localhost:3000/api/project-index?project_name=TestProject&q=test&limit=10');
        const response = await GET(req);
        const data = await response.json();

        expect(response.status).toBe(200);
        expect(data.success).toBe(true);
    });

    test('POST - handles bulk indexing', async () => {
        const req = createMockRequest('POST', {
            project_name: 'TestProject',
            files: [
                {
                    file_path: '/src/test/file1.ts',
                    content_hash: 'hash1',
                    language: 'typescript',
                    symbols: JSON.stringify(['func1']),
                    summary: 'First test file',
                },
                {
                    file_path: '/src/test/file2.ts',
                    content_hash: 'hash2',
                    language: 'typescript',
                    symbols: JSON.stringify(['func2']),
                    summary: 'Second test file',
                },
            ],
        });

        const response = await POST(req);
        const data = await response.json();

        expect(response.status).toBe(201);
        expect(data.success).toBe(true);
        expect(data.indexed).toBe(2);
    });
});