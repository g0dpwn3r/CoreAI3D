import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { ChatWindow } from '@/components/ChatWindow';
import { MessageBubble } from '@/components/MessageBubble';

// Mock the API calls
jest.mock('@/app/api/feedback/route', () => ({
    POST: jest.fn().mockResolvedValue({
        ok: true,
        json: () => Promise.resolve({ success: true, feedback: { id: 1 } })
    })
}));

describe('Feedback Flow Integration', () => {
    beforeEach(() => {
        jest.clearAllMocks();
    });

    test('MessageBubble renders feedback buttons', () => {
        render(
            <MessageBubble
                message={{
                    id: 'msg_1',
                    role: 'assistant',
                    content: 'This is a test response',
                    timestamp: new Date().toISOString(),
                }}
                onFeedback={(messageId, rating, text) => {}}
            />
        );

        expect(screen.getByRole('button', { name: /helpful/i })).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /not helpful/i })).toBeInTheDocument();
    });

    test('MessageBubble shows feedback modal on click', () => {
        render(
            <MessageBubble
                message={{
                    id: 'msg_1',
                    role: 'assistant',
                    content: 'This is a test response',
                    timestamp: new Date().toISOString(),
                }}
                onFeedback={(messageId, rating, text) => {}}
            />
        );

        fireEvent.click(screen.getByRole('button', { name: /helpful/i }));

        expect(screen.getByRole('dialog')).toBeInTheDocument();
        expect(screen.getByLabelText(/additional feedback/i)).toBeInTheDocument();
    });

    test('MessageBubble submits feedback on confirm', async () => {
        const onFeedback = jest.fn();
        
        render(
            <MessageBubble
                message={{
                    id: 'msg_1',
                    role: 'assistant',
                    content: 'This is a test response',
                    timestamp: new Date().toISOString(),
                }}
                onFeedback={onFeedback}
            />
        );

        fireEvent.click(screen.getByRole('button', { name: /helpful/i }));
        fireEvent.change(screen.getByLabelText(/additional feedback/i), {
            target: { value: 'Great answer!' }
        });
        fireEvent.click(screen.getByRole('button', { name: /submit feedback/i }));

        await waitFor(() => {
            expect(onFeedback).toHaveBeenCalledWith('msg_1', 5, 'Great answer!');
        });
    });

    test('ChatWindow integrates feedback for assistant messages', () => {
        render(
            <ChatWindow
                messages={[
                    {
                        id: 'msg_1',
                        role: 'user',
                        content: 'Hello',
                        timestamp: new Date().toISOString(),
                    },
                    {
                        id: 'msg_2',
                        role: 'assistant',
                        content: 'Hi there! How can I help?',
                        timestamp: new Date().toISOString(),
                    },
                ]}
                onSendMessage={jest.fn()}
                onFeedback={jest.fn()}
            />
        );

        // User message should not have feedback buttons
        expect(screen.getByText('Hello')).toBeInTheDocument();
        
        // Assistant message should have feedback buttons
        expect(screen.getByText('Hi there! How can I help?')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /helpful/i })).toBeInTheDocument();
    });
});