const express = require('express');
const path = require('path');
const { WebSocketServer } = require('ws');

const app = express();
const PORT = process.env.PORT || 4173;

// Serve static files from public directory
app.use(express.static(path.join(__dirname, 'public')));

// Health check endpoint
app.get('/health', (req, res) => {
  res.json({ status: 'ok', service: 'gev', version: '1.0.0' });
});

// Main route - serve the globe page
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

// Start HTTP server
const server = app.listen(PORT, '0.0.0.0', () => {
  console.log(`GEV server running on port ${PORT}`);
});

// WebSocket server for real-time communication (optional enhancement)
const wss = new WebSocketServer({ server });

wss.on('connection', (ws) => {
  console.log('GEV WebSocket client connected');
  
  ws.on('message', (data) => {
    try {
      const message = JSON.parse(data.toString());
      console.log('GEV received:', message);
      // Handle WebSocket messages if needed
    } catch (e) {
      console.error('GEV WebSocket parse error:', e);
    }
  });
  
  ws.on('close', () => {
    console.log('GEV WebSocket client disconnected');
  });
});

// Graceful shutdown
process.on('SIGTERM', () => {
  console.log('SIGTERM received, shutting down gracefully');
  server.close(() => {
    console.log('HTTP server closed');
    process.exit(0);
  });
});

process.on('SIGINT', () => {
  console.log('SIGINT received, shutting down gracefully');
  server.close(() => {
    console.log('HTTP server closed');
    process.exit(0);
  });
});