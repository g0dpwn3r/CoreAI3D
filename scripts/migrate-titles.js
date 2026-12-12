/**
 * Migration script: Fix conversations with generic "New Chat" titles
 * 
 * For each conversation titled "New Chat" that has messages,
 * generate a meaningful title from the first user message.
 * 
 * Usage: node scripts/migrate-titles.js [dbPath]
 * 
 * Safe to run multiple times - only updates conversations with "New Chat" title
 * that have messages.
 */

const Database = require('better-sqlite3');
const path = require('path');

// Resolve database path
const dataDir = path.join(__dirname, '..', 'web', 'data');
const dbPath = process.argv[2] || path.join(dataDir, 'coreai3d.db');

console.log(`Opening database: ${dbPath}`);

const db = new Database(dbPath);

// Find conversations with generic titles that have messages
const genericConversations = db.prepare(`
  SELECT c.*, 
    (SELECT content FROM messages WHERE conversation_id = c.id AND role = 'user' ORDER BY created_at ASC LIMIT 1) as first_user_message
  FROM conversations c
  WHERE c.title = 'New Chat' OR c.title = 'Chat' OR c.title = 'Conversation'
  AND c.id IN (SELECT DISTINCT conversation_id FROM messages)
`).all();

console.log(`Found ${genericConversations.length} conversations with generic titles`);

let updated = 0;
let skipped = 0;

for (const conv of genericConversations) {
  if (!conv.first_user_message) {
    skipped++;
    continue;
  }

  const newTitle = generateTitle(conv.first_user_message);
  if (!newTitle || newTitle === 'New Chat') {
    skipped++;
    continue;
  }

  // Update the conversation title
  db.prepare(`
    UPDATE conversations SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?
  `).run(newTitle, conv.id);

  console.log(`  Updated conversation ${conv.id}: "${conv.title}" -> "${newTitle}"`);
  updated++;
}

console.log(`Migration complete: ${updated} updated, ${skipped} skipped`);
db.close();

function generateTitle(message) {
  if (!message || message.trim().length === 0) return null;

  const trimmed = message.trim();

  // Remove common greetings and filler in English and Dutch
  const greetingsPatterns = [
    /^(hi|hello|hey|greetings|howdy)(\s+[\w]+){0,3}/i,
    /^(good (morning|afternoon|evening)){1}/i,
    /^(hallo|hoi|goedemorgen|goedaag|goedenavond|dag)(\s+[\w]+){0,3}/i,
  ];

  let text = trimmed;
  for (const pattern of greetingsPatterns) {
    text = text.replace(pattern, '').trim();
  }

  // Remove common filler words and phrases
  const fillerWords = [
    'the', 'a', 'an', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 'be', 'been',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
    'may', 'might', 'must', 'this', 'that', 'these', 'those', 'i', 'me', 'my',
    'we', 'us', 'our', 'you', 'your', 'it', 'its', 'they', 'them', 'their',
    'de', 'het', 'een', 'en', 'of', 'maar', 'is', 'zijn', 'was', 'waren',
    'heb', 'hebt', 'hebben', 'had', 'had', 'dat', 'die', 'wat', 'wie', 'waar',
    'hoe', 'waarom', 'omdat', 'als', 'dan', 'kan', 'kun', 'kunnen', 'zal',
    'zullen', 'moet', 'moeten', 'mag', 'mogen', 'hoeft', 'hoeven',
  ];

  let words = text.split(/\s+/).filter(w => {
    const lower = w.toLowerCase().replace(/[.,!?;:()]/g, '');
    return lower.length > 2 && !fillerWords.includes(lower);
  });

  if (words.length === 0) return null;

  // Take first 3-8 words
  const maxWords = Math.min(8, Math.max(3, words.length));
  let title = words.slice(0, maxWords).join(' ');

  // Capitalize first letter
  title = title.charAt(0).toUpperCase() + title.slice(1);

  // Truncate to 100 chars
  if (title.length > 100) {
    title = title.substring(0, 97) + '...';
  }

  return title;
}