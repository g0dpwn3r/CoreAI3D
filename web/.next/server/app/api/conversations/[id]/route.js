"use strict";(()=>{var e={};e.id=297,e.ids=[297],e.modules={399:e=>{e.exports=require("next/dist/compiled/next-server/app-page.runtime.prod.js")},517:e=>{e.exports=require("next/dist/compiled/next-server/app-route.runtime.prod.js")},4300:e=>{e.exports=require("buffer")},6113:e=>{e.exports=require("crypto")},1017:e=>{e.exports=require("path")},2781:e=>{e.exports=require("stream")},3837:e=>{e.exports=require("util")},9348:(e,T,r)=>{r.r(T),r.d(T,{originalPathname:()=>X,patchFetch:()=>p,requestAsyncStorage:()=>R,routeModule:()=>c,serverHooks:()=>A,staticGenerationAsyncStorage:()=>I});var E={};r.r(E),r.d(E,{DELETE:()=>_,GET:()=>u,PATCH:()=>N});var t=r(9303),s=r(8716),n=r(670),i=r(7070),a=r(9178),o=r(2901);function d(e){let T=e.headers.get("authorization"),r=e.cookies.get("auth_token")?.value,E=(0,a.so)(T)||r;return E?(0,a.WX)(E):null}async function u(e,{params:T}){try{let r=d(e);if(!r)return i.NextResponse.json({error:"Unauthorized"},{status:401});let{id:E}=await T,t=o.Z.prepare(`
      SELECT * FROM conversations WHERE id = ? AND user_id = ?
    `).get(E,r.id);if(!t)return i.NextResponse.json({error:"Conversation not found"},{status:404});let s=o.Z.prepare(`
      SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC
    `).all(E);return i.NextResponse.json({conversation:t,messages:s})}catch(e){return console.error("Get conversation error:",e),i.NextResponse.json({error:"Failed to fetch conversation"},{status:500})}}async function N(e,{params:T}){try{let r=d(e);if(!r)return i.NextResponse.json({error:"Unauthorized"},{status:401});let{id:E}=await T,{title:t}=await e.json();if(!t||!t.trim())return i.NextResponse.json({error:"Title is required"},{status:400});let s=t.trim().substring(0,100),n=o.Z.prepare(`
      UPDATE conversations SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ? AND user_id = ?
    `).run(s,E,r.id);if(0===n.changes)return i.NextResponse.json({error:"Conversation not found"},{status:404});let a=o.Z.prepare("SELECT * FROM conversations WHERE id = ?").get(E);return i.NextResponse.json({conversation:a})}catch(e){return console.error("Update conversation error:",e),i.NextResponse.json({error:"Failed to update conversation"},{status:500})}}async function _(e,{params:T}){try{let r=d(e);if(!r)return i.NextResponse.json({error:"Unauthorized"},{status:401});let{id:E}=await T,t=o.Z.prepare(`
      DELETE FROM conversations WHERE id = ? AND user_id = ?
    `).run(E,r.id);if(0===t.changes)return i.NextResponse.json({error:"Conversation not found"},{status:404});return i.NextResponse.json({success:!0})}catch(e){return console.error("Delete conversation error:",e),i.NextResponse.json({error:"Failed to delete conversation"},{status:500})}}let c=new t.AppRouteRouteModule({definition:{kind:s.x.APP_ROUTE,page:"/api/conversations/[id]/route",pathname:"/api/conversations/[id]",filename:"route",bundlePath:"app/api/conversations/[id]/route"},resolvedPagePath:"/mnt/data_ssd/CoreAI3D/web/app/api/conversations/[id]/route.ts",nextConfigOutput:"standalone",userland:E}),{requestAsyncStorage:R,staticGenerationAsyncStorage:I,serverHooks:A}=c,X="/api/conversations/[id]/route";function p(){return(0,n.patchFetch)({serverHooks:A,staticGenerationAsyncStorage:I})}},9178:(e,T,r)=>{r.d(T,{Gv:()=>o,RA:()=>d,WX:()=>u,c_:()=>a,so:()=>N});var E=r(2023),t=r.n(E),s=r(1482),n=r.n(s);let i=process.env.JWT_SECRET||"coreai3d-super-secret-change-in-production";function a(e){return t().hashSync(e,12)}function o(e,T){return t().compareSync(e,T)}function d(e){return n().sign(e,i,{expiresIn:"7d"})}function u(e){try{return n().verify(e,i)}catch{return null}}function N(e){return e&&e.startsWith("Bearer ")?e.substring(7):null}},2901:(e,T,r)=>{r.d(T,{Z:()=>d});let E=require("better-sqlite3");var t=r.n(E),s=r(1017);let n=require("fs"),i=(0,s.join)(process.cwd(),"data");(0,n.existsSync)(i)||(0,n.mkdirSync)(i,{recursive:!0});let a=(0,s.join)(i,"coreai3d.db"),o=new(t())(a);o.exec(`
  CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    name TEXT,
    avatar_url TEXT,
    role TEXT DEFAULT 'user',
    api_key TEXT UNIQUE,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
  );

  CREATE TABLE IF NOT EXISTS beta_keys (
    id TEXT PRIMARY KEY,
    key TEXT UNIQUE NOT NULL,
    created_by TEXT NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    used_by TEXT,
    used_at DATETIME,
    is_active INTEGER DEFAULT 1,
    notes TEXT,
    FOREIGN KEY (created_by) REFERENCES users(id),
    FOREIGN KEY (used_by) REFERENCES users(id)
  );

  CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT,
    model TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
  );

  CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
  );

  CREATE TABLE IF NOT EXISTS user_memories (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    category TEXT NOT NULL,
    key_name TEXT,
    content TEXT NOT NULL,
    embedding TEXT,
    metadata TEXT,
    source_conversation_id TEXT,
    confidence REAL DEFAULT 1.0,
    verified INTEGER DEFAULT 0,
    is_active INTEGER DEFAULT 1,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
  );

  CREATE TABLE IF NOT EXISTS knowledge_base (
    id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    content TEXT NOT NULL,
    source_url TEXT,
    source_type TEXT,
    verified INTEGER DEFAULT 0,
    retrieval_count INTEGER DEFAULT 0,
    last_verified_at DATETIME,
    embedding TEXT,
    metadata TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
  );

  CREATE TABLE IF NOT EXISTS answer_feedback (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    rating TEXT NOT NULL,
    comment TEXT,
    answer_snapshot TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
  );

  CREATE TABLE IF NOT EXISTS project_index (
    id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL UNIQUE,
    file_type TEXT,
    language TEXT,
    summary TEXT,
    symbols TEXT,
    dependencies TEXT,
    last_indexed DATETIME DEFAULT CURRENT_TIMESTAMP,
    content_hash TEXT
  );

  CREATE TABLE IF NOT EXISTS creator_identity (
    id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL,
    project TEXT NOT NULL,
    website TEXT,
    github TEXT,
    description TEXT,
    updated_by TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
  );

  CREATE INDEX IF NOT EXISTS idx_beta_keys_key ON beta_keys(key);
  CREATE INDEX IF NOT EXISTS idx_beta_keys_used_by ON beta_keys(used_by);
  CREATE INDEX IF NOT EXISTS idx_conversations_user_id ON conversations(user_id);
  CREATE INDEX IF NOT EXISTS idx_messages_conversation_id ON messages(conversation_id);
  CREATE INDEX IF NOT EXISTS idx_user_memories_user_id ON user_memories(user_id);
  CREATE INDEX IF NOT EXISTS idx_user_memories_category ON user_memories(user_id, category);
  CREATE INDEX IF NOT EXISTS idx_user_memories_active ON user_memories(user_id, is_active);
  CREATE INDEX IF NOT EXISTS idx_knowledge_base_topic ON knowledge_base(topic);
  CREATE INDEX IF NOT EXISTS idx_knowledge_base_verified ON knowledge_base(verified);
  CREATE INDEX IF NOT EXISTS idx_answer_feedback_user ON answer_feedback(user_id);
  CREATE INDEX IF NOT EXISTS idx_answer_feedback_conv ON answer_feedback(conversation_id);
  CREATE INDEX IF NOT EXISTS idx_project_index_language ON project_index(language);
`);let d=o}};var T=require("../../../../webpack-runtime.js");T.C(e);var r=e=>T(T.s=e),E=T.X(0,[948,972,944],()=>r(9348));module.exports=E})();