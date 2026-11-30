"use strict";(()=>{var e={};e.id=760,e.ids=[760],e.modules={399:e=>{e.exports=require("next/dist/compiled/next-server/app-page.runtime.prod.js")},517:e=>{e.exports=require("next/dist/compiled/next-server/app-route.runtime.prod.js")},4300:e=>{e.exports=require("buffer")},6113:e=>{e.exports=require("crypto")},1017:e=>{e.exports=require("path")},2781:e=>{e.exports=require("stream")},3837:e=>{e.exports=require("util")},5037:(e,r,t)=>{t.r(r),t.d(r,{originalPathname:()=>A,patchFetch:()=>l,requestAsyncStorage:()=>p,routeModule:()=>R,serverHooks:()=>m,staticGenerationAsyncStorage:()=>I});var T={};t.r(T),t.d(T,{DELETE:()=>c,GET:()=>u,POST:()=>_,PUT:()=>N});var a=t(9303),E=t(8716),s=t(670),i=t(7070),o=t(9178),n=t(2901);function d(e){let r=e.headers.get("authorization"),t=e.cookies.get("auth_token")?.value,T=(0,o.so)(r)||t;return T?(0,o.WX)(T):null}async function u(e){try{let r=d(e);if(!r)return i.NextResponse.json({error:"Unauthorized"},{status:401});let t=e.nextUrl.searchParams,T=t.get("category")||"",a=t.get("q")||"",E=parseInt(t.get("limit")||"50",10),s=(a?n.Z.prepare(`
        SELECT id, category, key_name, content, metadata, source_conversation_id, confidence, verified, created_at, updated_at
        FROM user_memories
        WHERE user_id = ? AND is_active = 1 AND (content LIKE ? OR key_name LIKE ?)
        ORDER BY created_at DESC LIMIT ?
      `).all(r.id,`%${a}%`,`%${a}%`,E):T?n.Z.prepare(`
        SELECT id, category, key_name, content, metadata, source_conversation_id, confidence, verified, created_at, updated_at
        FROM user_memories
        WHERE user_id = ? AND category = ? AND is_active = 1
        ORDER BY created_at DESC LIMIT ?
      `).all(r.id,T,E):n.Z.prepare(`
        SELECT id, category, key_name, content, metadata, source_conversation_id, confidence, verified, created_at, updated_at
        FROM user_memories
        WHERE user_id = ? AND is_active = 1
        ORDER BY created_at DESC LIMIT ?
      `).all(r.id,E)).map(e=>({...e,metadata:e.metadata?JSON.parse(e.metadata):{},embedding:e.embedding?JSON.parse(e.embedding):null}));return i.NextResponse.json({memories:s})}catch(e){return console.error("Memory list error:",e),i.NextResponse.json({error:"Failed to list memories"},{status:500})}}async function _(e){try{let r=d(e);if(!r)return i.NextResponse.json({error:"Unauthorized"},{status:401});let{category:t,key_name:T,content:a,metadata:E,source_conversation_id:s,confidence:o}=await e.json();if(!t||!a)return i.NextResponse.json({error:"Category and content are required"},{status:400});let u=n.Z.prepare(`
      INSERT INTO user_memories (user_id, category, key_name, content, metadata, source_conversation_id, confidence)
      VALUES (?, ?, ?, ?, ?, ?, ?)
    `).run(r.id,t,T||null,a,E?JSON.stringify(E):"{}",s||null,o||1),_=n.Z.prepare(`
      SELECT id, category, key_name, content, metadata, source_conversation_id, confidence, verified, created_at, updated_at
      FROM user_memories WHERE id = ?
    `).get(u.lastInsertRowid);return i.NextResponse.json({memory:{..._,metadata:_.metadata?JSON.parse(_.metadata):{}}},{status:201})}catch(e){return console.error("Memory create error:",e),i.NextResponse.json({error:"Failed to create memory"},{status:500})}}async function c(e){try{let r=d(e);if(!r)return i.NextResponse.json({error:"Unauthorized"},{status:401});let{ids:t}=await e.json();if(!t||!Array.isArray(t)||0===t.length)return i.NextResponse.json({error:"No memory IDs provided"},{status:400});let T=t.map(()=>"?").join(",");return n.Z.prepare(`
      UPDATE user_memories SET is_active = 0 WHERE user_id = ? AND id IN (${T})
    `).run(r.id,...t),i.NextResponse.json({success:!0,deleted:t.length})}catch(e){return console.error("Memory delete error:",e),i.NextResponse.json({error:"Failed to delete memories"},{status:500})}}async function N(e){try{let r=d(e);if(!r)return i.NextResponse.json({error:"Unauthorized"},{status:401});let{id:t,category:T,key_name:a,content:E,metadata:s,confidence:o,verified:u}=await e.json();if(!t)return i.NextResponse.json({error:"Memory ID is required"},{status:400});let _=[],c=[];if(void 0!==T&&(_.push("category = ?"),c.push(T)),void 0!==a&&(_.push("key_name = ?"),c.push(a)),void 0!==E&&(_.push("content = ?"),c.push(E)),void 0!==s&&(_.push("metadata = ?"),c.push(JSON.stringify(s))),void 0!==o&&(_.push("confidence = ?"),c.push(o)),void 0!==u&&(_.push("verified = ?"),c.push(u?1:0)),0===_.length)return i.NextResponse.json({error:"No fields to update"},{status:400});_.push("updated_at = CURRENT_TIMESTAMP"),c.push(r.id,t),n.Z.prepare(`
      UPDATE user_memories SET ${_.join(", ")} WHERE user_id = ? AND id = ?
    `).run(...c);let N=n.Z.prepare(`
      SELECT id, category, key_name, content, metadata, source_conversation_id, confidence, verified, created_at, updated_at
      FROM user_memories WHERE id = ?
    `).get(t);return i.NextResponse.json({memory:{...N,metadata:N.metadata?JSON.parse(N.metadata):{}}})}catch(e){return console.error("Memory update error:",e),i.NextResponse.json({error:"Failed to update memory"},{status:500})}}let R=new a.AppRouteRouteModule({definition:{kind:E.x.APP_ROUTE,page:"/api/memory/route",pathname:"/api/memory",filename:"route",bundlePath:"app/api/memory/route"},resolvedPagePath:"/mnt/data_ssd/CoreAI3D/web/app/api/memory/route.ts",nextConfigOutput:"standalone",userland:T}),{requestAsyncStorage:p,staticGenerationAsyncStorage:I,serverHooks:m}=R,A="/api/memory/route";function l(){return(0,s.patchFetch)({serverHooks:m,staticGenerationAsyncStorage:I})}},9178:(e,r,t)=>{t.d(r,{Gv:()=>n,RA:()=>d,WX:()=>u,c_:()=>o,so:()=>_});var T=t(2023),a=t.n(T),E=t(1482),s=t.n(E);let i=process.env.JWT_SECRET||"coreai3d-super-secret-change-in-production";function o(e){return a().hashSync(e,12)}function n(e,r){return a().compareSync(e,r)}function d(e){return s().sign(e,i,{expiresIn:"7d"})}function u(e){try{return s().verify(e,i)}catch{return null}}function _(e){return e&&e.startsWith("Bearer ")?e.substring(7):null}},2901:(e,r,t)=>{t.d(r,{Z:()=>d});let T=require("better-sqlite3");var a=t.n(T),E=t(1017);let s=require("fs"),i=(0,E.join)(process.cwd(),"data");(0,s.existsSync)(i)||(0,s.mkdirSync)(i,{recursive:!0});let o=(0,E.join)(i,"coreai3d.db"),n=new(a())(o);n.exec(`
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
`);let d=n}};var r=require("../../../webpack-runtime.js");r.C(e);var t=e=>r(r.s=e),T=r.X(0,[948,972,944],()=>t(5037));module.exports=T})();