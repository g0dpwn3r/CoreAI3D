"use strict";(()=>{var e={};e.id=591,e.ids=[591],e.modules={399:e=>{e.exports=require("next/dist/compiled/next-server/app-page.runtime.prod.js")},517:e=>{e.exports=require("next/dist/compiled/next-server/app-route.runtime.prod.js")},4300:e=>{e.exports=require("buffer")},6113:e=>{e.exports=require("crypto")},1017:e=>{e.exports=require("path")},2781:e=>{e.exports=require("stream")},3837:e=>{e.exports=require("util")},8728:(e,t,r)=>{r.r(t),r.d(t,{originalPathname:()=>A,patchFetch:()=>X,requestAsyncStorage:()=>p,routeModule:()=>R,serverHooks:()=>l,staticGenerationAsyncStorage:()=>I});var T={};r.r(T),r.d(T,{GET:()=>_,POST:()=>c,PUT:()=>N});var E=r(9303),a=r(8716),s=r(670),i=r(7070),n=r(9178),o=r(2901);function d(e){let t=e.headers.get("authorization"),r=e.cookies.get("auth_token")?.value,T=(0,n.so)(t)||r;return T?(0,n.WX)(T):null}function u(e){return e&&("admin"===e.role||e.email===process.env.COREAI3D_ADMIN_EMAIL)}async function _(e){try{if(!d(e))return i.NextResponse.json({error:"Unauthorized"},{status:401});let t=e.nextUrl.searchParams,r=t.get("q")||"",T=t.get("topic")||"",E=parseInt(t.get("limit")||"20",10),a="false"!==t.get("verified"),s=(r?o.Z.prepare(`
        SELECT id, topic, content, source_url, source_type, verified, retrieval_count, last_verified_at, metadata, created_at
        FROM knowledge_base
        WHERE (topic LIKE ? OR content LIKE ?) ${a?"AND verified = 1":""}
        ORDER BY retrieval_count DESC, created_at DESC LIMIT ?
      `).all(`%${r}%`,`%${r}%`,E):T?o.Z.prepare(`
        SELECT id, topic, content, source_url, source_type, verified, retrieval_count, last_verified_at, metadata, created_at
        FROM knowledge_base
        WHERE topic = ? ${a?"AND verified = 1":""}
        ORDER BY created_at DESC LIMIT ?
      `).all(T,E):o.Z.prepare(`
        SELECT id, topic, content, source_url, source_type, verified, retrieval_count, last_verified_at, metadata, created_at
        FROM knowledge_base
        ${a?"WHERE verified = 1":""}
        ORDER BY retrieval_count DESC, created_at DESC LIMIT ?
      `).all(E)).map(e=>({...e,metadata:e.metadata?JSON.parse(e.metadata):{}}));return i.NextResponse.json({entries:s})}catch(e){return console.error("Knowledge search error:",e),i.NextResponse.json({error:"Failed to search knowledge"},{status:500})}}async function c(e){try{let t=d(e);if(!t||!u(t))return i.NextResponse.json({error:"Admin access required"},{status:403});let{topic:r,content:T,source_url:E,source_type:a,verified:s,metadata:n}=await e.json();if(!r||!T)return i.NextResponse.json({error:"Topic and content are required"},{status:400});let _=o.Z.prepare(`
      INSERT INTO knowledge_base (topic, content, source_url, source_type, verified, metadata)
      VALUES (?, ?, ?, ?, ?, ?)
    `).run(r,T,E||null,a||"manual",s?1:0,n?JSON.stringify(n):"{}"),c=o.Z.prepare(`
      SELECT id, topic, content, source_url, source_type, verified, retrieval_count, last_verified_at, metadata, created_at
      FROM knowledge_base WHERE id = ?
    `).get(_.lastInsertRowid);return i.NextResponse.json({entry:{...c,metadata:c.metadata?JSON.parse(c.metadata):{}}},{status:201})}catch(e){return console.error("Knowledge create error:",e),i.NextResponse.json({error:"Failed to create knowledge entry"},{status:500})}}async function N(e){try{let t=d(e);if(!t||!u(t))return i.NextResponse.json({error:"Admin access required"},{status:403});let{id:r,topic:T,content:E,source_url:a,source_type:s,verified:n,metadata:_}=await e.json();if(!r)return i.NextResponse.json({error:"Knowledge ID is required"},{status:400});let c=[],N=[];if(void 0!==T&&(c.push("topic = ?"),N.push(T)),void 0!==E&&(c.push("content = ?"),N.push(E)),void 0!==a&&(c.push("source_url = ?"),N.push(a)),void 0!==s&&(c.push("source_type = ?"),N.push(s)),void 0!==n&&(c.push("verified = ?"),N.push(n?1:0),n&&c.push("last_verified_at = CURRENT_TIMESTAMP")),void 0!==_&&(c.push("metadata = ?"),N.push(JSON.stringify(_))),0===c.length)return i.NextResponse.json({error:"No fields to update"},{status:400});c.push("updated_at = CURRENT_TIMESTAMP"),N.push(r),o.Z.prepare(`
      UPDATE knowledge_base SET ${c.join(", ")} WHERE id = ?
    `).run(...N);let R=o.Z.prepare(`
      SELECT id, topic, content, source_url, source_type, verified, retrieval_count, last_verified_at, metadata, created_at
      FROM knowledge_base WHERE id = ?
    `).get(r);return i.NextResponse.json({entry:{...R,metadata:R.metadata?JSON.parse(R.metadata):{}}})}catch(e){return console.error("Knowledge update error:",e),i.NextResponse.json({error:"Failed to update knowledge"},{status:500})}}let R=new E.AppRouteRouteModule({definition:{kind:a.x.APP_ROUTE,page:"/api/knowledge/route",pathname:"/api/knowledge",filename:"route",bundlePath:"app/api/knowledge/route"},resolvedPagePath:"/mnt/data_ssd/CoreAI3D/web/app/api/knowledge/route.ts",nextConfigOutput:"standalone",userland:T}),{requestAsyncStorage:p,staticGenerationAsyncStorage:I,serverHooks:l}=R,A="/api/knowledge/route";function X(){return(0,s.patchFetch)({serverHooks:l,staticGenerationAsyncStorage:I})}},9178:(e,t,r)=>{r.d(t,{Gv:()=>o,RA:()=>d,WX:()=>u,c_:()=>n,so:()=>_});var T=r(2023),E=r.n(T),a=r(1482),s=r.n(a);let i=process.env.JWT_SECRET||"coreai3d-super-secret-change-in-production";function n(e){return E().hashSync(e,12)}function o(e,t){return E().compareSync(e,t)}function d(e){return s().sign(e,i,{expiresIn:"7d"})}function u(e){try{return s().verify(e,i)}catch{return null}}function _(e){return e&&e.startsWith("Bearer ")?e.substring(7):null}},2901:(e,t,r)=>{r.d(t,{Z:()=>d});let T=require("better-sqlite3");var E=r.n(T),a=r(1017);let s=require("fs"),i=(0,a.join)(process.cwd(),"data");(0,s.existsSync)(i)||(0,s.mkdirSync)(i,{recursive:!0});let n=(0,a.join)(i,"coreai3d.db"),o=new(E())(n);o.exec(`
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
`);let d=o}};var t=require("../../../webpack-runtime.js");t.C(e);var r=e=>t(t.s=e),T=t.X(0,[948,972,944],()=>r(8728));module.exports=T})();