"use strict";(()=>{var e={};e.id=969,e.ids=[969],e.modules={399:e=>{e.exports=require("next/dist/compiled/next-server/app-page.runtime.prod.js")},517:e=>{e.exports=require("next/dist/compiled/next-server/app-route.runtime.prod.js")},4300:e=>{e.exports=require("buffer")},6113:e=>{e.exports=require("crypto")},1017:e=>{e.exports=require("path")},2781:e=>{e.exports=require("stream")},3837:e=>{e.exports=require("util")},3497:(e,T,E)=>{E.r(T),E.d(T,{originalPathname:()=>R,patchFetch:()=>A,requestAsyncStorage:()=>N,routeModule:()=>u,serverHooks:()=>c,staticGenerationAsyncStorage:()=>I});var r={};E.r(r),E.d(r,{POST:()=>_});var t=E(9303),a=E(8716),i=E(670),s=E(7070),n=E(9178),d=E(2901),o=E(9576);async function _(e){try{let T=function(e){let T=e.headers.get("authorization"),E=e.cookies.get("auth_token")?.value,r=(0,n.so)(T)||E;return r?(0,n.WX)(r):null}(e);if(!T)return s.NextResponse.json({error:"Unauthorized"},{status:401});let E=`ca3d_${(0,o.Z)().replace(/-/g,"")}`;return d.Z.prepare(`
      UPDATE users SET api_key = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?
    `).run(E,T.id),s.NextResponse.json({api_key:E})}catch(e){return console.error("Regenerate API key error:",e),s.NextResponse.json({error:"Failed to regenerate API key"},{status:500})}}let u=new t.AppRouteRouteModule({definition:{kind:a.x.APP_ROUTE,page:"/api/user/regenerate-api-key/route",pathname:"/api/user/regenerate-api-key",filename:"route",bundlePath:"app/api/user/regenerate-api-key/route"},resolvedPagePath:"/mnt/data_ssd/CoreAI3D/web/app/api/user/regenerate-api-key/route.ts",nextConfigOutput:"standalone",userland:r}),{requestAsyncStorage:N,staticGenerationAsyncStorage:I,serverHooks:c}=u,R="/api/user/regenerate-api-key/route";function A(){return(0,i.patchFetch)({serverHooks:c,staticGenerationAsyncStorage:I})}},9178:(e,T,E)=>{E.d(T,{Gv:()=>d,RA:()=>o,WX:()=>_,c_:()=>n,so:()=>u});var r=E(2023),t=E.n(r),a=E(1482),i=E.n(a);let s=process.env.JWT_SECRET||"coreai3d-super-secret-change-in-production";function n(e){return t().hashSync(e,12)}function d(e,T){return t().compareSync(e,T)}function o(e){return i().sign(e,s,{expiresIn:"7d"})}function _(e){try{return i().verify(e,s)}catch{return null}}function u(e){return e&&e.startsWith("Bearer ")?e.substring(7):null}},2901:(e,T,E)=>{E.d(T,{Z:()=>o});let r=require("better-sqlite3");var t=E.n(r),a=E(1017);let i=require("fs"),s=(0,a.join)(process.cwd(),"data");(0,i.existsSync)(s)||(0,i.mkdirSync)(s,{recursive:!0});let n=(0,a.join)(s,"coreai3d.db"),d=new(t())(n);d.exec(`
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
`);let o=d},9576:(e,T,E)=>{E.d(T,{Z:()=>d});var r=E(6113),t=E.n(r);let a={randomUUID:t().randomUUID},i=new Uint8Array(256),s=i.length,n=[];for(let e=0;e<256;++e)n.push((e+256).toString(16).slice(1));let d=function(e,T,E){if(a.randomUUID&&!T&&!e)return a.randomUUID();let r=(e=e||{}).random||(e.rng||function(){return s>i.length-16&&(t().randomFillSync(i),s=0),i.slice(s,s+=16)})();if(r[6]=15&r[6]|64,r[8]=63&r[8]|128,T){E=E||0;for(let e=0;e<16;++e)T[E+e]=r[e];return T}return function(e,T=0){return n[e[T+0]]+n[e[T+1]]+n[e[T+2]]+n[e[T+3]]+"-"+n[e[T+4]]+n[e[T+5]]+"-"+n[e[T+6]]+n[e[T+7]]+"-"+n[e[T+8]]+n[e[T+9]]+"-"+n[e[T+10]]+n[e[T+11]]+n[e[T+12]]+n[e[T+13]]+n[e[T+14]]+n[e[T+15]]}(r)}}};var T=require("../../../../webpack-runtime.js");T.C(e);var E=e=>T(T.s=e),r=T.X(0,[948,972,944],()=>E(3497));module.exports=r})();