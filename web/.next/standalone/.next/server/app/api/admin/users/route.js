"use strict";(()=>{var e={};e.id=628,e.ids=[628],e.modules={399:e=>{e.exports=require("next/dist/compiled/next-server/app-page.runtime.prod.js")},517:e=>{e.exports=require("next/dist/compiled/next-server/app-route.runtime.prod.js")},4300:e=>{e.exports=require("buffer")},6113:e=>{e.exports=require("crypto")},1017:e=>{e.exports=require("path")},2781:e=>{e.exports=require("stream")},3837:e=>{e.exports=require("util")},5105:(e,T,E)=>{E.r(T),E.d(T,{originalPathname:()=>R,patchFetch:()=>A,requestAsyncStorage:()=>N,routeModule:()=>u,serverHooks:()=>c,staticGenerationAsyncStorage:()=>I});var r={};E.r(r),E.d(r,{GET:()=>o,dynamic:()=>_});var t=E(9303),s=E(8716),a=E(670),i=E(7070),n=E(9178),d=E(2901);async function o(e){try{let T=function(e){let T=e.headers.get("authorization"),E=e.cookies.get("auth_token")?.value,r=(0,n.so)(T)||E;return r?(0,n.WX)(r):null}(e);if(!T||"admin"!==T.role)return i.NextResponse.json({error:"Admin access required"},{status:403});let E=d.Z.prepare(`
      SELECT id, email, role, name, avatar_url, created_at,
        (SELECT COUNT(*) FROM conversations WHERE user_id = users.id) as conversations_count,
        (SELECT COUNT(*) FROM beta_keys WHERE used_by = users.id) as keys_used
      FROM users
      ORDER BY created_at DESC
    `).all();return i.NextResponse.json({users:E})}catch(e){return console.error("Get users error:",e),i.NextResponse.json({error:"Failed to fetch users"},{status:500})}}let _="force-dynamic",u=new t.AppRouteRouteModule({definition:{kind:s.x.APP_ROUTE,page:"/api/admin/users/route",pathname:"/api/admin/users",filename:"route",bundlePath:"app/api/admin/users/route"},resolvedPagePath:"/mnt/data_ssd/CoreAI3D/web/app/api/admin/users/route.ts",nextConfigOutput:"standalone",userland:r}),{requestAsyncStorage:N,staticGenerationAsyncStorage:I,serverHooks:c}=u,R="/api/admin/users/route";function A(){return(0,a.patchFetch)({serverHooks:c,staticGenerationAsyncStorage:I})}},9178:(e,T,E)=>{E.d(T,{Gv:()=>d,RA:()=>o,WX:()=>_,c_:()=>n,so:()=>u});var r=E(2023),t=E.n(r),s=E(1482),a=E.n(s);let i=process.env.JWT_SECRET||"coreai3d-super-secret-change-in-production";function n(e){return t().hashSync(e,12)}function d(e,T){return t().compareSync(e,T)}function o(e){return a().sign(e,i,{expiresIn:"7d"})}function _(e){try{return a().verify(e,i)}catch{return null}}function u(e){return e&&e.startsWith("Bearer ")?e.substring(7):null}},2901:(e,T,E)=>{E.d(T,{Z:()=>o});let r=require("better-sqlite3");var t=E.n(r),s=E(1017);let a=require("fs"),i=(0,s.join)(process.cwd(),"data");(0,a.existsSync)(i)||(0,a.mkdirSync)(i,{recursive:!0});let n=(0,s.join)(i,"coreai3d.db"),d=new(t())(n);d.exec(`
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
`);let o=d}};var T=require("../../../../webpack-runtime.js");T.C(e);var E=e=>T(T.s=e),r=T.X(0,[948,972,944],()=>E(5105));module.exports=r})();