"use strict";(()=>{var e={};e.id=603,e.ids=[603],e.modules={399:e=>{e.exports=require("next/dist/compiled/next-server/app-page.runtime.prod.js")},517:e=>{e.exports=require("next/dist/compiled/next-server/app-route.runtime.prod.js")},4300:e=>{e.exports=require("buffer")},6113:e=>{e.exports=require("crypto")},1017:e=>{e.exports=require("path")},2781:e=>{e.exports=require("stream")},3837:e=>{e.exports=require("util")},1727:(e,t,T)=>{T.r(t),T.d(t,{originalPathname:()=>p,patchFetch:()=>A,requestAsyncStorage:()=>N,routeModule:()=>c,serverHooks:()=>R,staticGenerationAsyncStorage:()=>I});var r={};T.r(r),T.d(r,{GET:()=>u,PUT:()=>_});var E=T(9303),i=T(8716),a=T(670),n=T(7070),s=T(9178),d=T(2901);function o(e){let t=e.headers.get("authorization"),T=e.cookies.get("auth_token")?.value,r=(0,s.so)(t)||T;return r?(0,s.WX)(r):null}async function u(e){try{if(!o(e))return n.NextResponse.json({error:"Unauthorized"},{status:401});let t=d.Z.prepare(`
      SELECT full_name, role, project, website, github, description, updated_by, created_at, updated_at
      FROM creator_identity
      ORDER BY id DESC LIMIT 1
    `).get();if(!t)return n.NextResponse.json({identity:{full_name:"Carlon van Spijker",role:"Creator and founder",project:"CoreAI3D",website:"https://coreai3d.nl",github:"https://github.com/g0dpwn3r/CoreAI3D",description:"Carlon van Spijker is the creator, founder and primary owner of CoreAI3D.",updated_by:null,created_at:null,updated_at:null}});return n.NextResponse.json({identity:t})}catch(e){return console.error("Creator identity get error:",e),n.NextResponse.json({error:"Failed to get creator identity"},{status:500})}}async function _(e){try{let t=o(e);if(!t||!(t&&("admin"===t.role||t.email===process.env.COREAI3D_ADMIN_EMAIL)))return n.NextResponse.json({error:"Admin access required"},{status:403});let{full_name:T,role:r,project:E,website:i,github:a,description:s}=await e.json();if(!T||!r||!E)return n.NextResponse.json({error:"full_name, role, and project are required"},{status:400});let u=d.Z.prepare("SELECT id FROM creator_identity ORDER BY id DESC LIMIT 1").get();u?d.Z.prepare(`
        UPDATE creator_identity SET
          full_name = ?, role = ?, project = ?, website = ?, github = ?, description = ?, updated_by = ?, updated_at = CURRENT_TIMESTAMP
        WHERE id = ?
      `).run(T,r,E,i||null,a||null,s||null,t.id,u.id):d.Z.prepare(`
        INSERT INTO creator_identity (full_name, role, project, website, github, description, updated_by)
        VALUES (?, ?, ?, ?, ?, ?, ?)
      `).run(T,r,E,i||null,a||null,s||null,t.id);let _=d.Z.prepare(`
      SELECT full_name, role, project, website, github, description, updated_by, created_at, updated_at
      FROM creator_identity
      ORDER BY id DESC LIMIT 1
    `).get();return n.NextResponse.json({identity:_})}catch(e){return console.error("Creator identity update error:",e),n.NextResponse.json({error:"Failed to update creator identity"},{status:500})}}let c=new E.AppRouteRouteModule({definition:{kind:i.x.APP_ROUTE,page:"/api/creator-identity/route",pathname:"/api/creator-identity",filename:"route",bundlePath:"app/api/creator-identity/route"},resolvedPagePath:"/mnt/data_ssd/CoreAI3D/web/app/api/creator-identity/route.ts",nextConfigOutput:"standalone",userland:r}),{requestAsyncStorage:N,staticGenerationAsyncStorage:I,serverHooks:R}=c,p="/api/creator-identity/route";function A(){return(0,a.patchFetch)({serverHooks:R,staticGenerationAsyncStorage:I})}},9178:(e,t,T)=>{T.d(t,{Gv:()=>d,RA:()=>o,WX:()=>u,c_:()=>s,so:()=>_});var r=T(2023),E=T.n(r),i=T(1482),a=T.n(i);let n=process.env.JWT_SECRET||"coreai3d-super-secret-change-in-production";function s(e){return E().hashSync(e,12)}function d(e,t){return E().compareSync(e,t)}function o(e){return a().sign(e,n,{expiresIn:"7d"})}function u(e){try{return a().verify(e,n)}catch{return null}}function _(e){return e&&e.startsWith("Bearer ")?e.substring(7):null}},2901:(e,t,T)=>{T.d(t,{Z:()=>o});let r=require("better-sqlite3");var E=T.n(r),i=T(1017);let a=require("fs"),n=(0,i.join)(process.cwd(),"data");(0,a.existsSync)(n)||(0,a.mkdirSync)(n,{recursive:!0});let s=(0,i.join)(n,"coreai3d.db"),d=new(E())(s);d.exec(`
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
`);let o=d}};var t=require("../../../webpack-runtime.js");t.C(e);var T=e=>t(t.s=e),r=t.X(0,[948,972,944],()=>T(1727));module.exports=r})();