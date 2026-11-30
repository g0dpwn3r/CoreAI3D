"use strict";(()=>{var e={};e.id=3,e.ids=[3],e.modules={399:e=>{e.exports=require("next/dist/compiled/next-server/app-page.runtime.prod.js")},517:e=>{e.exports=require("next/dist/compiled/next-server/app-route.runtime.prod.js")},4300:e=>{e.exports=require("buffer")},6113:e=>{e.exports=require("crypto")},1017:e=>{e.exports=require("path")},2781:e=>{e.exports=require("stream")},3837:e=>{e.exports=require("util")},2430:(e,T,E)=>{E.r(T),E.d(T,{originalPathname:()=>X,patchFetch:()=>S,requestAsyncStorage:()=>I,routeModule:()=>N,serverHooks:()=>A,staticGenerationAsyncStorage:()=>R});var r={};E.r(r),E.d(r,{GET:()=>_,POST:()=>c});var t=E(9303),s=E(8716),n=E(670),a=E(7070),i=E(9178),o=E(2901),d=E(9576);function u(e){let T=e.headers.get("authorization"),E=e.cookies.get("auth_token")?.value,r=(0,i.so)(T)||E;return r?(0,i.WX)(r):null}async function _(e){try{let T=u(e);if(!T)return a.NextResponse.json({error:"Unauthorized"},{status:401});let E=o.Z.prepare(`
      SELECT c.*, 
        (SELECT content FROM messages WHERE conversation_id = c.id ORDER BY created_at DESC LIMIT 1) as last_message,
        (SELECT COUNT(*) FROM messages WHERE conversation_id = c.id) as message_count
      FROM conversations c
      WHERE c.user_id = ?
      ORDER BY c.updated_at DESC
    `).all(T.id);return a.NextResponse.json({conversations:E})}catch(e){return console.error("Get conversations error:",e),a.NextResponse.json({error:"Failed to fetch conversations"},{status:500})}}async function c(e){try{let T=u(e);if(!T)return a.NextResponse.json({error:"Unauthorized"},{status:401});let{title:E,model:r}=await e.json(),t=(0,d.Z)();o.Z.prepare(`
      INSERT INTO conversations (id, user_id, title, model)
      VALUES (?, ?, ?, ?)
    `).run(t,T.id,E||"New Chat",r||"coreai3d");let s=o.Z.prepare("SELECT * FROM conversations WHERE id = ?").get(t);return a.NextResponse.json({conversation:s})}catch(e){return console.error("Create conversation error:",e),a.NextResponse.json({error:"Failed to create conversation"},{status:500})}}let N=new t.AppRouteRouteModule({definition:{kind:s.x.APP_ROUTE,page:"/api/conversations/route",pathname:"/api/conversations",filename:"route",bundlePath:"app/api/conversations/route"},resolvedPagePath:"/mnt/data_ssd/CoreAI3D/web/app/api/conversations/route.ts",nextConfigOutput:"standalone",userland:r}),{requestAsyncStorage:I,staticGenerationAsyncStorage:R,serverHooks:A}=N,X="/api/conversations/route";function S(){return(0,n.patchFetch)({serverHooks:A,staticGenerationAsyncStorage:R})}},9178:(e,T,E)=>{E.d(T,{Gv:()=>o,RA:()=>d,WX:()=>u,c_:()=>i,so:()=>_});var r=E(2023),t=E.n(r),s=E(1482),n=E.n(s);let a=process.env.JWT_SECRET||"coreai3d-super-secret-change-in-production";function i(e){return t().hashSync(e,12)}function o(e,T){return t().compareSync(e,T)}function d(e){return n().sign(e,a,{expiresIn:"7d"})}function u(e){try{return n().verify(e,a)}catch{return null}}function _(e){return e&&e.startsWith("Bearer ")?e.substring(7):null}},2901:(e,T,E)=>{E.d(T,{Z:()=>d});let r=require("better-sqlite3");var t=E.n(r),s=E(1017);let n=require("fs"),a=(0,s.join)(process.cwd(),"data");(0,n.existsSync)(a)||(0,n.mkdirSync)(a,{recursive:!0});let i=(0,s.join)(a,"coreai3d.db"),o=new(t())(i);o.exec(`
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
`);let d=o},9576:(e,T,E)=>{E.d(T,{Z:()=>o});var r=E(6113),t=E.n(r);let s={randomUUID:t().randomUUID},n=new Uint8Array(256),a=n.length,i=[];for(let e=0;e<256;++e)i.push((e+256).toString(16).slice(1));let o=function(e,T,E){if(s.randomUUID&&!T&&!e)return s.randomUUID();let r=(e=e||{}).random||(e.rng||function(){return a>n.length-16&&(t().randomFillSync(n),a=0),n.slice(a,a+=16)})();if(r[6]=15&r[6]|64,r[8]=63&r[8]|128,T){E=E||0;for(let e=0;e<16;++e)T[E+e]=r[e];return T}return function(e,T=0){return i[e[T+0]]+i[e[T+1]]+i[e[T+2]]+i[e[T+3]]+"-"+i[e[T+4]]+i[e[T+5]]+"-"+i[e[T+6]]+i[e[T+7]]+"-"+i[e[T+8]]+i[e[T+9]]+"-"+i[e[T+10]]+i[e[T+11]]+i[e[T+12]]+i[e[T+13]]+i[e[T+14]]+i[e[T+15]]}(r)}}};var T=require("../../../webpack-runtime.js");T.C(e);var E=e=>T(T.s=e),r=T.X(0,[948,972,944],()=>E(2430));module.exports=r})();