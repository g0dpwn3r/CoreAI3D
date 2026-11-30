"use strict";(()=>{var e={};e.id=669,e.ids=[669],e.modules={399:e=>{e.exports=require("next/dist/compiled/next-server/app-page.runtime.prod.js")},517:e=>{e.exports=require("next/dist/compiled/next-server/app-route.runtime.prod.js")},4300:e=>{e.exports=require("buffer")},6113:e=>{e.exports=require("crypto")},1017:e=>{e.exports=require("path")},2781:e=>{e.exports=require("stream")},3837:e=>{e.exports=require("util")},5837:(e,T,E)=>{E.r(T),E.d(T,{originalPathname:()=>I,patchFetch:()=>R,requestAsyncStorage:()=>N,routeModule:()=>c,serverHooks:()=>p,staticGenerationAsyncStorage:()=>l});var t={};E.r(t),E.d(t,{GET:()=>_,POST:()=>u});var r=E(9303),s=E(8716),a=E(670),n=E(7070),i=E(9178),d=E(2901);function o(e){let T=e.headers.get("authorization"),E=e.cookies.get("auth_token")?.value,t=(0,i.so)(T)||E;return t?(0,i.WX)(t):null}async function _(e){try{if(!o(e))return n.NextResponse.json({error:"Unauthorized"},{status:401});let T=e.nextUrl.searchParams,E=T.get("q")||"",t=T.get("language")||"",r=parseInt(T.get("limit")||"20",10),s=(E&&t?d.Z.prepare(`
        SELECT id, file_path, file_type, language, summary, symbols, dependencies, last_indexed, content_hash
        FROM project_index
        WHERE (file_path LIKE ? OR summary LIKE ?) AND language = ?
        ORDER BY last_indexed DESC LIMIT ?
      `).all(`%${E}%`,`%${E}%`,t,r):E?d.Z.prepare(`
        SELECT id, file_path, file_type, language, summary, symbols, dependencies, last_indexed, content_hash
        FROM project_index
        WHERE file_path LIKE ? OR summary LIKE ?
        ORDER BY last_indexed DESC LIMIT ?
      `).all(`%${E}%`,`%${E}%`,r):t?d.Z.prepare(`
        SELECT id, file_path, file_type, language, summary, symbols, dependencies, last_indexed, content_hash
        FROM project_index
        WHERE language = ?
        ORDER BY file_path LIMIT ?
      `).all(t,r):d.Z.prepare(`
        SELECT id, file_path, file_type, language, summary, symbols, dependencies, last_indexed, content_hash
        FROM project_index
        ORDER BY last_indexed DESC LIMIT ?
      `).all(r)).map(e=>({...e,symbols:e.symbols?JSON.parse(e.symbols):[],dependencies:e.dependencies?JSON.parse(e.dependencies):[]}));return n.NextResponse.json({entries:s})}catch(e){return console.error("Project index search error:",e),n.NextResponse.json({error:"Failed to search project index"},{status:500})}}async function u(e){try{let T=o(e);if(!T||!(T&&("admin"===T.role||T.email===process.env.COREAI3D_ADMIN_EMAIL)))return n.NextResponse.json({error:"Admin access required"},{status:403});let{file_path:E,file_type:t,language:r,summary:s,symbols:a,dependencies:i,content_hash:_}=await e.json();if(!E)return n.NextResponse.json({error:"file_path is required"},{status:400});d.Z.prepare(`
      INSERT INTO project_index (file_path, file_type, language, summary, symbols, dependencies, content_hash)
      VALUES (?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(file_path) DO UPDATE SET
        file_type = excluded.file_type,
        language = excluded.language,
        summary = excluded.summary,
        symbols = excluded.symbols,
        dependencies = excluded.dependencies,
        last_indexed = CURRENT_TIMESTAMP,
        content_hash = excluded.content_hash
    `).run(E,t||null,r||null,s||null,a?JSON.stringify(a):"[]",i?JSON.stringify(i):"[]",_||null);let u=d.Z.prepare(`
      SELECT id, file_path, file_type, language, summary, symbols, dependencies, last_indexed, content_hash
      FROM project_index WHERE file_path = ?
    `).get(E);return n.NextResponse.json({entry:{...u,symbols:u.symbols?JSON.parse(u.symbols):[],dependencies:u.dependencies?JSON.parse(u.dependencies):[]}},{status:201})}catch(e){return console.error("Project index create error:",e),n.NextResponse.json({error:"Failed to create project index entry"},{status:500})}}let c=new r.AppRouteRouteModule({definition:{kind:s.x.APP_ROUTE,page:"/api/project-index/route",pathname:"/api/project-index",filename:"route",bundlePath:"app/api/project-index/route"},resolvedPagePath:"/mnt/data_ssd/CoreAI3D/web/app/api/project-index/route.ts",nextConfigOutput:"standalone",userland:t}),{requestAsyncStorage:N,staticGenerationAsyncStorage:l,serverHooks:p}=c,I="/api/project-index/route";function R(){return(0,a.patchFetch)({serverHooks:p,staticGenerationAsyncStorage:l})}},9178:(e,T,E)=>{E.d(T,{Gv:()=>d,RA:()=>o,WX:()=>_,c_:()=>i,so:()=>u});var t=E(2023),r=E.n(t),s=E(1482),a=E.n(s);let n=process.env.JWT_SECRET||"coreai3d-super-secret-change-in-production";function i(e){return r().hashSync(e,12)}function d(e,T){return r().compareSync(e,T)}function o(e){return a().sign(e,n,{expiresIn:"7d"})}function _(e){try{return a().verify(e,n)}catch{return null}}function u(e){return e&&e.startsWith("Bearer ")?e.substring(7):null}},2901:(e,T,E)=>{E.d(T,{Z:()=>o});let t=require("better-sqlite3");var r=E.n(t),s=E(1017);let a=require("fs"),n=(0,s.join)(process.cwd(),"data");(0,a.existsSync)(n)||(0,a.mkdirSync)(n,{recursive:!0});let i=(0,s.join)(n,"coreai3d.db"),d=new(r())(i);d.exec(`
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
`);let o=d}};var T=require("../../../webpack-runtime.js");T.C(e);var E=e=>T(T.s=e),t=T.X(0,[948,972,944],()=>E(5837));module.exports=t})();