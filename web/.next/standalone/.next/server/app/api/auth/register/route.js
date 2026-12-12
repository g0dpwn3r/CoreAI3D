"use strict";(()=>{var e={};e.id=2,e.ids=[2],e.modules={399:e=>{e.exports=require("next/dist/compiled/next-server/app-page.runtime.prod.js")},517:e=>{e.exports=require("next/dist/compiled/next-server/app-route.runtime.prod.js")},4300:e=>{e.exports=require("buffer")},6113:e=>{e.exports=require("crypto")},1017:e=>{e.exports=require("path")},2781:e=>{e.exports=require("stream")},3837:e=>{e.exports=require("util")},5680:(e,r,T)=>{T.r(r),T.d(r,{originalPathname:()=>l,patchFetch:()=>p,requestAsyncStorage:()=>R,routeModule:()=>I,serverHooks:()=>X,staticGenerationAsyncStorage:()=>A});var t={};T.r(t),T.d(t,{POST:()=>c});var E=T(9303),a=T(8716),s=T(670),i=T(7070),n=T(2901),o=T(9178),d=T(9576);let u=process.env.COREAI3D_API_URL||"http://coreai3d:8080";async function _(e){try{let r=await fetch(`${u}/api/v1/beta/validate`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({key:e})});return await r.json()}catch(e){return console.error("Beta key validation error:",e),{valid:!1,error:"Validation service unavailable"}}}async function N(e,r){try{let T=await fetch(`${u}/api/v1/beta/use`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({key:e,user_id:r})}),t=await T.json();return!0===t.success}catch(e){return console.error("Beta key usage error:",e),!1}}async function c(e){try{let{email:r,password:T,beta_key:t}=await e.json();if(!r||!T)return i.NextResponse.json({error:"Email and password are required"},{status:400});if(!t)return i.NextResponse.json({error:"Beta key is required for registration"},{status:400});let E=await _(t);if(!E.valid)return i.NextResponse.json({error:E.error},{status:400});if(n.Z.prepare("SELECT id FROM users WHERE email = ?").get(r))return i.NextResponse.json({error:"Email already registered"},{status:400});let a=(0,d.Z)(),s=(0,o.c_)(T),u=`ca3d_${(0,d.Z)().replace(/-/g,"")}`;n.Z.prepare(`
      INSERT INTO users (id, email, password_hash, api_key, role)
      VALUES (?, ?, ?, ?, 'user')
    `).run(a,r,s,u),await N(t,a)||console.warn("Failed to mark beta key as used in backend, but user created");let c=(0,o.RA)({id:a,email:r,role:"user"}),I=i.NextResponse.json({user:{id:a,email:r,role:"user"},token:c});return I.cookies.set("auth_token",c,{httpOnly:!0,secure:!0,sameSite:"lax",maxAge:604800,path:"/"}),I}catch(e){return console.error("Registration error:",e),i.NextResponse.json({error:"Registration failed"},{status:500})}}let I=new E.AppRouteRouteModule({definition:{kind:a.x.APP_ROUTE,page:"/api/auth/register/route",pathname:"/api/auth/register",filename:"route",bundlePath:"app/api/auth/register/route"},resolvedPagePath:"/mnt/data_ssd/CoreAI3D/web/app/api/auth/register/route.ts",nextConfigOutput:"standalone",userland:t}),{requestAsyncStorage:R,staticGenerationAsyncStorage:A,serverHooks:X}=I,l="/api/auth/register/route";function p(){return(0,s.patchFetch)({serverHooks:X,staticGenerationAsyncStorage:A})}},9178:(e,r,T)=>{T.d(r,{Gv:()=>o,RA:()=>d,WX:()=>u,c_:()=>n,so:()=>_});var t=T(2023),E=T.n(t),a=T(1482),s=T.n(a);let i=process.env.JWT_SECRET||"coreai3d-super-secret-change-in-production";function n(e){return E().hashSync(e,12)}function o(e,r){return E().compareSync(e,r)}function d(e){return s().sign(e,i,{expiresIn:"7d"})}function u(e){try{return s().verify(e,i)}catch{return null}}function _(e){return e&&e.startsWith("Bearer ")?e.substring(7):null}},2901:(e,r,T)=>{T.d(r,{Z:()=>d});let t=require("better-sqlite3");var E=T.n(t),a=T(1017);let s=require("fs"),i=(0,a.join)(process.cwd(),"data");(0,s.existsSync)(i)||(0,s.mkdirSync)(i,{recursive:!0});let n=(0,a.join)(i,"coreai3d.db"),o=new(E())(n);o.exec(`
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
`);let d=o},9576:(e,r,T)=>{T.d(r,{Z:()=>o});var t=T(6113),E=T.n(t);let a={randomUUID:E().randomUUID},s=new Uint8Array(256),i=s.length,n=[];for(let e=0;e<256;++e)n.push((e+256).toString(16).slice(1));let o=function(e,r,T){if(a.randomUUID&&!r&&!e)return a.randomUUID();let t=(e=e||{}).random||(e.rng||function(){return i>s.length-16&&(E().randomFillSync(s),i=0),s.slice(i,i+=16)})();if(t[6]=15&t[6]|64,t[8]=63&t[8]|128,r){T=T||0;for(let e=0;e<16;++e)r[T+e]=t[e];return r}return function(e,r=0){return n[e[r+0]]+n[e[r+1]]+n[e[r+2]]+n[e[r+3]]+"-"+n[e[r+4]]+n[e[r+5]]+"-"+n[e[r+6]]+n[e[r+7]]+"-"+n[e[r+8]]+n[e[r+9]]+"-"+n[e[r+10]]+n[e[r+11]]+n[e[r+12]]+n[e[r+13]]+n[e[r+14]]+n[e[r+15]]}(t)}}};var r=require("../../../../webpack-runtime.js");r.C(e);var T=e=>r(r.s=e),t=r.X(0,[948,972,944],()=>T(5680));module.exports=t})();