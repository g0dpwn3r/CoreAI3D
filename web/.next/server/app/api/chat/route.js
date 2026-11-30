"use strict";(()=>{var e={};e.id=744,e.ids=[744],e.modules={399:e=>{e.exports=require("next/dist/compiled/next-server/app-page.runtime.prod.js")},517:e=>{e.exports=require("next/dist/compiled/next-server/app-route.runtime.prod.js")},4300:e=>{e.exports=require("buffer")},6113:e=>{e.exports=require("crypto")},1017:e=>{e.exports=require("path")},2781:e=>{e.exports=require("stream")},3837:e=>{e.exports=require("util")},335:(e,t,r)=>{r.r(t),r.d(t,{originalPathname:()=>I,patchFetch:()=>p,requestAsyncStorage:()=>N,routeModule:()=>c,serverHooks:()=>l,staticGenerationAsyncStorage:()=>_});var n={};r.r(n),r.d(n,{POST:()=>u});var T=r(9303),i=r(8716),E=r(670),a=r(7070),o=r(9178),s=r(2901),d=r(9576);async function u(e){try{let t=function(e){let t=e.headers.get("authorization"),r=e.cookies.get("auth_token")?.value,n=(0,o.so)(t)||r;return n?(0,o.WX)(n):null}(e);if(!t)return a.NextResponse.json({error:"Unauthorized"},{status:401});let{message:r,model:n,conversation_id:T,files:i}=await e.json();if(!r||!r.trim())return a.NextResponse.json({error:"Message is required"},{status:400});let E=T;if(!E){E=(0,d.Z)();let e=function(e){if(!e||0===e.trim().length)return null;let t=e.trim(),r=t;for(let e of[/^(hi|hello|hey|greetings|howdy)(\s+[\w]+){0,3}/i,/^(good (morning|afternoon|evening)){1}/i,/^(hallo|hoi|goedemorgen|goedaag|goedenavond|dag)(\s+[\w]+){0,3}/i])r=r.replace(e,"").trim();let n=["the","a","an","and","or","but","is","are","was","were","be","been","have","has","had","do","does","did","will","would","could","should","may","might","must","this","that","these","those","i","me","my","we","us","our","you","your","it","its","they","them","their","de","het","een","en","of","maar","of","is","zijn","was","were","hebben","heeft","had","doen","doe","gedaan","ik","mijn","wij","ons","jij","jouw","u","uwer","het","zij","hun","hun"],T=r.split(/\s+/),i=[];if(T.forEach((e,t)=>{let r=e.toLowerCase();if(n.includes(r)){let r=T[t-1]?.toLowerCase(),n=T[t+1]?.toLowerCase();(!r||!n||/[A-Z]/.test(r[0])||/[A-Z]/.test(n[0]))&&i.push(e);return}i.push(e)}),(0===(r=i.join(" ").trim()).length||r===t.toLowerCase())&&(r=t),r.split(/\s+/).length>8){let e=r.split(/\s+/);r=e.slice(0,8).join(" ")+(e.length>8?"...":"")}return 0===(r=r.replace(/^["']|["']$/g,"").trim()).length?null:r}(r)||r.substring(0,50)+(r.length>50?"...":"");s.Z.prepare(`
        INSERT INTO conversations (id, user_id, title, model)
        VALUES (?, ?, ?, ?)
      `).run(E,t.id,e,n||"coreai3d")}s.Z.prepare(`
      INSERT INTO messages (id, conversation_id, role, content)
      VALUES (?, ?, 'user', ?)
    `).run((0,d.Z)(),E,r);let u=new TextEncoder,c=new ReadableStream({async start(e){try{let T=process.env.COREAI3D_API_URL||"http://coreai3d:8080",a=await fetch(`${T}/api/chat`,{method:"POST",headers:{"Content-Type":"application/json",Authorization:`Bearer ${t.id}`},body:JSON.stringify({message:r,model:n||"coreai3d",conversation_id:E,files:i||[],stream:!0})});if(!a.ok)throw Error(`Backend error: ${a.status}`);let o=a.body?.getReader();if(!o)throw Error("No response body");let c="",N=!0;e.enqueue(u.encode(`data: ${JSON.stringify({type:"thinking",conversation_id:E})}

`));let _=[];for(;;){let{done:t,value:r}=await o.read();if(t)break;let n=new TextDecoder().decode(r);for(let t of(_.push(n),n.split("\n").filter(e=>e.trim())))if(t.startsWith("data: ")){let r=t.substring(6);try{let t=JSON.parse(r);if("thinking"===t.type&&N)continue;"token"===t.type||t.content?(N&&(N=!1,e.enqueue(u.encode(`data: ${JSON.stringify({type:"generating"})}

`))),c+=t.content||t.token||"",e.enqueue(u.encode(`data: ${JSON.stringify({type:"token",content:t.content||t.token})}

`))):"done"===t.type&&e.enqueue(u.encode(`data: ${JSON.stringify({type:"done",conversation_id:E})}

`))}catch{N&&(N=!1,e.enqueue(u.encode(`data: ${JSON.stringify({type:"generating"})}

`))),c+=r,e.enqueue(u.encode(`data: ${JSON.stringify({type:"token",content:r})}

`))}}}if(!c&&_.length>0){let t=_.join("");try{let r=JSON.parse(t),n="";r.response?n=r.response:r.message&&(n=r.message),n&&(N&&(N=!1,e.enqueue(u.encode(`data: ${JSON.stringify({type:"generating"})}

`))),e.enqueue(u.encode(`data: ${JSON.stringify({type:"token",content:n})}

`)),c=n)}catch{}}c&&(e.enqueue(u.encode(`data: ${JSON.stringify({type:"done",conversation_id:E})}

`)),s.Z.prepare(`
              INSERT INTO messages (id, conversation_id, role, content)
              VALUES (?, ?, 'assistant', ?)
            `).run((0,d.Z)(),E,c),s.Z.prepare(`
              UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?
            `).run(E))}catch(t){console.error("Chat stream error:",t),e.enqueue(u.encode(`data: ${JSON.stringify({type:"error",error:"Failed to get response from AI"})}

`))}finally{e.close()}}});return new Response(c,{headers:{"Content-Type":"text/event-stream","Cache-Control":"no-cache",Connection:"keep-alive"}})}catch(e){return console.error("Chat error:",e),a.NextResponse.json({error:"Chat failed"},{status:500})}}let c=new T.AppRouteRouteModule({definition:{kind:i.x.APP_ROUTE,page:"/api/chat/route",pathname:"/api/chat",filename:"route",bundlePath:"app/api/chat/route"},resolvedPagePath:"/mnt/data_ssd/CoreAI3D/web/app/api/chat/route.ts",nextConfigOutput:"standalone",userland:n}),{requestAsyncStorage:N,staticGenerationAsyncStorage:_,serverHooks:l}=c,I="/api/chat/route";function p(){return(0,E.patchFetch)({serverHooks:l,staticGenerationAsyncStorage:_})}},9178:(e,t,r)=>{r.d(t,{Gv:()=>s,RA:()=>d,WX:()=>u,c_:()=>o,so:()=>c});var n=r(2023),T=r.n(n),i=r(1482),E=r.n(i);let a=process.env.JWT_SECRET||"coreai3d-super-secret-change-in-production";function o(e){return T().hashSync(e,12)}function s(e,t){return T().compareSync(e,t)}function d(e){return E().sign(e,a,{expiresIn:"7d"})}function u(e){try{return E().verify(e,a)}catch{return null}}function c(e){return e&&e.startsWith("Bearer ")?e.substring(7):null}},2901:(e,t,r)=>{r.d(t,{Z:()=>d});let n=require("better-sqlite3");var T=r.n(n),i=r(1017);let E=require("fs"),a=(0,i.join)(process.cwd(),"data");(0,E.existsSync)(a)||(0,E.mkdirSync)(a,{recursive:!0});let o=(0,i.join)(a,"coreai3d.db"),s=new(T())(o);s.exec(`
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
`);let d=s},9576:(e,t,r)=>{r.d(t,{Z:()=>s});var n=r(6113),T=r.n(n);let i={randomUUID:T().randomUUID},E=new Uint8Array(256),a=E.length,o=[];for(let e=0;e<256;++e)o.push((e+256).toString(16).slice(1));let s=function(e,t,r){if(i.randomUUID&&!t&&!e)return i.randomUUID();let n=(e=e||{}).random||(e.rng||function(){return a>E.length-16&&(T().randomFillSync(E),a=0),E.slice(a,a+=16)})();if(n[6]=15&n[6]|64,n[8]=63&n[8]|128,t){r=r||0;for(let e=0;e<16;++e)t[r+e]=n[e];return t}return function(e,t=0){return o[e[t+0]]+o[e[t+1]]+o[e[t+2]]+o[e[t+3]]+"-"+o[e[t+4]]+o[e[t+5]]+"-"+o[e[t+6]]+o[e[t+7]]+"-"+o[e[t+8]]+o[e[t+9]]+"-"+o[e[t+10]]+o[e[t+11]]+o[e[t+12]]+o[e[t+13]]+o[e[t+14]]+o[e[t+15]]}(n)}}};var t=require("../../../webpack-runtime.js");t.C(e);var r=e=>t(t.s=e),n=t.X(0,[948,972,944],()=>r(335));module.exports=n})();