const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const esc=t=>String(t??"").replace(/[<&>"']/g,c=>({"<":"&lt;","&":"&amp;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
let KEY="";  // admin key, in-memory only (never persisted) — lost on reload by design
async function j(u,opts){
  opts=opts||{}; opts.headers=Object.assign({},opts.headers);
  if(KEY) opts.headers["X-API-Key"]=KEY;
  if(opts.body){opts.headers["Content-Type"]="application/json";}
  const sent=KEY,r=await fetch(u,opts);
  const body=await r.text();
  // an expired or revoked key on an unlocked console: back to the unlock screen, not a console that says "admin" while every call fails
  if(r.status===401&&sent&&sent===KEY&&$("#keybar").hidden)lockConsole();   // only for the key in use now
  // the key changed or the console locked while this was in flight: the reply never arrives, so no caller
  // renders it, alerts it or writes a status for it
  if(sent!==KEY)return new Promise(()=>{});
  if(!r.ok){let d;try{d=JSON.parse(body).detail}catch(e){d=body}
    const err=new Error((d||r.statusText)); err.status=r.status; throw err;}
  return body?JSON.parse(body):{};
}
// ---- excerpts without Markdown, one rule for Browse, Search and the map ----
// emphasis marks go only where they wrap text (*a*, **a**, _a_, ~~a~~, `a`): created_at, 2*3*4, a_b and __init__ stay
// as written, and text inside `code` keeps its marks. A span is at most 200 characters, so long lines stay linear.
const EMPH=/(^|[^\p{L}\p{N}_*~\\])(\*\*|__|\*|_|~~)(?=\S)([^\n]{0,199}?[^\s\\])\2(?![\p{L}\p{N}_])/gu;
const keepEmph=(m,pre,mark,body)=>mark==="__"&&/^\w+$/.test(body)?m:pre+body;   // __init__ is a name, not bold
function unwrap(s){
  // code spans step aside as placeholders, so emphasis around them still goes and marks inside them stay
  const code=[];s=s.replace(/`([^`\n]+)`/g,(m,c)=>"\uE000"+(code.push(c)-1)+"\uE001");
  for(let k=0;k<3;k++){const t=s.replace(EMPH,keepEmph);if(t===s)break;s=t;}
  return s.replace(/\uE000(\d+)\uE001/g,(m,i)=>code[i]);
}
// no leading "# ", no [[ ]], no link or image syntax, no HTML tags, no fences
const plain=s=>String(s??"").replace(/^\s*(```|~~~).*$/gm,"").replace(/<(https?:\/\/[^\s<>]+)>/g,"$1")
  .replace(/<(?:br|hr|div|li|tr|h[1-6]|blockquote|table)(?:\s[^<>\n]*)?\/?>|<p\s[^<>\n]*>|<\/(?:p|div|li|tr|h[1-6]|blockquote|table)\s*>/gi," ")   // block breaks become spaces
  // HTML tags; a one-letter name right after a letter or digit in any script is a generic type (Vec<A>), not a tag
  .replace(/(?:(?<![\p{L}\p{N}_])<(?:a|b|i|u|s|p)(?:\s[^<>\n]*)?\/?>|<(?:em|strong|br|hr|div|span|code|pre|ul|ol|li|h[1-6]|img|sup|sub|small|mark|kbd|blockquote|table|thead|tbody|tr|td|th|details|summary)(?:\s[^<>\n]*)?\/?>|<\/(?:a|b|i|u|s|p|em|strong|br|hr|div|span|code|pre|ul|ol|li|h[1-6]|img|sup|sub|small|mark|kbd|blockquote|table|thead|tbody|tr|td|th|details|summary)\s*>)/giu,"")
  .replace(/!\[([^\]]*)\]\([^)]*\)/g,"$1").replace(/\[\[([^\]|]*)\|?([^\]]*)\]\]/g,(m,a,b)=>b||a).replace(/\[([^\]]*)\]\([^)]*\)/g,"$1")
  .replace(/^\s*#{1,6}\s+/gm,"").replace(/^\s*>\s?/gm,"").replace(/^\s*(?:[-*+]|\d+[.)])\s+/gm,"")
  // emphasis marks go, except inside URLs; a URL ends before closing marks and punctuation
  .split(/(https?:\/\/[^\s<>]*[^\s<>*_~`.,;:!?)\]])/).map((part,i)=>i%2?part:unwrap(part)).join("").replace(/\s+/g," ").trim();
// A memory's first Markdown heading is its title; the rest is the body. #tags in the body are pulled out for chips.
function excerpt(s){
  const lines=String(s??"").split("\n");let i=0;while(i<lines.length&&!lines[i].trim())i++;
  const h=i<lines.length&&/^\s*#{1,6}\s+\S/.test(lines[i]);
  const title=h?plain(lines[i]):"",rest=h?lines.slice(i+1).join("\n"):String(s??"");
  const tags=[],text=plain(rest);const body=text.replace(/(^|\s)#(\p{L}[\p{L}\p{M}\p{N}_\-/]*)/gu,(m,pre,t)=>{tags.push(t);return pre;}).replace(/\s+/g," ").trim();
  return {title,body,tags,text};
}
// one line: "Title · text" (Browse rows, map labels)
function excerptLine(s){const x=excerpt(s);return x.title?x.title+(x.text?" · "+x.text:""):x.text;}
// times read the same everywhere: "2026-12-11 09:22:59 UTC", the stored value in the tooltip
const TIME_KEYS=new Set(["timestamp","indexed at","retracted at","valid from","valid until"]);
function fmtTs(v){
  const s=String(v).trim();let n;
  // epoch seconds or milliseconds, read as the backend does: 1e12 and up is ms, and seconds past year 3000 are ms too
  if(typeof v==="number"||/^-?\d+(\.\d+)?$/.test(s)){const x=Number(s);n=Math.abs(x)>=1e12||Math.abs(x)*1000>32503680000000?x:x*1000;}
  else{const m=/^(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)(Z|[+-]\d{2}:?\d{2})?)?$/i.exec(s);
    if(!m)return s;
    if(!m[2])return m[1];   // a date alone stays a date
    n=Date.parse(m[1]+"T"+m[2]+(m[3]||"Z"));   // no offset: UTC, as the backend reads it
    // an impossible date or time (02-30, 24:00) is kept as stored, as the backend rejects it
    if(!m[3]&&isFinite(n)&&new Date(n).toISOString().slice(0,16)!==(m[1]+"T"+m[2]).slice(0,16))return s;}
  const d=new Date(n);if(isNaN(d.getTime()))return s;
  return d.toISOString().replace("T"," ").replace(/\.\d+Z$/,"").replace(/Z$/,"")+" UTC";
}
// a definition row; times are shown readable, with the stored value as the tooltip
function metaRow(dl,k,v,cls){if(v==null||v==="")return;const raw=typeof v==="object"?JSON.stringify(v):String(v);
  const dd=el("dd",cls||"",TIME_KEYS.has(k)?fmtTs(v):raw);if(TIME_KEYS.has(k))dd.title=raw;dl.append(el("dt","",k),dd);}
// ---- shared tenant: one picker in the rail, used by every tab ----
let G_TENANT="", TENANTS=[], TENANTS_OK=false, UNSCOPED=0;
function tenant(){return G_TENANT;}
function tenantLabel(t){return t?"tenant "+t:TENANTS.length?"unscoped records":"all records";}
// with tenants in the data, an empty tenant would make the server use its default tenant, not the unscoped
// records the picker names: Search, Memory and Map ask for a real tenant instead
function needsTenant(){return G_TENANT===""&&(TENANTS.length>0||!TENANTS_OK);}  // unknown list: stay safe
const NEEDS_TENANT="Unscoped records can only be browsed. Pick a tenant at the top to search, open records or map.";
function setTenant(t,opts){t=t==null?"":String(t);const s=$("#g-tenant");
  for(const o of [...s.options])if(o.dataset.unlisted&&o.value!==t)o.remove();   // one typed tenant at a time
  if(![...s.options].some(o=>o.value===t)){const o=document.createElement("option");o.value=t;
    o.textContent=t?t+" (unlisted)":"Unscoped ("+UNSCOPED+")";o.dataset.unlisted="1";s.append(o);}
  s.value=t;const changed=t!==G_TENANT;G_TENANT=t;
  if(changed)clearTenantViews();
  const unlisted=!!t&&!TENANTS.some(x=>x.id===t);
  const ban=$("#g-banner");ban.hidden=!unlisted;ban.textContent=unlisted?"Tenant “"+t+"” is not in the tenant list loaded at sign-in (it holds up to 1,000 tenants). If the pages stay empty, check the id.":"";

  $("#o-scope-one").textContent=t?"Tenant "+t:"Unscoped";
  if(changed&&!(opts&&opts.silent))refreshForTenant(activeTab());}
// A tenant change drops everything shown for the old tenant at once (and cancels its requests in flight);
// each tab then loads the new tenant when it is shown (refreshForTenant). Nothing old stays on screen.
function clearTenantViews(){
  if(typeof SUGG_SEQ!=="undefined"){clearTimeout(SUGG_T);SUGG_SEQ++;$("#mp-sugg").hidden=true;}   // map suggestions belong to the old scope
  SEARCH_SEQ++;ANSWER_SEQ++;LAST_SEARCH=null;
  for(const id of ["#s-hits","#s-cmphits","#s-status","#s-err"])$(id).textContent="";
  $("#s-ans").hidden=true;$("#s-trace").hidden=true;$("#s-cmpbox").hidden=true;
  MEM_SEQ++;CUR_MEM=null;$("#m-card").hidden=true;$("#m-rawbox").hidden=true;$("#m-err").textContent="";$("#m-done").textContent="";
  closeInspector();$("#rows").innerHTML="";BROWSE_T=null;BROWSE_SEQ++;
  if(SEARCH_T!=null)SEARCH_T=CLEARED;CUR_TENANT=CLEARED;
  if(typeof MAP==="object"){MAP.seq++;MAP.data=null;MAP.tenant=CLEARED;MAP.from=null;$("#mp-stage").classList.remove("loading");$("#mp-edges").textContent="";$("#mp-nodes").textContent="";
    if(typeof closePanel==="function")closePanel();if(typeof renderChrome==="function")renderChrome();}
}
// a tab shows the picked tenant: reload it when it holds another tenant's data
let BROWSE_T=null, SEARCH_T=null, BROWSE_SEQ=0;
const CLEARED="\u0000cleared";   // "loaded for" marker after a tenant change: never equals a tenant
function refreshForTenant(tab){
  if(tab==="browse"&&BROWSE_T!==G_TENANT){loadOverview().catch(()=>{});loadRecords();}
  if(tab==="overview")loadConsoleOverview();
  if(tab==="search"&&SEARCH_T!=null&&SEARCH_T!==G_TENANT&&$("#s-q").value.trim())runSearch();
  if(tab==="memory"&&MEM_ID&&MEM_ID===$("#m-id").value.trim()&&CUR_TENANT!==G_TENANT)loadMemory();
  if(tab==="map"&&typeof MAP==="object"&&MAP.tenant!==G_TENANT){MAP.tenant=G_TENANT;if(MAP.focus)loadMap();}
}
// server errors in operator words
function friendly(msg){msg=String(msg||"");
  if(/without a tenant|tenant is required/i.test(msg))return "This needs one tenant. Pick it in the Tenant menu at the top.";
  if(/must be a UUID/i.test(msg))return "Not a memory id. Use the UUID or number shown on a record.";
  return msg;}
function reduceMotion(){return !!(window.matchMedia&&matchMedia("(prefers-reduced-motion: reduce)").matches);}
function lockConsole(){KEY="";
  // the same reset as a tenant switch: requests in flight are dropped and every view, status and loading state
  // is cleared, so after the next unlock each tab loads afresh when shown
  clearTenantViews();$("#re-estout").textContent="";$("#re-cmpout").textContent="";
  clearTimeout(JOBS_TIMER);$("#j-err").textContent="";   // no job poll without a key
  for(const id of ["#l-rows","#l-cards","#l-note","#l-status"])$(id).textContent="";if($("#lr-dialog").open)$("#lr-dialog").close("lock");
  for(const t of ["overview","browse","search","memory","map","keys","quotas","jobs","audit","learning"])$("#tab-"+t).hidden=true;
  $$("nav.tabs button").forEach(b=>{b.hidden=b.dataset.tab!=="browse";});
  $("#g-tenant-box").hidden=true;$("#g-banner").hidden=true;
  $("#keybar").hidden=false;$("#mode").textContent="auth required";$("#key").value="";
  $("#keyerr").textContent="The console's key was rejected: it expired or was revoked. Paste a valid admin key.";$("#key").focus();}
function effBurst(q){return q.burst!=null?q.burst:(q.max_rps!=null?Math.max(1,Math.ceil(q.max_rps)):null);}

// ---- tabs ----
$$("nav.tabs button").forEach(b=>b.addEventListener("click",()=>{
  $$("nav.tabs button").forEach(x=>x.classList.remove("active"));b.classList.add("active");
  showTab(b.dataset.tab);
}));
// the rail's key hints follow the tab: each tab lists only the keys it answers to
const KEY_HINTS={browse:[["/","search"],["j k","move"],["↵","open"],["esc","close"]],search:[["/","query"],["j k","move"],["m","open in map"]],
  memory:[["/","memory id"]],map:[["← →","move along links"],["↵","select"],["F","focus here"],["+ −","zoom"],["/","search"],["esc","close panel"]]};
function renderKeyHints(name){const box=$("#keys-help");if(!box)return;const hints=KEY_HINTS[name]||[];box.textContent="";
  for(const [keys,label] of hints){const s=el("span");keys.split(" ").forEach(k=>{s.append(el("kbd","",k)," ");});s.append(label);box.append(s);}
  box.hidden=!hints.length;}   // the theme switch above it stays on every tab
function showTab(name){
  renderKeyHints(name);
  $$("nav.tabs button").forEach(x=>x.classList.toggle("active",x.dataset.tab===name));
  for(const t of ["overview","browse","search","memory","map","keys","quotas","jobs","audit","learning"])$("#tab-"+t).hidden=(t!==name);
  if(name==="overview")loadConsoleOverview();
  if(name==="jobs"){loadJobs();loadAliases();}
  if(name==="learning")loadLearning().catch(e=>{$("#l-status").textContent=e.message;});
  if(name==="map"&&typeof fit==="function"&&MAP.data)requestAnimationFrame(fit);
  if(name!=="overview")refreshForTenant(name);
}

// ---- browse ----
async function loadTenants(){
  const d=await j("/api/tenants?limit=1000");$("#ver").textContent="v"+d.version;
  if(d.ok===false){$("#status").textContent=d.error||"tenant lookup failed";}
  TENANTS=d.tenants||[];TENANTS_OK=d.ok!==false;
  try{UNSCOPED=Number((await j("/api/overview?tenant=")).points||0);}catch(e){UNSCOPED=0;}
  // real tenants with counts; "Unscoped" only when records without a tenant exist
  const sel=$("#g-tenant");sel.textContent="";
  for(const t of TENANTS){const o=document.createElement("option");o.value=t.id;o.textContent=t.id+" ("+t.count+")";sel.appendChild(o);}
  if(UNSCOPED){const o=document.createElement("option");o.value="";o.textContent="Unscoped ("+UNSCOPED+")";sel.appendChild(o);}
  $("#g-tenant-box").hidden=false;
  // first load: the first tenant that has records
  let pick=G_TENANT;
  if(!TENANT_PICKED){TENANT_PICKED=true;// first tenant with records; else unscoped records if any; else the first tenant
    const first=TENANTS.find(t=>t.count>0);pick=first?first.id:UNSCOPED?"":(TENANTS[0]||{id:""}).id;}
  setTenant(pick,{silent:true});
}
let TENANT_PICKED=false;
async function loadOverview(){
  const t=tenant(),d=await j("/api/overview?tenant="+encodeURIComponent(t));
  if(t!==tenant())return;   // the tenant changed while this was loading
  const dep=(ok,label)=>`<div class="card"><b class="${ok===null?'off':ok?'ok':'bad'}">${ok===null?'—':ok?'up':'down'}</b>${label}</div>`;
  $("#cards").innerHTML=
    `<div class="card"><b>${esc(Number(d.points||0).toLocaleString("en-US"))}</b>memories in ${esc(tenantLabel(t))}</div>`+
    `<div class="card"><b>${esc(Number(d.invalidated||0).toLocaleString("en-US"))}</b>retracted</div>`+
    dep(d.qdrant,"Qdrant")+dep(d.memgraph,"Graph");
}
async function loadRecords(){
  closeInspector();$("#detail").textContent="";$("#status").textContent="loading…";
  BROWSE_T=tenant();const seq=++BROWSE_SEQ,p=new URLSearchParams({tenant:BROWSE_T,limit:"50"});
  if($("#q").value)p.set("q",$("#q").value);
  if($("#filters").value)p.set("filters",$("#filters").value);
  let d;try{d=await j("/api/records?"+p);}catch(e){if(seq===BROWSE_SEQ)$("#status").textContent=e.message;return;}
  if(seq!==BROWSE_SEQ)return;
  if(d.error){$("#status").textContent=d.error;$("#rows").innerHTML="";window._recs={};return;}
  $("#status").textContent=d.records.length+" record(s)"+(d.mode?" · "+d.mode:"");
  $("#rows").innerHTML=d.records.map(r=>
    `<tr class="${r.invalidated?'stale':''}" data-id="${esc(r.id)}" tabindex="0">
      <td class="c-dot"><span class="dot"></span></td>
      <td class="txt"><span class="t1">${r.invalidated?'<span class="pill retracted">retracted</span> ':''}${esc(excerptLine(String(r.text??"")).slice(0,300))}</span><span class="t2">${esc(String(r.id).slice(0,12))}…</span></td>
      <td class="src">${esc(r.source)}</td></tr>`).join("")
    ||'<tr><td></td><td colspan="2" class="muted">no records</td></tr>';
  window._recs=Object.fromEntries(d.records.map(r=>[r.id,r]));
}
// ---- browse inspector (drawer beside the list; the list keeps its scroll position) ----
let INSP_ID=null;
function openInspector(tr){
  const r=window._recs&&window._recs[tr.dataset.id];if(!r)return;
  INSP_ID=r.id;
  $$("#rows tr").forEach(x=>{const on=x===tr;x.classList.toggle("sel",on);x.setAttribute("aria-selected",on?"true":"false");});
  $("#detail").hidden=false;$("#detail").textContent=JSON.stringify(r,null,2);
  if(!$("#b-insp"))return;   // older index.html without the drawer: the JSON view above still works
  $("#b-id").textContent=String(r.id);
  $("#b-text").textContent=r.text??"";
  const dl=$("#b-meta");
  if(dl){dl.textContent="";const p=r.payload||{};
    const add=(k,v)=>metaRow(dl,k,v);
    add("state",r.invalidated?"retracted":"active");add("retracted at",p.invalidated_at);add("source",r.source??p.source);add("tenant",p.tenant_id);
    add("indexed at",p.indexed_at);add("timestamp",p.timestamp);add("session",p.session_id);add("project",p.project);}
  $("#b-open").hidden=$('nav.tabs button[data-tab="memory"]').hidden||(needsTenant()&&!(r.payload||{}).tenant_id);
  if($("#b-map"))$("#b-map").hidden=$("#b-open").hidden;
  $("#b-insp").hidden=false;
  // narrow screens stack the drawer under the list: bring it into view
  if(matchMedia("(max-width:1099px)").matches)$("#b-insp").scrollIntoView({block:"start",behavior:reduceMotion()?"auto":"smooth"});
  loadDrawerGraph(r);
}
let GRAPH_SEQ=0;
async function loadDrawerGraph(r){
  const box=$("#b-graph-box");if(!box)return;
  const seq=++GRAPH_SEQ;
  const admin=!$('nav.tabs button[data-tab="memory"]').hidden;
  box.hidden=!admin;if(!admin)return;
  const ul=$("#b-graph"),note=$("#b-graph-note");ul.textContent="";
  const t=(r.payload||{}).tenant_id||tenant();
  if(!t&&needsTenant()){note.textContent=NEEDS_TENANT;return;}
  await loadConnections(r.id,t,ul,note,()=>seq===GRAPH_SEQ);
}
function closeInspector(){
  GRAPH_SEQ++;if($("#b-graph-box"))$("#b-graph-box").hidden=true;
  if($("#b-insp"))$("#b-insp").hidden=true;$("#detail").hidden=true;INSP_ID=null;
  $$("#rows tr.sel").forEach(x=>{x.classList.remove("sel");x.removeAttribute("aria-selected");});
}
$("#rows").addEventListener("click",e=>{const tr=e.target.closest("tr");if(!tr||!tr.dataset.id)return;openInspector(tr);});
if($("#b-close"))$("#b-close").addEventListener("click",()=>{const id=INSP_ID;closeInspector();
  const tr=id!=null&&$$("#rows tr").find(x=>x.dataset.id===String(id));if(tr)tr.focus({preventScroll:true});});
const recTenant=id=>{const r=window._recs&&window._recs[id];return (r&&(r.payload||{}).tenant_id)||tenant();};
if($("#b-open"))$("#b-open").addEventListener("click",()=>{if(INSP_ID!=null)openMemory(INSP_ID,recTenant(INSP_ID));});
if($("#b-map"))$("#b-map").addEventListener("click",()=>{if(INSP_ID!=null)openMap("memory",INSP_ID,recTenant(INSP_ID),"m:"+INSP_ID);});
$("#m-map").addEventListener("click",()=>{if(CUR_MEM)openMap("memory",CUR_MEM.id,CUR_TENANT||"","m:"+CUR_MEM.id);});
$("#g-tenant").addEventListener("change",()=>setTenant($("#g-tenant").value));
// a tenant missing from the list (the list is capped) is typed in; Enter applies, Escape cancels
$("#g-tenant-otherbtn").addEventListener("click",()=>{const i=$("#g-tenant-other"),open=i.hidden;i.hidden=!open;
  $("#g-tenant-otherbtn").setAttribute("aria-expanded",String(open));if(open){i.value="";i.focus();}});
$("#g-tenant-other").addEventListener("keydown",e=>{const i=$("#g-tenant-other");
  if(e.key==="Enter"){e.preventDefault();const v=i.value.trim();if(!v)return;i.hidden=true;$("#g-tenant-otherbtn").setAttribute("aria-expanded","false");setTenant(v);$("#g-tenant").focus();}
  if(e.key==="Escape"){e.preventDefault();e.stopPropagation();i.hidden=true;$("#g-tenant-otherbtn").setAttribute("aria-expanded","false");$("#g-tenant-otherbtn").focus();}});
$("#go").addEventListener("click",loadRecords);
$("#q").addEventListener("keydown",e=>{if(e.key==="Enter")loadRecords();});

// ---- keys management ----
async function loadKeys(){
  const d=await j("/api/keys");
  $("#k-rows").innerHTML=d.keys.map(k=>
    `<tr><td class="mono">${esc(k.id)}</td><td>${esc(k.tenant)}</td>
      <td>${(k.scopes||[]).map(s=>'<span class="pill">'+esc(s)+'</span>').join(" ")}</td>
      <td>${k.label?esc(k.label):'<span class="muted">no label</span>'}</td><td class="muted">${esc(k.created_at?k.created_at.replace("T"," ").slice(0,16):"")}</td>
      <td class="muted">${esc(k.last_used_at?k.last_used_at.replace("T"," ").slice(0,16):"never")}</td>
      <td><button data-revoke="${esc(k.id)}">revoke</button></td></tr>`).join("")
    ||'<tr><td colspan="7" class="muted">no keys</td></tr>';
}
$("#k-issue").addEventListener("click",async()=>{
  $("#k-err").textContent="";$("#k-plain").hidden=true;
  const scopes=$$(".k-scope").filter(c=>c.checked).map(c=>c.value);
  if(scopes.includes("admin")&&!confirm(
    "An admin key has FULL access to ALL tenants (their keys and quotas), not just "
    +"the tenant you entered. Issue this admin key?"))return;
  try{
    const d=await j("/api/keys",{method:"POST",body:JSON.stringify(
      {tenant:$("#k-tenant").value.trim(),scopes,label:$("#k-label").value})});
    $("#k-plain").hidden=false;
    $("#k-plain").innerHTML="key <b class='mono'>"+esc(d.key)+"</b> for <b>"+esc(d.tenant)+
      "</b> — <b>copy now, it is not shown again</b>";
    $("#k-tenant").value="";$("#k-label").value="";await loadKeys();loadTenants().catch(()=>{});
  }catch(e){$("#k-err").textContent=e.message;}
});
$("#k-rows").addEventListener("click",async e=>{
  const id=e.target.dataset.revoke;if(!id)return;
  if(!confirm("Revoke key "+id+"?"))return;
  try{await j("/api/keys/"+encodeURIComponent(id),{method:"DELETE"});await loadKeys();}
  catch(err){alert(err.message);}
});

// ---- quotas management ----
async function loadQuotas(){
  const d=await j("/api/quotas");
  const fmt=v=>v==null?'<span class="muted">—</span>':esc(v);
  $("#q-rows").innerHTML=d.quotas.map(q=>
    `<tr><td>${esc(q.tenant)}</td><td>${fmt(q.max_points)}</td><td>${fmt(q.max_rps)}</td>
      <td>${fmt(effBurst(q))}</td>
      <td><button data-rmq="${esc(q.tenant)}">remove</button></td></tr>`).join("")
    ||'<tr><td colspan="5" class="muted">no quotas</td></tr>';
}
$("#q-set").addEventListener("click",async()=>{
  $("#q-err").textContent="";
  const t=$("#q-tenant").value.trim();if(!t){$("#q-err").textContent="tenant required";return;}
  // Only include a field the operator actually typed (partial update). Validate
  // numerics client-side: a non-numeric typo must be an error, NOT silently sent
  // as null (which the server would read as "clear this cap").
  const body={};
  for(const [id,key,int] of [["#q-points","max_points",1],["#q-rps","max_rps",0],["#q-burst","burst",1]]){
    const s=$(id).value.trim(); if(s==="")continue;
    const re=int?/^\d+$/:/^\d*\.?\d+$/;
    if(!re.test(s)){$("#q-err").textContent=key+(int?" must be a whole number":" must be a number");return;}
    body[key]=int?parseInt(s,10):parseFloat(s);
  }
  if(!Object.keys(body).length){$("#q-err").textContent="fill at least one field";return;}
  try{await j("/api/quotas/"+encodeURIComponent(t),{method:"PUT",body:JSON.stringify(body)});
    $("#q-points").value=$("#q-rps").value=$("#q-burst").value="";await loadQuotas();}
  catch(e){$("#q-err").textContent=e.message;}
});
$("#q-rows").addEventListener("click",async e=>{
  const t=e.target.dataset.rmq;if(!t)return;
  if(!confirm("Remove quota for "+t+"?"))return;
  try{await j("/api/quotas/"+encodeURIComponent(t),{method:"DELETE"});await loadQuotas();}
  catch(err){alert(err.message);}
});

// ---- audit ----
async function loadAudit(){
  const d=await j("/api/audit");
  if(!d.enabled){$("#a-status").textContent="auditing is off — set MNEMOSTACK_AUDIT_FILE and restart";$("#a-rows").innerHTML="";return;}
  $("#a-status").textContent=(d.skipped?d.skipped+" unparseable line(s) skipped":"")+(d.complete===false?(d.skipped?" in the part read ":"")+"(earlier lines not checked)":"");
  $("#a-rows").innerHTML=d.events.slice().reverse().map(e=>
    `<tr><td class="ts">${esc((e.ts||"").replace("T"," ").slice(0,19))}</td><td>${esc(e.action)}</td>`+
    `<td>${esc(e.actor)}</td><td>${e.tenant?esc(e.tenant):'<span class="muted">—</span>'}</td><td>${esc(e.outcome)}</td>`+
    `<td class="muted details" title="${esc(JSON.stringify(e.details||{}))}">${esc(JSON.stringify(e.details||{}))}</td></tr>`).join("");
}
$("#a-refresh").addEventListener("click",()=>loadAudit().catch(e=>{$("#a-status").textContent=e.message;}));

// ---- learning (opt-in on the server; the routes exist only under --auth with a fixed project) ----
// Text only: every value from the store goes through textContent, never innerHTML.
let LEARN_ROW=null;
function lCard(box,value,label,note){const c=el("div","card");c.append(el("b","",value),el("span","",label));
  if(note)c.append(el("small","",note));box.appendChild(c);}
function lUsage(u){
  if(!u)return "Judge usage could not be read. ";
  const bad=Object.entries(u.journals||{}).filter(([,v])=>v.status!=="ok"&&v.status!=="absent").map(([k,v])=>k+" journal "+v.status.replace(/_/g," "));
  const skipped=Object.values(u.journals||{}).reduce((n,v)=>n+(v.malformed_lines||0)+(v.incomplete_rows||0),0);
  if(!u.recorded)return "No Learning judge usage is recorded for this project. ";
  const part=(b,label)=>label+": "+fmtN(b.calls)+" calls, "+fmtN(b.failures)+" failed, "+fmtN(b.input_tokens)+" input and "+fmtN(b.output_tokens)+" output tokens, "+fmtN(Math.round(b.elapsed_ms/1000))+" s";
  let t="Learning judge usage for this project (actual calls, not per practice, no prices, no Codex tokens). "+part(u.interactive,"Interactive choice")+". "+part(u.background,"Background")+". ";
  if(u.unclassified&&u.unclassified.stages)t+=part(u.unclassified,"Unclassified")+". ";
  if(bad.length)t+="Not counted: "+bad.join(", ")+". ";
  if(skipped)t+=fmtN(skipped)+" malformed or incomplete rows were not counted. ";
  return t;}
function lArm(cards,name,a){
  if(!a){lCard(cards,"n/a",name+" repeats per 100 relevant tasks","not reported by the engine");return;}
  const n="relevant "+fmtN(a.relevant_tasks)+", checked "+fmtN(a.checked_tasks)+", unobserved "+fmtN(a.unobserved_tasks)
    +" ("+fmtN(a.unobserved_followed)+" follow-up not classified, "+fmtN(a.unobserved_terminal)+" no follow-up), repeated "+fmtN(a.repeated_correction_tasks)
    +(a.complete?"":"; full rate unavailable until every follow-up is checked")
    +(a.rate_per_100_checked==null?"; no checked tasks":"; measured subset: "+a.rate_per_100_checked+" per 100 of "+fmtN(a.checked_tasks)+" checked");
  lCard(cards,a.rate_per_100==null?"n/a":String(a.rate_per_100),name+" repeats per 100 relevant tasks",n);}
const L_UNKNOWN={task_scope:"unclear whether the task was in scope",condition_unproven:"a condition was not shown by the trace",
  first_action_unclear:"unclear which step came first",unspecified:"no reason given by the observer",missing:"no first-step answer",
  invalid:"invalid answer",inconsistent:"inconsistent answer",missing_evidence:"no supporting trace excerpt",
  ambiguous_evidence:"ambiguous trace excerpt",incomplete:"incomplete trace",unconfirmed:"miss not confirmed",
  unrecorded:"older record without a reason"};
// Shown only when some first step is unknown or unobserved; unknown (observed, not judged) and no observation stay apart.
function lStepUnknown(f){
  const part=(g,label)=>{if(!g||!(g.unknown||g.no_observation))return "";const out=[];
    if(g.unknown){let r;if(!g.reasons)r="reasons not reported by this engine build";
      else{const xs=Object.entries(g.reasons).filter(([,v])=>v).map(([k,v])=>fmtN(v)+" "+(L_UNKNOWN[k]||"other"));
        if(g.other)xs.push(fmtN(g.other)+" other");r=xs.join(", ");}
      out.push(fmtN(g.unknown)+" observed but unknown"+(r?" ("+r+")":""));}
    if(g.no_observation)out.push(fmtN(g.no_observation)+" with no observation yet");
    return label+": "+out.join("; ")+". ";};
  const t=part((f||{}).confirmed,"Confirmed practices")+part((f||{}).conditional,"Conditional offers");
  return t?" First steps not judged. "+t:"";}
function lCounts(o){return Object.entries(o||{}).filter(([,v])=>v).map(([k,v])=>k.replace(/_/g," ")+" "+v).join(", ")||"none";}
async function loadLearning(){
  const key=KEY,d=await j("/api/learning");if(KEY!==key)return;
  const s=d.summary||{},cards=$("#l-cards");cards.textContent="";
  lCard(cards,fmtN(s.delivered_tasks),"tasks with delivered guidance","selected and issued by the engine; not proof the client received or followed it");
  lCard(cards,fmtN(s.independent_tasks),"independent delivered tasks");
  lCard(cards,fmtN((s.first_actions||{}).followed),"first actions followed",lCounts(s.first_actions));
  lCard(cards,fmtN((s.first_steps||{}).matched),"first steps matched",lCounts(s.first_steps));
  lCard(cards,fmtN(s.repeated_correction_tasks),"tasks with a repeated correction after delivery");
  lCard(cards,fmtN(s.selection_miss_tasks),"selection misses",fmtN(s.selection_miss_events)+" events; practice applied but was not selected; not delivery repeats; denominator unknown");
  const arms=s.arms||{};lArm(cards,"treatment",arms.treatment);lArm(cards,"control",arms.control);
  lCard(cards,fmtN(s.conditional_offers),"conditional offers",fmtN(s.conditional_regressions)+" with regression");
  const bw=s.budget_withheld,bt=bw&&bw.treatment,bc=bw&&bw.control;
  if(bt&&bc&&(bt.tasks||bt.practices||bc.tasks||bc.practices))
    lCard(cards,fmtN(bt.practices+bc.practices),"practices withheld by the delivery budget","treatment: "+fmtN(bt.tasks)+" tasks, "
      +fmtN(bt.practices)+" practices; control: "+fmtN(bc.tasks)+" tasks, "+fmtN(bc.practices)
      +" practices; judged applicable but not issued, so not delivered, observed or missed");
  $("#l-note").textContent=lUsage(d.usage)+"Usage and cost per practice are not recorded by the engine. "
    +"Delivery counts guidance the engine selected and issued; it does not show that the client received it or the agent obeyed it. First actions are judged from what the agent did next."
    +lStepUnknown(s.first_step_unknown)
    +(d.revoke_available?"":" Revocation is not available in this engine build.");
  const rows=$("#l-rows");rows.textContent="";
  for(const p of d.practices||[]){const tr=el("tr");
    const rule=el("td","txt");rule.title=p.rule;rule.append(el("span","t1",p.rule),el("span","t2 mono",p.id));tr.appendChild(rule);
    tr.append(el("td","",p.source),el("td","",p.scope),el("td","mono",p.version+(p.versions>1?" of "+p.versions:"")));
    const st=el("td");st.appendChild(el("span","pill"+(p.status==="active"?"":" retracted"),p.status));tr.appendChild(st);
    tr.append(el("td","mono",p.followed),el("td","mono",p.violated),el("td","mono",p.regressions));
    const act=el("td");if(p.revocable&&d.revoke_available)act.appendChild(btn("revoke",()=>openLearnRevoke(p)));tr.appendChild(act);
    if(p.followed+p.violated===0){const n=el("small","muted"," no followed or violated verdict");
      n.title="Unknown and not-applicable verdicts are not counted per practice, so this does not mean never observed or never delivered.";st.appendChild(n);}
    rows.appendChild(tr);}
  if(!rows.children.length){const tr=el("tr"),td=el("td","muted","no learned practices");td.colSpan=9;tr.appendChild(td);rows.appendChild(tr);}
  $("#l-status").textContent=(d.practices||[]).length+" practice(s)";
}
function openLearnRevoke(p){
  LEARN_ROW=p;$("#lr-id").textContent=p.id;$("#lr-rule").textContent=p.rule;
  const rec=$("#lr-rec");rec.textContent="";
  for(const [k,v] of [["scope",p.scope],["source",p.source],["version",String(p.version)],["status",p.status]])rec.append(el("dt","",k),el("dd","",v));
  const imp=$("#lr-impact");imp.textContent="";imp.appendChild(el("li","",p.impact));
  imp.appendChild(el("li","","Only this practice is withdrawn. Nothing else in the store is changed."));
  $("#lr-typed").value="";$("#lr-confirm").disabled=true;$("#lr-dialog").showModal();$("#lr-typed").focus();
}
$("#lr-typed").addEventListener("input",()=>{$("#lr-confirm").disabled=!LEARN_ROW||$("#lr-typed").value.trim()!==LEARN_ROW.id;});
$("#lr-cancel").addEventListener("click",()=>$("#lr-dialog").close("cancel"));
$("#lr-dialog").addEventListener("close",()=>{LEARN_ROW=null;});
$("#lr-form").addEventListener("submit",async e=>{
  e.preventDefault();const p=LEARN_ROW;if(!p||$("#lr-confirm").disabled)return;
  const typed=$("#lr-typed").value.trim();$("#lr-confirm").disabled=true;$("#lr-dialog").close("confirm");
  try{await j("/api/learning/revoke",{method:"POST",body:JSON.stringify({practice_id:p.id,version:p.version,scope:p.scope,confirm:typed})});
    await loadLearning();$("#l-status").textContent="revoked "+p.id+" version "+p.version;}
  // reload first, then say why: the reload rewrites the status line
  catch(err){await loadLearning().catch(()=>{});$("#l-status").textContent="not revoked: "+err.message;}
});
$("#l-refresh").addEventListener("click",()=>loadLearning().catch(e=>{$("#l-status").textContent=e.message;}));

// ---- overview ----
const fmtN=n=>Number(n||0).toLocaleString("en-US");
let OVERVIEW_SEQ=0;
// a degraded share at or above this is shown in the warning colour
const DEGRADED_WARN_PCT=10;
async function loadConsoleOverview(){
  const seq=++OVERVIEW_SEQ;
  $("#o-status").textContent="loading…";
  const one=O_SCOPE==="one"&&!!tenant();const t=one?tenant():"";
  for(const b of $$("#o-scope button"))b.setAttribute("aria-pressed",String((b.dataset.s==="one")===one));
  $("#o-scope-one").disabled=!tenant();
  const q=new URLSearchParams({hours:$("#o-hours").value});if(t)q.set("tenant",t);
  let d,live;
  try{[d,live]=await Promise.all([j("/api/console/overview?"+q),j(t?"/api/overview?tenant="+encodeURIComponent(t):"/api/overview?all_tenants=true")]);}
  catch(e){if(seq===OVERVIEW_SEQ)$("#o-status").textContent=e.message;return;}
  if(seq!==OVERVIEW_SEQ)return;
  $("#o-status").textContent=d.history_error?"history unreadable: "+d.history_error:"";$("#o-nohist").hidden=!!d.history||!!d.history_error;
  const tot=d.totals||{};const pct=tot.searches?(100*tot.degraded/tot.searches):0;
  const ms=v=>v==null?"n/a":Math.round(v)+" ms";
  const cards=[
    ["Memories",fmtN(live.points),(t?"in tenant "+t:"in all tenants")+" · "+fmtN(live.invalidated)+" retracted"],
    ["Qdrant",live.qdrant===null?"n/a":live.qdrant?"up":"down","",live.qdrant===false?"bad":""],
    ["Graph",live.memgraph===null?"not configured":live.memgraph?"up":"down","",live.memgraph===false?"bad":""],
  ];
  if(d.history){
    cards.push(["Searches",fmtN(tot.searches),"in range"],
      ["Degraded",pct.toFixed(1)+"%",fmtN(tot.degraded)+" searches",pct>=DEGRADED_WARN_PCT?"warn":""],
      ["Latency p50 / p95",ms(d.p50_latency_ms_estimate)+" / "+ms(d.p95_latency_ms_estimate),"estimate from buckets"],
      ["Embedded text",fmtN(d.embedded_chars)+" chars",d.embedding_cost_estimate!=null?"≈ $"+d.embedding_cost_estimate.toFixed(2)+" (estimate)":"no price set"]);
  }
  const k=$("#o-kpis");k.textContent="";
  for(const [label,value,note,tone] of cards){const c=el("div","card");c.append(el("b",tone||"",value),el("span","",label));if(note)c.appendChild(el("small","",note));k.appendChild(c);}
  // chart: bucket hours into at most 48 columns
  const series=d.series||[];const chart=$("#o-chart");chart.textContent="";$("#o-axis").textContent="";
  if(!series.length){chart.appendChild(el("span","muted small","no data"));}
  else{
    const per=Math.max(1,Math.ceil(series.length/48));const cols=[];
    for(let i=0;i<series.length;i+=per){const g=series.slice(i,i+per);
      cols.push({hour:g[0].hour,s:g.reduce((a,x)=>a+x.searches,0),b:g.reduce((a,x)=>a+x.degraded,0)});}
    const max=Math.max(1,...cols.map(c=>c.s));
    for(const c of cols){const col=el("div","col");col.title=c.hour+":00 UTC · "+c.s+" searches, "+c.b+" degraded";
      const bad=el("div","bad");bad.style.height=(100*c.b/max)+"%";
      const ok=el("div","ok");ok.style.height=(100*(c.s-c.b)/max)+"%";col.append(bad,ok);chart.appendChild(col);}
    const ax=$("#o-axis");const lab=h=>h.slice(5,10)+" "+h.slice(11)+"h";
    ax.append(el("span","",lab(cols[0].hour)),el("span","",lab(cols[Math.floor(cols.length/2)].hour)),el("span","","now (UTC)"));
  }
  const tags=$("#o-tags");tags.textContent="";
  for(const x of d.degraded_tags||[]){const li=el("li");li.append(el("span","mono",x.tag),el("b","",fmtN(x.count)));tags.appendChild(li);}
  if(!(d.degraded_tags||[]).length)tags.appendChild(el("li","muted",d.history?"none in range":"no history"));
}
$("#o-refresh").addEventListener("click",loadConsoleOverview);
$("#o-hours").addEventListener("change",loadConsoleOverview);
let O_SCOPE="all";
for(const b of $$("#o-scope button"))b.addEventListener("click",()=>{O_SCOPE=b.dataset.s;loadConsoleOverview();});

// ---- new tenant ----
$("#nt-form").addEventListener("submit",async e=>{
  e.preventDefault();$("#nt-err").textContent="";$("#nt-plain").hidden=true;
  const tenantId=$("#nt-tenant").value;if(!tenantId.trim()){$("#nt-err").textContent="tenant required";return;}
  const body={tenant:tenantId,scopes:$$(".nt-scope").filter(c=>c.checked).map(c=>c.value),label:$("#nt-label").value};
  for(const [id,key,re] of [["#nt-points","max_points",/^\d+$/],["#nt-rps","max_rps",/^\d*\.?\d+$/]]){
    const v=$(id).value.trim();if(!v)continue;
    if(!re.test(v)){$("#nt-err").textContent=key+" must be a number";return;}
    body[key]=key==="max_points"?parseInt(v,10):parseFloat(v);
  }
  try{const d=await j("/api/console/tenants",{method:"POST",body:JSON.stringify(body)});
    const box=$("#nt-plain");box.hidden=false;box.textContent="";
    box.append("Tenant ",el("b","",d.tenant)," created. Key ",el("b","mono",d.key)," — copy it now, it is not shown again.");
    $("#nt-tenant").value=$("#nt-label").value=$("#nt-points").value=$("#nt-rps").value="";
    await loadKeys();try{await loadQuotas();}catch(_){}loadTenants().catch(()=>{});}
  catch(err){$("#nt-err").textContent=err.message;}
});

// ---- maintenance jobs ----
let JOBS_TIMER=null;
const JOB_NAMES={reembed:"Re-embed",text_index:"Full-text index",payload_index:"Payload index",sparse_backfill:"Sparse vector backfill",snapshot:"Snapshot"};
const short=ts=>ts?String(ts).replace("T"," ").slice(0,19):"";
async function loadJobs(){
  clearTimeout(JOBS_TIMER);
  let d;try{d=await j("/api/console/jobs");}catch(e){$("#j-err").textContent=e.message;return;}
  const rows=$("#j-rows");rows.textContent="";
  for(const job of d.jobs){
    const tr=el("tr");
    const st=el("td","st-"+job.status,job.status);
    const pr=el("td");if(job.progress!=null){const b=el("div","prog");const f=el("div","fill");f.style.width=Math.round(100*job.progress)+"%";b.appendChild(f);pr.append(b,el("span","muted small"," "+Math.round(100*job.progress)+"%"));}
    const act=el("td");
    if((job.status==="running"||job.status==="queued")&&(job.kind==="sparse_backfill"||job.kind==="reembed"))act.appendChild(btn("Cancel",async()=>{
      try{await j("/api/console/jobs/"+encodeURIComponent(job.id)+"/cancel",{method:"POST",body:"{}"});}catch(e){alert(e.message);}
      loadJobs();}));
    tr.append(el("td","",JOB_NAMES[job.kind]||job.kind),el("td","mono",job.collection),st,pr,el("td","muted",short(job.started_at)),
      el("td","muted",short(job.finished_at)),el("td","muted",job.actor),el("td","muted small",job.error||job.message||""),act);
    rows.appendChild(tr);
  }
  if(!d.jobs.length)rows.appendChild(el("tr")).appendChild(el("td","muted","no jobs yet")).colSpan=9;
  if(!$("#tab-jobs").hidden&&d.jobs.some(x=>x.status==="running"||x.status==="queued"))JOBS_TIMER=setTimeout(loadJobs,3000);
}
$("#j-kind").addEventListener("change",()=>{$("#j-pi").hidden=$("#j-kind").value!=="payload_index";});
$("#j-form").addEventListener("submit",async e=>{
  e.preventDefault();$("#j-err").textContent="";
  const kind=$("#j-kind").value,options={};
  if($("#j-coll").value.trim())options.collection=$("#j-coll").value;
  if(kind==="payload_index"){options.field=$("#j-field").value;options.schema=$("#j-schema").value;}
  if(!confirm("Start "+(JOB_NAMES[kind]||kind)+" on "+(options.collection||"the configured collection")+"?"))return;
  try{await j("/api/console/jobs",{method:"POST",body:JSON.stringify({kind,options})});}
  catch(err){$("#j-err").textContent=err.message;}
  loadJobs();
});

// ---- re-embed ----
async function loadAliases(){
  try{const d=await j("/api/console/aliases");const a=Object.entries(d.aliases||{});
    $("#re-aliases").textContent=a.length?a.map(([k,v])=>k+" → "+v).join(", "):"none";}
  catch(e){$("#re-aliases").textContent=e.message;}
}
$("#re-est").addEventListener("click",async()=>{
  $("#re-err").textContent="";$("#re-estout").textContent="counting…";
  const q=new URLSearchParams();
  for(const [id,key] of [["#re-price","price_per_mtok"],["#re-tpm","tokens_per_minute"]]){const v=$(id).value.trim();if(v)q.set(key,v);}
  try{const d=await j("/api/console/reembed/estimate?"+q);
    const parts=[fmtN(d.total_points)+" points",fmtN(d.characters)+" characters","≈ "+fmtN(d.tokens)+" tokens"];
    if(d.cost!=null)parts.push("≈ $"+d.cost.toFixed(2));
    if(d.minutes!=null)parts.push("≈ "+(d.minutes<90?Math.ceil(d.minutes)+" min":(d.minutes/60).toFixed(1)+" h"));
    $("#re-estout").textContent=parts.join(" · ")+" (estimate)";}
  catch(e){$("#re-estout").textContent="";$("#re-err").textContent=e.message;}
});
function reTarget(){const t=$("#re-target").value.trim();if(!t)throw new Error("enter a target collection");return t;}
$("#re-cmp").addEventListener("click",async()=>{
  $("#re-err").textContent="";const out=$("#re-cmpout");out.textContent="";
  let target;try{target=reTarget();}catch(e){$("#re-err").textContent=e.message;return;}
  const questions=$("#re-qs").value.split("\n").map(x=>x.trim()).filter(Boolean).slice(0,20);
  if(!questions.length){$("#re-err").textContent="enter at least one question";return;}
  const body={questions,target,provider:$("#re-provider").value};if($("#re-model").value.trim())body.model=$("#re-model").value.trim();
  if($("#re-host").value.trim())body.host=$("#re-host").value.trim();
  out.textContent="searching both collections…";
  try{const d=await j("/api/console/reembed/compare",{method:"POST",body:JSON.stringify(body)});out.textContent="";
    const grid=el("div","cmp");
    for(const r of d.results){grid.appendChild(el("div","q",r.question));
      for(const [label,hits] of [["current",r.source],["new",r.target]]){const col=el("div");col.appendChild(el("h3","",label));
        const ol=el("ol");for(const h of hits)ol.appendChild(el("li","",plain(h.text).slice(0,160)));col.appendChild(ol);grid.appendChild(col);}}
    out.appendChild(grid);}
  catch(e){out.textContent="";$("#re-err").textContent=e.message;}
});
$("#re-start").addEventListener("click",async()=>{
  $("#re-err").textContent="";
  let target;try{target=reTarget();}catch(e){$("#re-err").textContent=e.message;return;}
  const options={target,provider:$("#re-provider").value};
  if($("#re-model").value.trim())options.model=$("#re-model").value.trim();
  if($("#re-host").value.trim())options.host=$("#re-host").value.trim();
  if(!confirm("Embed every stored memory again with "+options.provider+" into "+target+"? This calls the provider for all text and may cost money."))return;
  try{await j("/api/console/jobs",{method:"POST",body:JSON.stringify({kind:"reembed",options})});}
  catch(e){$("#re-err").textContent=e.message;}
  loadJobs();
});
$("#re-switch").addEventListener("click",async()=>{
  $("#re-err").textContent="";
  const alias=$("#re-alias").value.trim(),collection=$("#re-to").value.trim();
  if(!alias||!collection){$("#re-err").textContent="enter an alias and a collection";return;}
  if(!confirm("Point alias "+alias+" at "+collection+"?\n\nServices reading through "+alias+" switch at once. If "+collection+
    " was embedded with a different model, pause writes and restart those services with the new embedding settings right after the switch; until then their searches and writes fail."))return;
  const body={alias,collection};
  // The server names one blocking check at a time; each override needs its own confirmation.
  for(let i=0;i<3;i++){
    try{await j("/api/console/aliases",{method:"POST",body:JSON.stringify(body)});await loadAliases();return;}
    catch(e){
      if(/incomplete/i.test(e.message)&&!body.allow_incomplete){
        if(!confirm(e.message+"\n\nThe re-embed into "+collection+" did not finish or skipped memories, so searches through "+alias+" would silently miss them. Switch anyway?"))return;
        body.allow_incomplete=true;continue;}
      if(/dimension/i.test(e.message)&&!body.allow_dimension_change){
        if(!confirm(e.message+"\n\nThe vector size changes. Every service reading through "+alias+" must be restarted with the new embedding settings. Switch?"))return;
        body.allow_dimension_change=true;continue;}
      $("#re-err").textContent=e.message;return;
    }
  }
});

// ---- console helpers ----
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=String(text);return e;}
function btn(label,onClick,cls){const b=el("button",cls,label);b.type="button";b.addEventListener("click",onClick);return b;}
const isRetracted=m=>!!((m.metadata||{}).invalidated_at||(m.annotations||{}).invalidated_at);

// ---- search playground ----
let LAST_SEARCH=null, SEARCH_SEQ=0, ANSWER_SEQ=0;
function searchBody(){
  const b={query:$("#s-q").value.trim(),limit:parseInt($("#s-limit").value||"10",10),
    include_invalidated:$("#s-inv").checked};
  const t=tenant();if(t)b.tenant=t;
  const a=$("#s-asof").value.trim();if(a)b.as_of=a;
  const f=$("#s-filters").value.trim();if(f)b.filters=JSON.parse(f);
  return b;
}
function renderHits(list,hits,query,compact,tenantId){
  list.textContent="";
  hits.forEach((m,i)=>{
    const li=el("li",isRetracted(m)?"stale":"");
    li.appendChild(el("span","rank",i+1));
    const body=el("div","body");
    const x=excerpt(m.text);
    if(x.title)body.appendChild(el("p","hit-title",x.title));
    body.appendChild(el("p","text",compact?x.text.slice(0,240):x.body));
    if(x.tags.length&&!compact){const tg=el("div","hit-tags");for(const t of x.tags)tg.appendChild(el("span","tagchip","#"+t));body.appendChild(tg);}
    if(!compact){
      const meta=el("div","meta");
      (m.retrievers||[]).forEach(r=>meta.appendChild(el("span","chip",r)));
      meta.appendChild(el("span","mono","score "+Number(m.score).toFixed(4)));
      if(m.source)meta.appendChild(el("span","",m.source));
      if(isRetracted(m))meta.appendChild(el("span","chip retracted","retracted"));
      body.appendChild(meta);
      var why=whyBlock(m.id,i+1,m.score);   // appended to the row after the actions, so it spans the full width
    }
    li.appendChild(body);
    if(!compact){
      const hitTenant=tenantId||String((m.metadata||{}).tenant_id||"");
      const acts=el("div","acts");
      if(!String(m.id).startsWith("graph:")){acts.appendChild(btn("Open",()=>openMemory(m.id,hitTenant)));
        const mb=btn("Open in map",()=>{$$("#s-hits > li").forEach(x=>x.classList.toggle("sel",x===li));openMapFromSearch(m.id,hitTenant,query);},"map-btn");mb.title="Open in map (m)";mb.append(el("kbd","","m"));acts.appendChild(mb);}
      const fb=(signal,b)=>async()=>{
        try{await j("/api/console/feedback",{method:"POST",body:JSON.stringify(Object.assign(
          {hit_id:String(m.id),signal,query,sources:m.retrievers||[]},
          hitTenant?{tenant:hitTenant}:{}))});
          b.textContent=signal==="useful"?"Marked useful":"Marked wrong";b.disabled=true;}
        catch(e){alert(e.message);}};
      const up=el("button","","Useful");up.type="button";up.addEventListener("click",fb("useful",up));
      const down=el("button","","Wrong");down.type="button";down.addEventListener("click",fb("irrelevant",down));
      acts.append(up,down);li.appendChild(acts);if(why)li.appendChild(why);
    }
    list.appendChild(li);
  });
  if(!hits.length)list.appendChild(el("li","muted","no results"));
}
// ---- score story ----
// Trace lists are checkpoints in pipeline order: fused (first_pass_fused on a retry), each stage,
// post_rerank, token budget (budget.before/after), then the weak-recall retry merge (fused).
// Entries are [id, score] pairs; plain ids or {id, score} objects are read too.
let LAST_TRACE=null;
const entryId=x=>Array.isArray(x)?String(x[0]):(x&&typeof x==="object")?String(x.id??x.hit_id??""):String(x);
const entryScore=x=>{const v=Array.isArray(x)?x[1]:(x&&typeof x==="object")?x.score:null;return v==null||isNaN(Number(v))?null:Number(v);};
const isList=a=>Array.isArray(a);
const fmtS=n=>typeof n==="number"?(Math.abs(n)>=100?n.toFixed(1):n.toFixed(4)):String(n);
function stageChange(a,b){
  if(!isList(a)||!isList(b))return (b||[]).length+" ranked";
  const ia=a.map(entryId),ib=b.map(entryId),sa=new Set(ia),sb=new Set(ib);
  const added=ib.filter(x=>!sa.has(x)).length,dropped=ia.filter(x=>!sb.has(x)).length;
  if(added&&dropped)return "+"+added+" added, "+dropped+" dropped";
  if(added)return "+"+added+" added";
  if(dropped)return b.length+" of "+a.length+" kept";
  if(ia.some((x,i)=>x!==ib[i]))return "reordered";
  if(a.some((x,i)=>{const p=entryScore(x),q=entryScore(b[i]);return p!=null&&q!=null&&Math.abs(p-q)>1e-9;}))return "rescored";
  return "no change";
}
function traceCheckpoints(tr){
  // [{name, list}] in pipeline order, starting after fusion
  const cps=[];
  for(const s of tr.stages||[])cps.push({name:s.name,list:s.ranked});
  if(isList(tr.post_rerank))cps.push({name:"reranker",list:tr.post_rerank});
  if(tr.budget&&isList(tr.budget.before))cps.push({name:"limit / vector floor",list:tr.budget.before});
  if(tr.budget&&isList(tr.budget.after))cps.push({name:"token budget",list:tr.budget.after});
  if(tr.first_pass_fused&&tr.retry_budget&&isList(tr.retry_budget.before))cps.push({name:"retry results",list:tr.retry_budget.before});
  if(tr.first_pass_fused&&isList(tr.fused))cps.push({name:tr.retry_budget?"retry token budget":"retry merge",list:tr.fused});
  return cps;
}
function scoreStory(id,tr){
  if(!tr)return null;id=String(id);
  const find=a=>{if(!isList(a))return null;const i=a.findIndex(x=>entryId(x)===id);return i<0?null:{rank:i+1,score:entryScore(a[i])};};
  const cell=f=>(f.score!=null?fmtS(f.score)+" ":"")+"#"+f.rank;
  const cps=traceCheckpoints(tr);
  let start=0,fu=find(tr.first_pass_fused||tr.fused),k0="fused";
  if(!fu){start=cps.findIndex(cp=>find(cp.list));if(start<0)return null;fu=find(cps[start].list);k0="added by "+cps[start].name;start++;}
  const found=(tr.retrievers||[]).map(r=>{const f=find(r.ranked);return {k:r.name,v:f?cell(f):"no hit",miss:!f};});
  const steps=[{k:k0,v:cell(fu)}];let last=fu,quiet=0;
  for(const cp of cps.slice(start)){
    const f=find(cp.list);
    if(!f){if(last){steps.push({k:cp.name,v:"not in list",miss:true});last=null;}continue;}
    const moved=!last||f.rank!==last.rank;
    const rescored=last&&f.score!=null&&last.score!=null&&Math.abs(f.score-last.score)>1e-9;
    if(moved||rescored){steps.push({k:cp.name,v:cell(f)});last=f;}else quiet++;
  }
  return {found,steps,quiet,last};
}
function whyBlock(id,finalRank,finalScore){
  let st=scoreStory(id,LAST_TRACE);
  if(!st){if(!LAST_TRACE||finalRank==null)return null;
    // not in any trace checkpoint: added after the reranker by the limit / vector floor step
    st={found:(LAST_TRACE.retrievers||[]).map(r=>{const i=isList(r.ranked)?r.ranked.findIndex(x=>entryId(x)===String(id)):-1;
      return {k:r.name,v:i<0?"no hit":(entryScore(r.ranked[i])!=null?fmtS(entryScore(r.ranked[i]))+" ":"")+"#"+(i+1),miss:i<0};}),
      steps:[{k:"added after the reranker",v:"vector floor"}],quiet:0,last:null};}
  const box=el("div","why");
  const r1=el("div","why-row");r1.appendChild(el("span","why-k","found by"));
  st.found.forEach(p=>{const c=el("span","why-cell"+(p.miss?" miss":""));c.append(el("span","",p.k),el("span","mono",p.v));r1.appendChild(c);});
  const r2=el("div","why-row");r2.appendChild(el("span","why-k","score"));
  const steps=st.steps.slice();
  // if the trace's last checkpoint doesn't match the result, end on the result so the story is never wrong
  const fs=finalScore==null||isNaN(Number(finalScore))?null:Number(finalScore);
  if(finalRank!=null&&(!st.last||st.last.rank!==finalRank||(fs!=null&&st.last.score!=null&&Math.abs(fs-st.last.score)>1e-6)))
    steps.push({k:"result",v:(fs!=null?fmtS(fs)+" ":"")+"#"+finalRank});
  steps.forEach((p,i)=>{const c=el("span","why-cell"+(p.miss?" miss":""));c.append(el("span","",p.k),el("span","mono",p.v));
    if(!i){r2.appendChild(c);return;}const g=el("span","why-step");g.append(el("span","arrow","→"),c);r2.appendChild(g);});
  if(st.quiet)r2.appendChild(el("span","muted small",st.quiet+" step"+(st.quiet>1?"s":"")+" left it unchanged"));
  box.append(r1,r2);return box;
}
function renderTrace(d){
  const tr=d.trace||{};const box=$("#s-stages");box.textContent="";
  const rows=(tr.retrievers||[]).map(r=>({name:r.name,info:(r.ranked||[]).length+" hits"+(r.error?" · "+r.error:""),
    ms:r.latency_ms,bad:!!r.error,hits:(r.ranked||[]).length}));
  const retried=!!tr.first_pass_fused;
  rows.push({name:retried?"fusion (first pass)":"fusion",info:(tr.first_pass_fused||tr.fused||[]).length+" ranked",ms:null,bad:false});
  let PRE_RERANK=null;
  {let prev=tr.first_pass_fused||tr.fused||[],quiet=[];
   const flush=()=>{if(!quiet.length)return;
     rows.push({name:quiet.length===1?"stage: "+quiet[0]:quiet.length+" stages",info:"no change",ms:null,bad:false,quiet:true,title:quiet.join(", ")});quiet=[];};
   (tr.stages||[]).forEach(s=>{const cur=s.ranked||[];const ch=stageChange(prev,cur);prev=cur;
     if(ch==="no change"){quiet.push(s.name);return;}
     flush();rows.push({name:"stage: "+s.name,info:ch,ms:null,bad:false});});
   flush();PRE_RERANK=prev;}
  if(tr.post_rerank)rows.push({name:"reranker",info:stageChange(PRE_RERANK,tr.post_rerank),ms:null,bad:false});
  else if((d.degraded||[]).some(x=>x.startsWith("reranker")))rows.push({name:"reranker",info:"fell back",ms:null,bad:true});
  if(tr.budget)rows.push({name:"token budget",info:stageChange(tr.budget.before,tr.budget.after),ms:null,bad:false});
  if(retried){
    if(tr.retry_budget)rows.push({name:"retry token budget",info:stageChange(tr.retry_budget.before,tr.retry_budget.after),ms:null,bad:false});
    rows.push({name:"weak-recall retry merge",info:(tr.fused||[]).length+" ranked",ms:null,bad:false});
  }
  const maxMs=Math.max(1,...rows.map(r=>r.ms||0));
  rows.forEach(r=>{
    const s=el("div","stage"+(r.bad?" bad":"")+(r.quiet?" quiet":""));const row=el("div","row");if(r.title)s.title=r.title;
    row.append(el("span","name",r.name),el("span","muted",r.info),el("span","mono muted",r.ms!=null?Math.round(r.ms)+" ms":""));
    s.appendChild(row);
    if(r.ms!=null){const t=el("div","track");const f=el("div","fill"+(r.bad?" bad":""));
      f.style.width=r.hits===0&&!r.bad?"0":Math.max(2,100*(r.ms||0)/maxMs)+"%";t.appendChild(f);s.appendChild(t);}   // 0 hits: an empty track
    box.appendChild(s);
  });
  const notes=new Set(d.notes||[]);
  $("#s-degraded").textContent=(d.degraded||[]).filter(x=>!notes.has(x)).join("\n")||"none";
  $("#s-notes").textContent=(d.notes||[]).join("\n")||"none";
  $("#s-trace").hidden=false;
}
async function runSearch(e){
  if(typeof MAP==="object")MAP.from=null;   // the way back belongs to the list it came from
  if(e)e.preventDefault();
  $("#s-err").textContent="";$("#s-copied").textContent="";$("#s-ans").hidden=true;
  let body;try{body=searchBody();}catch(err){$("#s-err").textContent="filters must be JSON";return;}
  if(!body.query){$("#s-err").textContent="enter a query";return;}
  body.compare=$("#s-cmp").checked;
  $("#s-status").textContent="searching…";ANSWER_SEQ++;
  $("#s-hits").textContent="";$("#s-cmphits").textContent="";
  $("#s-trace").hidden=true;$("#s-cmpbox").hidden=true;LAST_SEARCH=null;
  if(needsTenant()){SEARCH_SEQ++;SEARCH_T=tenant();$("#s-status").textContent="";$("#s-err").textContent=NEEDS_TENANT;return;}
  const t0=performance.now(), seq=++SEARCH_SEQ;SEARCH_T=tenant();
  let d;try{d=await j("/api/console/recall",{method:"POST",body:JSON.stringify(body)});}
  catch(err){if(seq===SEARCH_SEQ){$("#s-status").textContent="";$("#s-err").textContent=friendly(err.message);}return;}
  if(seq!==SEARCH_SEQ)return;
  LAST_SEARCH=body;LAST_TRACE=d.trace||null;
  const notes=new Set(d.notes||[]);const real=(d.degraded||[]).filter(x=>!notes.has(x));
  const st=$("#s-status");st.textContent=d.results.length+" result(s) · "+Math.round(performance.now()-t0)+" ms";
  if(real.length){st.append(" · ");st.appendChild(el("span","chip warn","degraded: "+real.join(", ")));}
  renderHits($("#s-hits"),d.results,body.query,false,body.tenant||"");
  renderTrace(d);
  const firstHit=$("#s-hits > li:not(.muted)");if(firstHit)firstHit.classList.add("sel");   // show the first hit's scoring
  $("#s-cmpbox").hidden=!d.without_reranker;
  const bNotes=new Set(d.without_reranker_notes||[]);
  const bReal=(d.without_reranker_degraded||[]).filter(x=>!bNotes.has(x));
  $("#s-cmpdeg").textContent=bReal.length?"This pass was degraded too: "+bReal.join(", "):"";
  if(d.without_reranker)renderHits($("#s-cmphits"),d.without_reranker,body.query,true,body.tenant||"");
}
$("#s-form").addEventListener("submit",runSearch);
$("#s-answer").addEventListener("click",async()=>{
  $("#s-err").textContent="";
  let body;try{body=searchBody();}catch(err){$("#s-err").textContent="filters must be JSON";return;}
  if(!body.query){$("#s-err").textContent="enter a query";return;}
  if(needsTenant()){ANSWER_SEQ++;$("#s-ans").hidden=true;$("#s-err").textContent=NEEDS_TENANT;return;}
  SEARCH_T=tenant();
  $("#s-ans").hidden=false;$("#s-ans").textContent="answering…";
  const seq=++ANSWER_SEQ;
  try{const d=await j("/api/console/answer",{method:"POST",body:JSON.stringify(body)});
    if(seq===ANSWER_SEQ)$("#s-ans").textContent=d.answer||"(no answer)";}
  catch(err){if(seq===ANSWER_SEQ)$("#s-ans").textContent=err.status===501?"No answer model is configured on this server.":friendly(err.message);}
});
$("#s-copy").addEventListener("click",async()=>{
  if(!LAST_SEARCH)return;
  const text="curl -sS -X POST "+location.origin+"/api/console/recall -H 'Content-Type: application/json' -H 'X-API-Key: <admin key>' -d '"+
    JSON.stringify(LAST_SEARCH).replace(/'/g,"'\\''")+"'";
  try{await navigator.clipboard.writeText(text);$("#s-copied").textContent="copied";}
  catch(e){$("#s-copied").textContent=text;}
});

// ---- memory record ----
let CUR_MEM=null, CUR_TENANT="", MEM_SEQ=0, MEM_ID="";  // MEM_ID: the id last submitted
function openMemory(id,tenantId){
  if(tenantId!=null)setTenant(tenantId,{silent:true});$("#m-id").value=id;
  CUR_TENANT=tenant();showTab("memory");loadMemory();   // CUR_TENANT first, so showTab does not load it twice
}
function memQuery(t){return t?"?tenant="+encodeURIComponent(t):"";}
async function loadMemory(e){
  if(e)e.preventDefault();
  $("#m-err").textContent="";$("#m-done").textContent="";
  const id=$("#m-id").value.trim();if(!id){$("#m-err").textContent="enter a memory id";return;}
  const t=tenant();MEM_ID=id;CUR_TENANT=t;   // the tenant this request is for, recorded before it is sent
  if(needsTenant()){MEM_SEQ++;CUR_TENANT=t;CUR_MEM=null;$("#m-card").hidden=true;$("#m-rawbox").hidden=true;$("#m-err").textContent=NEEDS_TENANT;return;}
  const seq=++MEM_SEQ;CUR_MEM=null;$("#m-card").hidden=true;$("#m-rawbox").hidden=true;
  let d;try{d=await j("/api/console/memory/"+encodeURIComponent(id)+memQuery(t));}
  catch(err){if(seq===MEM_SEQ){CUR_TENANT=t;$("#m-err").textContent=err.status===404?"No memory with this id in "+tenantLabel(t)+". Pick another tenant at the top.":friendly(err.message);}return;}
  if(seq!==MEM_SEQ)return;
  CUR_MEM=d;CUR_TENANT=t;const p=d.payload||{};
  const badges=$("#m-badges");badges.textContent="";
  badges.appendChild(el("span","chip"+(d.invalidated_at?" retracted":" active"),d.invalidated_at?"retracted":"active"));
  if(p.tenant_id)badges.appendChild(el("span","chip","tenant "+p.tenant_id));
  badges.appendChild(el("span","mono muted",String(d.id)));
  $("#m-text").textContent=d.text??"(no text field)";
  const meta=$("#m-meta");meta.textContent="";
  const add=(k,v)=>metaRow(meta,k,v);
  add("source",p.source);add("timestamp",p.timestamp);add("indexed at",p.indexed_at);
  add("valid from",d.valid_from);add("valid until",d.valid_until);add("retracted at",d.invalidated_at);
  add("platform",p.platform);add("session",p.session_id);add("project",p.project);
  {const seq=MEM_SEQ;loadConnections(d.id,t,$("#m-graph"),$("#m-graph-note"),()=>seq===MEM_SEQ&&CUR_MEM===d);}
  $("#m-retract").disabled=!!d.invalidated_at;
  $("#m-raw").textContent=JSON.stringify(p,null,2);
  $("#m-card").hidden=false;$("#m-rawbox").hidden=false;
}
async function memAction(fn,countKey,okText){
  // Bind to the record on screen now; a completion after another record was
  // opened must not touch the new card.
  const seq=MEM_SEQ, scope=CUR_TENANT;
  $("#m-err").textContent="";$("#m-done").textContent="";
  let r;try{r=await fn();}catch(err){if(seq===MEM_SEQ)$("#m-err").textContent=err.message;return false;}
  if(seq!==MEM_SEQ)return false;
  if(!(r&&r[countKey]>0)){$("#m-err").textContent="nothing changed: the memory was not found in tenant "+(scope||"(default)");return false;}
  $("#m-done").textContent=okText;return true;
}
const memUrl=suffix=>"/api/console/memory/"+encodeURIComponent(CUR_MEM.id)+suffix+memQuery(CUR_TENANT);
async function reloadMemory(){if(!CUR_MEM)return;$("#m-id").value=String(CUR_MEM.id);const keep=$("#m-done").textContent;await loadMemory();$("#m-done").textContent=keep;}
$("#m-form").addEventListener("submit",loadMemory);
// ---- curation dialog: Retract, Retract with end date, Delete permanently ----
// One <dialog> (#cur-dialog) for all three; data-action says which is open.
// It shows the record, a before/after diff of the fields that change and the scope; Delete needs the typed id.
let CUR_ACTION=null;
function isoDate(v){
  const x=/^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2})(?::(\d{2})(?::(\d{2})(?:\.\d+)?)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$/.exec(v);
  if(v.length>64||!x)return false;
  const [y,m,d]=[+x[1],+x[2],+x[3]],dt=new Date(Date.UTC(2000,m-1,d));   // a leap year stands in for the calendar check
  const leapOk=!(m===2&&d===29)||(y%4===0&&(y%100!==0||y%400===0));
  return y>=1&&dt.getUTCMonth()===m-1&&dt.getUTCDate()===d&&leapOk&&(x[4]==null||+x[4]<24)&&(x[5]==null||+x[5]<60)&&(x[6]==null||+x[6]<60);}
function openCuration(action){
  if(!CUR_MEM)return;
  const d=CUR_MEM, p=d.payload||{}, dlg=$("#cur-dialog");
  const until=$("#m-until").value.trim();
  if(action==="retract-until"&&!until){$("#m-err").textContent="enter a date";return;}
  if(action==="retract-until"&&!isoDate(until)){$("#m-err").textContent="valid until must be an ISO date, for example 2026-12-31 or 2026-12-31T18:00Z";return;}
  CUR_ACTION={kind:action,until,seq:MEM_SEQ,id:String(d.id)};
  dlg.dataset.action=action;
  const title={retract:"Retract memory","retract-until":"Retract with end date",delete:"Delete permanently"}[action];
  $("#cur-title").textContent=title;
  $("#cur-id").textContent=String(d.id);
  const txt=String(d.text??"");$("#cur-text").textContent=txt.length>240?txt.slice(0,240)+"…":txt;
  const rec=$("#cur-rec");rec.textContent="";
  const addRec=(k,v)=>{if(v==null||v==="")return;rec.append(el("dt","",k),el("dd","",String(v)));};
  addRec("tenant",p.tenant_id||CUR_TENANT||"(default scope)");addRec("source",p.source);
  addRec("state",d.invalidated_at?"retracted":"active");
  // before/after of the fields this action changes
  const diff=$("#cur-diff");diff.textContent="";
  const row=(k,before,after)=>{const r=el("div","diff-row");
    r.append(el("span","k",k),el("span","old mono",before),el("span","arrow","→"),el("span","new mono",after));diff.appendChild(r);};
  const impact=$("#cur-impact");impact.textContent="";
  const li=t=>impact.appendChild(el("li","",t));
  const scope=p.tenant_id||CUR_TENANT||"the default scope";
  const graph=!!d.graph_lookup_available;
  $("#cur-warn").hidden=true;$("#cur-typed-row").hidden=true;$("#cur-typed").value="";
  const btn=$("#cur-confirm");btn.className="primary";btn.disabled=false;
  if(action==="retract"||action==="retract-until"){
    row("state",d.invalidated_at?"retracted":"active","retracted");
    row("invalidated_at",d.invalidated_at||"—","now (set by the server)");
    if(action==="retract-until")row("valid_until",d.valid_until||"—",until);
    li("1 memory in "+scope+". Other tenants are not touched.");
    li("The memory stays stored. Search skips it unless “include retracted” is ticked.");
    if(graph)li("Its connections in the graph (files, tags, facts) are not changed.");
    btn.textContent=action==="retract"?"Retract":"Retract until "+until;
    btn.className="warn-solid";
  }else{
    row("point","stored","deleted");
    li("Removes 1 memory from "+scope+". Other tenants are not touched.");
    li("Search will never return it again, with or without “include retracted”.");
    if(graph)li("Files, tags and entity facts in the graph stay; the facts lose their link to this memory.");
    const w=$("#cur-warn");w.hidden=false;
    w.textContent="This cannot be undone. Retract keeps the memory and its history; use it unless the data must be gone.";
    $("#cur-typed-row").hidden=false;
    btn.textContent="Delete permanently";btn.className="danger-solid";btn.disabled=true;
  }
  dlg.showModal();
  (action==="delete"?$("#cur-typed"):$("#cur-cancel")).focus();
}
$("#cur-typed").addEventListener("input",()=>{
  $("#cur-confirm").disabled=!CUR_ACTION||$("#cur-typed").value.trim()!==CUR_ACTION.id;});
$("#cur-cancel").addEventListener("click",()=>$("#cur-dialog").close("cancel"));
$("#cur-dialog").addEventListener("close",()=>{CUR_ACTION=null;$("#cur-dialog").dataset.action="";});
$("#cur-form").addEventListener("submit",async e=>{
  e.preventDefault();
  const a=CUR_ACTION;if(!a||$("#cur-confirm").disabled)return;
  // the record on screen changed since the dialog opened: do nothing
  if(a.seq!==MEM_SEQ||!CUR_MEM||String(CUR_MEM.id)!==a.id){$("#cur-dialog").close("stale");return;}
  $("#cur-confirm").disabled=true;
  $("#cur-dialog").close("confirm");
  if(a.kind==="retract"){
    if(await memAction(()=>j(memUrl("/invalidate"),{method:"POST",body:"{}"}),"invalidated","retracted"))await reloadMemory();
  }else if(a.kind==="retract-until"){
    if(await memAction(()=>j(memUrl("/invalidate"),{method:"POST",body:JSON.stringify({valid_until:a.until})}),
      "invalidated","retracted, valid until "+a.until))await reloadMemory();
  }else if(a.kind==="delete"){
    if(await memAction(()=>j(memUrl(""),{method:"DELETE"}),"deleted","deleted")){$("#m-card").hidden=true;$("#m-rawbox").hidden=true;CUR_MEM=null;MEM_ID="";}
  }
});
$("#m-retract").addEventListener("click",()=>openCuration("retract"));
$("#m-setuntil").addEventListener("click",()=>openCuration("retract-until"));
$("#m-delete").addEventListener("click",()=>openCuration("delete"));
$("#m-find").addEventListener("click",()=>{
  if(!CUR_MEM)return;
  $("#s-q").value=String(CUR_MEM.text||"").slice(0,200);
  setTenant(CUR_TENANT,{silent:true});$("#s-filters").value="";$("#s-asof").value="";$("#s-inv").checked=!!CUR_MEM.invalidated_at;
  SEARCH_T=tenant();showTab("search");runSearch();
});


// ---- keyboard: / search · j/k move · Enter open · Esc close ----
function activeTab(){const b=$("nav.tabs button.active");return b?b.dataset.tab:"browse";}
function navRows(){
  const t=activeTab();
  if(t==="browse")return $$("#rows tr[data-id]");
  if(t==="search")return $$("#s-hits > li:not(.muted)");
  return [];
}
function moveSel(step){
  const rows=navRows();if(!rows.length)return;
  let i=rows.findIndex(r=>r.classList.contains("sel"));
  i=i<0?(step>0?0:rows.length-1):Math.max(0,Math.min(rows.length-1,i+step));
  const r=rows[i];
  if(activeTab()==="browse"){openInspector(r);r.focus({preventScroll:true});}
  else{rows.forEach(x=>x.classList.toggle("sel",x===r));r.tabIndex=-1;r.focus({preventScroll:true});}
  r.scrollIntoView({block:"nearest"});
}
function openSel(){
  const r=navRows().find(x=>x.classList.contains("sel"));if(!r)return;
  if(activeTab()==="browse"){openInspector(r);return;}
  const b=[...r.querySelectorAll(".acts button")].find(x=>x.textContent==="Open");if(b)b.click();
}
$("#s-hits").addEventListener("click",e=>{
  if(e.target.closest("button"))return;
  const li=e.target.closest("li");if(!li||li.classList.contains("muted"))return;
  $$("#s-hits > li").forEach(x=>x.classList.toggle("sel",x===li));
});
document.addEventListener("keydown",e=>{
  if(e.defaultPrevented||e.metaKey||e.ctrlKey||e.altKey)return;
  if($("dialog[open]"))return;
  const t=e.target, tag=(t.tagName||"").toLowerCase();
  const typing=tag==="input"||tag==="textarea"||tag==="select"||t.isContentEditable;
  if(e.key==="Escape"){
    if(typing){t.blur();return;}
    if($("#b-insp")&&!$("#b-insp").hidden){e.preventDefault();$("#b-close").click();}
    else if(!$("#detail").hidden&&activeTab()==="browse"){e.preventDefault();closeInspector();}
    return;
  }
  if(typing)return;
  if(e.key==="/"){
    const f={browse:"#q",search:"#s-q",memory:"#m-id",map:"#mp-q"}[activeTab()];
    if(f&&!$(f).closest("[hidden]")){e.preventDefault();$(f).focus();$(f).select();}
    return;
  }
  if(activeTab()==="map")return;   // the map stage has its own keys
  if(e.key==="j"){e.preventDefault();moveSel(1);return;}
  if(e.key==="k"){e.preventDefault();moveSel(-1);return;}
  if(e.key==="m"&&activeTab()==="search"){const r=navRows().find(x=>x.classList.contains("sel")),b=r&&r.querySelector(".map-btn");
    if(b){e.preventDefault();b.click();}return;}
  if(e.key==="Enter"){
    if(tag==="button"||tag==="a"||tag==="summary")return;   // let the focused control act
    if(tag==="tr"&&t.dataset.id&&t.closest("#rows")){e.preventDefault();openInspector(t);return;}
    if(navRows().some(x=>x.classList.contains("sel"))){e.preventDefault();openSel();}
  }
});

// ---- boot / auth ----
async function loadBrowse(){await loadTenants();await loadOverview();await loadRecords();}
async function probeManage(){
  const key=KEY,live=()=>KEY===key;   // a lock (or a new key) during the probe stops it from changing the console
  // /api/keys is admin-only; 200 => admin console, 403 => read-only/no-auth mode,
  // 501 => admin console but keys are managed externally (verify-only backend,
  // e.g. OpenBao) — hide the Keys panel, keep quotas manageable.
  try{await loadKeys();if(live())$('nav.tabs button[data-tab="keys"]').hidden=false;}
  catch(e){
    if(e.status===403)return;          // not an admin console; stay read-only
    if(e.status!==501)throw e;         // 401 -> boot() keybar; others surface
  }
  if(!live())return;
  $("#mode").textContent="admin";
  $('nav.tabs button[data-tab="overview"]').hidden=false;
  $('nav.tabs button[data-tab="search"]').hidden=false;
  $('nav.tabs button[data-tab="memory"]').hidden=false;
  $('nav.tabs button[data-tab="map"]').hidden=false;
  $('nav.tabs button[data-tab="jobs"]').hidden=false;
  showTab("overview");
  // Quotas independently: a broken/unreadable quota store (503) must not hide the
  // otherwise-usable keys panel — and vice versa (external keys, local quotas).
  try{await loadQuotas();if(live())$('nav.tabs button[data-tab="quotas"]').hidden=false;}
  catch(e){/* leave the quotas tab hidden; the rest of the console still works */}
  // Audit tab is ALWAYS shown in admin mode: a configured-but-unreadable trail
  // must surface as a visible error (the read fails loud by design), not a
  // silently missing tab that masks the outage. Disabled auditing renders its
  // own how-to-enable notice inside the tab.
  try{await loadAudit();}
  catch(e){$("#a-status").textContent="audit log unreadable: "+e.message;$("#a-rows").innerHTML="";}
  if(live())$('nav.tabs button[data-tab="audit"]').hidden=false;
  // Learning: shown only when the server opted in (404 otherwise, the route does not exist)
  try{await j("/api/learning");if(live())$('nav.tabs button[data-tab="learning"]').hidden=false;}
  catch(e){/* not configured on this server */}
}
async function boot(){
  try{await loadBrowse();$("#keybar").hidden=true;
    if(!$$("main section[id^=tab-]").some(x=>!x.hidden))showTab("browse");   // after a lock every section is hidden
    await probeManage();}
  catch(e){
    if(e.status===401||e.status===403){$("#keybar").hidden=false;$("#mode").textContent="auth required";
      if(KEY)$("#keyerr").textContent=e.status===403?"This key works, but it is not an admin key. The console needs an admin service key.":"This key is not valid.";}
    else $("#status").textContent=e.message;
  }
}
$("#keygo").addEventListener("click",()=>{KEY=$("#key").value.trim();$("#keyerr").textContent="";
  if(!KEY){$("#keyerr").textContent="Paste a key first.";$("#key").focus();return;}boot();});
$("#key").addEventListener("keydown",e=>{if(e.key==="Enter")$("#keygo").click();});
boot();
