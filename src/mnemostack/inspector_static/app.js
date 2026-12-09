const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const esc=t=>String(t??"").replace(/[<&>"']/g,c=>({"<":"&lt;","&":"&amp;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
let KEY="";  // admin key, in-memory only (never persisted) — lost on reload by design
async function j(u,opts){
  opts=opts||{}; opts.headers=Object.assign({},opts.headers);
  if(KEY) opts.headers["X-API-Key"]=KEY;
  if(opts.body){opts.headers["Content-Type"]="application/json";}
  const r=await fetch(u,opts);
  const body=await r.text();
  if(!r.ok){let d;try{d=JSON.parse(body).detail}catch(e){d=body}
    const err=new Error((d||r.statusText)); err.status=r.status; throw err;}
  return body?JSON.parse(body):{};
}
function tenant(){return $("#tenant-manual").value.trim()||$("#tenant").value;}
function effBurst(q){return q.burst!=null?q.burst:(q.max_rps!=null?Math.max(1,Math.ceil(q.max_rps)):null);}

// ---- tabs ----
$$("nav.tabs button").forEach(b=>b.addEventListener("click",()=>{
  $$("nav.tabs button").forEach(x=>x.classList.remove("active"));b.classList.add("active");
  showTab(b.dataset.tab);
}));
function showTab(name){
  $$("nav.tabs button").forEach(x=>x.classList.toggle("active",x.dataset.tab===name));
  for(const t of ["overview","browse","search","memory","keys","quotas","jobs","audit"])$("#tab-"+t).hidden=(t!==name);
  if(name==="overview")loadConsoleOverview();
  if(name==="jobs"){loadJobs();loadAliases();}
}

// ---- browse ----
async function loadTenants(){
  const d=await j("/api/tenants?limit=1000");$("#ver").textContent="v"+d.version;
  const sel=$("#tenant");sel.innerHTML='<option value="">(all / unscoped)</option>';
  if(d.ok===false){$("#status").textContent=d.error||"tenant lookup failed";}
  const dl=$("#tenant-ids");dl.textContent="";
  for(const t of d.tenants){const o=document.createElement("option");o.value=t.id;o.textContent=t.id+" ("+t.count+")";sel.appendChild(o);
    const o2=document.createElement("option");o2.value=t.id;dl.appendChild(o2);}
}
async function loadOverview(){
  const d=await j("/api/overview?tenant="+encodeURIComponent(tenant()));
  const dep=(ok,label)=>`<div class="card"><b class="${ok===null?'off':ok?'ok':'bad'}">${ok===null?'—':ok?'up':'down'}</b>${label}</div>`;
  $("#cards").innerHTML=
    `<div class="card"><b>${d.points}</b>points</div>`+
    `<div class="card"><b>${d.invalidated}</b>invalidated</div>`+
    dep(d.qdrant,"qdrant")+dep(d.memgraph,"memgraph (graph)");
}
async function loadRecords(){
  $("#detail").hidden=true;$("#detail").textContent="";$("#status").textContent="loading…";
  const p=new URLSearchParams({tenant:tenant(),limit:"50"});
  if($("#q").value)p.set("q",$("#q").value);
  if($("#filters").value)p.set("filters",$("#filters").value);
  let d;try{d=await j("/api/records?"+p);}catch(e){$("#status").textContent=e.message;return;}
  if(d.error){$("#status").textContent=d.error;$("#rows").innerHTML="";window._recs={};return;}
  $("#status").textContent=d.records.length+" record(s)"+(d.mode?" · "+d.mode:"");
  $("#rows").innerHTML=d.records.map(r=>
    `<tr class="${r.invalidated?'stale':''}" data-id="${esc(r.id)}">
      <td class="mono">${esc(r.id).slice(0,12)}…</td><td>${esc(r.source)}</td>
      <td class="txt">${esc(r.text).slice(0,300)}</td>
      <td>${r.invalidated?'<span class="pill">stale</span>':''}</td></tr>`).join("");
  window._recs=Object.fromEntries(d.records.map(r=>[r.id,r]));
}
$("#rows").addEventListener("click",e=>{const tr=e.target.closest("tr");if(!tr)return;
  const r=window._recs[tr.dataset.id];if(!r)return;
  $("#detail").hidden=false;$("#detail").textContent=JSON.stringify(r,null,2);});
$("#tenant").addEventListener("change",()=>{loadOverview();loadRecords();});
$("#tenant-manual").addEventListener("change",()=>{loadOverview();loadRecords();});
$("#go").addEventListener("click",loadRecords);
$("#q").addEventListener("keydown",e=>{if(e.key==="Enter")loadRecords();});

// ---- keys management ----
async function loadKeys(){
  const d=await j("/api/keys");
  $("#k-rows").innerHTML=d.keys.map(k=>
    `<tr><td class="mono">${esc(k.id)}</td><td>${esc(k.tenant)}</td>
      <td>${(k.scopes||[]).map(s=>'<span class="pill">'+esc(s)+'</span>').join(" ")}</td>
      <td>${esc(k.label||"")}</td><td class="muted">${esc(k.created_at||"")}</td>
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
    $("#k-tenant").value="";$("#k-label").value="";await loadKeys();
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
  $("#a-status").textContent=d.skipped+" unparseable line(s) skipped"+(d.complete===false?" in the part read (earlier lines not checked)":"");
  $("#a-rows").innerHTML=d.events.slice().reverse().map(e=>
    `<tr><td>${esc((e.ts||"").replace("T"," ").slice(0,19))}</td><td>${esc(e.action)}</td>`+
    `<td>${esc(e.actor)}</td><td>${esc(e.tenant??"")}</td><td>${esc(e.outcome)}</td>`+
    `<td class="muted">${esc(JSON.stringify(e.details||{}))}</td></tr>`).join("");
}
$("#a-refresh").addEventListener("click",()=>loadAudit().catch(e=>{$("#a-status").textContent=e.message;}));

// ---- overview ----
const fmtN=n=>Number(n||0).toLocaleString("en-US");
let OVERVIEW_SEQ=0;
async function loadConsoleOverview(){
  const seq=++OVERVIEW_SEQ;
  $("#o-status").textContent="loading…";
  const q=new URLSearchParams({hours:$("#o-hours").value});const t=$("#o-tenant").value.trim();if(t)q.set("tenant",t);
  let d,live;
  try{[d,live]=await Promise.all([j("/api/console/overview?"+q),j(t?"/api/overview?tenant="+encodeURIComponent(t):"/api/overview?all_tenants=true")]);}
  catch(e){if(seq===OVERVIEW_SEQ)$("#o-status").textContent=e.message;return;}
  if(seq!==OVERVIEW_SEQ)return;
  $("#o-status").textContent=d.history_error?"history unreadable: "+d.history_error:"";$("#o-nohist").hidden=!!d.history||!!d.history_error;
  const tot=d.totals||{};const pct=tot.searches?(100*tot.degraded/tot.searches):0;
  const ms=v=>v==null?"n/a":Math.round(v)+" ms";
  const cards=[
    ["Memories",fmtN(live.points),fmtN(live.invalidated)+" retracted"],
    ["Qdrant",live.qdrant===null?"n/a":live.qdrant?"up":"down",""],
    ["Graph",live.memgraph===null?"not configured":live.memgraph?"up":"down",""],
  ];
  if(d.history){
    cards.push(["Searches",fmtN(tot.searches),"in range"],
      ["Degraded",pct.toFixed(1)+"%",fmtN(tot.degraded)+" searches"],
      ["Latency p50 / p95",ms(d.p50_latency_ms_estimate)+" / "+ms(d.p95_latency_ms_estimate),"estimate from buckets"],
      ["Embedded text",fmtN(d.embedded_chars)+" chars",d.embedding_cost_estimate!=null?"≈ $"+d.embedding_cost_estimate.toFixed(2)+" (estimate)":"no price set"]);
  }
  const k=$("#o-kpis");k.textContent="";
  for(const [label,value,note] of cards){const c=el("div","card");c.append(el("b","",value),el("span","",label));if(note)c.appendChild(el("small","",note));k.appendChild(c);}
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
$("#o-tenant").addEventListener("change",loadConsoleOverview);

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
    await loadKeys();try{await loadQuotas();}catch(_){}}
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
        const ol=el("ol");for(const h of hits)ol.appendChild(el("li","",String(h.text||"").slice(0,160)));col.appendChild(ol);grid.appendChild(col);}}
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
  const t=$("#s-tenant").value;if(t.trim())b.tenant=t;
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
    body.appendChild(el("p","text",compact?String(m.text||"").slice(0,240):m.text));
    if(!compact){
      const meta=el("div","meta");
      (m.retrievers||[]).forEach(r=>meta.appendChild(el("span","chip",r)));
      meta.appendChild(el("span","mono","score "+Number(m.score).toFixed(4)));
      if(m.source)meta.appendChild(el("span","",m.source));
      if(isRetracted(m))meta.appendChild(el("span","chip retracted","retracted"));
      body.appendChild(meta);
    }
    li.appendChild(body);
    if(!compact){
      const hitTenant=tenantId||String((m.metadata||{}).tenant_id||"");
      const acts=el("div","acts");
      if(!String(m.id).startsWith("graph:"))acts.appendChild(btn("Open",()=>openMemory(m.id,hitTenant)));
      const fb=(signal,b)=>async()=>{
        try{await j("/api/console/feedback",{method:"POST",body:JSON.stringify(Object.assign(
          {hit_id:String(m.id),signal,query,sources:m.retrievers||[]},
          hitTenant?{tenant:hitTenant}:{}))});
          b.textContent=signal==="useful"?"Marked useful":"Marked wrong";b.disabled=true;}
        catch(e){alert(e.message);}};
      const up=el("button","","Useful");up.type="button";up.addEventListener("click",fb("useful",up));
      const down=el("button","","Wrong");down.type="button";down.addEventListener("click",fb("irrelevant",down));
      acts.append(up,down);li.appendChild(acts);
    }
    list.appendChild(li);
  });
  if(!hits.length)list.appendChild(el("li","muted","no results"));
}
function renderTrace(d){
  const tr=d.trace||{};const box=$("#s-stages");box.textContent="";
  const rows=(tr.retrievers||[]).map(r=>({name:r.name,info:(r.ranked||[]).length+" hits"+(r.error?" · "+r.error:""),
    ms:r.latency_ms,bad:!!r.error}));
  const retried=!!tr.first_pass_fused;
  rows.push({name:retried?"fusion (first pass)":"fusion",info:(tr.first_pass_fused||tr.fused||[]).length+" ranked",ms:null,bad:false});
  (tr.stages||[]).forEach(s=>rows.push({name:"stage: "+s.name,info:(s.ranked||[]).length+" ranked",ms:null,bad:false}));
  if(tr.post_rerank)rows.push({name:"reranker",info:tr.post_rerank.length+" reordered",ms:null,bad:false});
  else if((d.degraded||[]).some(x=>x.startsWith("reranker")))rows.push({name:"reranker",info:"fell back",ms:null,bad:true});
  if(tr.budget)rows.push({name:"token budget",info:tr.budget.after.length+" of "+tr.budget.before.length+" kept",ms:null,bad:false});
  if(retried){
    if(tr.retry_budget)rows.push({name:"retry token budget",info:tr.retry_budget.after.length+" of "+tr.retry_budget.before.length+" kept",ms:null,bad:false});
    rows.push({name:"weak-recall retry merge",info:(tr.fused||[]).length+" ranked",ms:null,bad:false});
  }
  const maxMs=Math.max(1,...rows.map(r=>r.ms||0));
  rows.forEach(r=>{
    const s=el("div","stage");const row=el("div","row");
    row.append(el("span","name",r.name),el("span","muted",r.info),el("span","mono muted",r.ms!=null?Math.round(r.ms)+" ms":""));
    s.appendChild(row);
    if(r.ms!=null||r.bad){const t=el("div","track");const f=el("div","fill"+(r.bad?" bad":""));
      f.style.width=(r.bad&&r.ms==null?100:Math.max(2,100*(r.ms||0)/maxMs))+"%";t.appendChild(f);s.appendChild(t);}
    box.appendChild(s);
  });
  const notes=new Set(d.notes||[]);
  $("#s-degraded").textContent=(d.degraded||[]).filter(x=>!notes.has(x)).join("\n")||"none";
  $("#s-notes").textContent=(d.notes||[]).join("\n")||"none";
  $("#s-trace").hidden=false;
}
async function runSearch(e){
  if(e)e.preventDefault();
  $("#s-err").textContent="";$("#s-copied").textContent="";$("#s-ans").hidden=true;
  let body;try{body=searchBody();}catch(err){$("#s-err").textContent="filters must be JSON";return;}
  if(!body.query){$("#s-err").textContent="enter a query";return;}
  body.compare=$("#s-cmp").checked;
  $("#s-status").textContent="searching…";ANSWER_SEQ++;
  $("#s-hits").textContent="";$("#s-cmphits").textContent="";
  $("#s-trace").hidden=true;$("#s-cmpbox").hidden=true;LAST_SEARCH=null;
  const t0=performance.now(), seq=++SEARCH_SEQ;
  let d;try{d=await j("/api/console/recall",{method:"POST",body:JSON.stringify(body)});}
  catch(err){if(seq===SEARCH_SEQ){$("#s-status").textContent="";$("#s-err").textContent=err.message;}return;}
  if(seq!==SEARCH_SEQ)return;
  LAST_SEARCH=body;
  const notes=new Set(d.notes||[]);const real=(d.degraded||[]).filter(x=>!notes.has(x));
  $("#s-status").textContent=d.results.length+" result(s) · "+Math.round(performance.now()-t0)+" ms"+
    (real.length?" · degraded: "+real.join(", "):"");
  renderHits($("#s-hits"),d.results,body.query,false,body.tenant||"");
  renderTrace(d);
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
  $("#s-ans").hidden=false;$("#s-ans").textContent="answering…";
  const seq=++ANSWER_SEQ;
  try{const d=await j("/api/console/answer",{method:"POST",body:JSON.stringify(body)});
    if(seq===ANSWER_SEQ)$("#s-ans").textContent=d.answer||"(no answer)";}
  catch(err){if(seq===ANSWER_SEQ)$("#s-ans").textContent=err.status===501?"No answer model is configured on this server.":err.message;}
});
$("#s-copy").addEventListener("click",async()=>{
  if(!LAST_SEARCH)return;
  const text="curl -sS -X POST "+location.origin+"/api/console/recall -H 'Content-Type: application/json' -H 'X-API-Key: <admin key>' -d '"+
    JSON.stringify(LAST_SEARCH).replace(/'/g,"'\\''")+"'";
  try{await navigator.clipboard.writeText(text);$("#s-copied").textContent="copied";}
  catch(e){$("#s-copied").textContent=text;}
});

// ---- memory record ----
let CUR_MEM=null, CUR_TENANT="", MEM_SEQ=0;
function openMemory(id,tenantId){
  showTab("memory");$("#m-id").value=id;$("#m-tenant").value=tenantId||"";loadMemory();
}
function memQuery(t){return t?"?tenant="+encodeURIComponent(t):"";}
async function loadMemory(e){
  if(e)e.preventDefault();
  $("#m-err").textContent="";$("#m-done").textContent="";
  const id=$("#m-id").value.trim();if(!id){$("#m-err").textContent="enter a memory id";return;}
  const t=$("#m-tenant").value.trim()?$("#m-tenant").value:"";
  const seq=++MEM_SEQ;CUR_MEM=null;$("#m-card").hidden=true;$("#m-rawbox").hidden=true;
  let d;try{d=await j("/api/console/memory/"+encodeURIComponent(id)+memQuery(t));}
  catch(err){if(seq===MEM_SEQ)$("#m-err").textContent=err.message;return;}
  if(seq!==MEM_SEQ)return;
  CUR_MEM=d;CUR_TENANT=t;const p=d.payload||{};
  const badges=$("#m-badges");badges.textContent="";
  badges.appendChild(el("span","chip"+(d.invalidated_at?" retracted":""),d.invalidated_at?"retracted":"active"));
  if(p.tenant_id)badges.appendChild(el("span","chip","tenant "+p.tenant_id));
  badges.appendChild(el("span","mono muted",String(d.id)));
  $("#m-text").textContent=d.text??"(no text field)";
  const meta=$("#m-meta");meta.textContent="";
  const add=(k,v)=>{if(v==null||v==="")return;meta.append(el("dt","",k),el("dd","",typeof v==="object"?JSON.stringify(v):v));};
  add("source",p.source);add("timestamp",p.timestamp);add("indexed at",p.indexed_at);
  add("valid from",d.valid_from);add("valid until",d.valid_until);add("retracted at",d.invalidated_at);
  add("platform",p.platform);add("session",p.session_id);add("project",p.project);
  $("#m-graph").textContent=d.graph_lookup_available?(d.graph_facts.length?"":"none"):
    "Not available yet: the graph has no lookup by memory in this version.";
  if(d.graph_lookup_available&&d.graph_facts.length){
    $("#m-graph").textContent=d.graph_facts.map(f=>JSON.stringify(f)).join("\n");}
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
async function reloadMemory(){if(!CUR_MEM)return;$("#m-id").value=String(CUR_MEM.id);$("#m-tenant").value=CUR_TENANT;const keep=$("#m-done").textContent;await loadMemory();$("#m-done").textContent=keep;}
$("#m-form").addEventListener("submit",loadMemory);
$("#m-retract").addEventListener("click",async()=>{
  if(!CUR_MEM||!confirm("Retract this memory? It stays stored and can be found with \"include retracted\"."))return;
  if(await memAction(()=>j(memUrl("/invalidate"),{method:"POST",body:"{}"}),"invalidated","retracted"))await reloadMemory();
});
$("#m-setuntil").addEventListener("click",async()=>{
  const v=$("#m-until").value.trim();if(!CUR_MEM||!v){$("#m-err").textContent="enter a date";return;}
  if(!confirm("This retracts the memory now and records that it was valid until "+v+". Continue?"))return;
  if(await memAction(()=>j(memUrl("/invalidate"),{method:"POST",body:JSON.stringify({valid_until:v})}),
    "invalidated","retracted, valid until "+v))await reloadMemory();
});
$("#m-find").addEventListener("click",()=>{
  if(!CUR_MEM)return;showTab("search");
  $("#s-q").value=String(CUR_MEM.text||"").slice(0,200);
  $("#s-tenant").value=CUR_TENANT;$("#s-filters").value="";$("#s-asof").value="";$("#s-inv").checked=!!CUR_MEM.invalidated_at;runSearch();
});
$("#m-delete").addEventListener("click",async()=>{
  if(!CUR_MEM)return;
  const typed=prompt("This cannot be undone. Type the memory id to delete it permanently:");
  if(typed===null)return;
  if(typed.trim()!==String(CUR_MEM.id)){$("#m-err").textContent="id did not match; nothing deleted";return;}
  if(await memAction(()=>j(memUrl(""),{method:"DELETE"}),"deleted","deleted")){$("#m-card").hidden=true;$("#m-rawbox").hidden=true;CUR_MEM=null;}
});

// ---- boot / auth ----
async function loadBrowse(){await loadTenants();await loadOverview();await loadRecords();}
async function probeManage(){
  // /api/keys is admin-only; 200 => admin console, 403 => read-only/no-auth mode,
  // 501 => admin console but keys are managed externally (verify-only backend,
  // e.g. OpenBao) — hide the Keys panel, keep quotas manageable.
  try{await loadKeys();$('nav.tabs button[data-tab="keys"]').hidden=false;}
  catch(e){
    if(e.status===403)return;          // not an admin console; stay read-only
    if(e.status!==501)throw e;         // 401 -> boot() keybar; others surface
  }
  $("#mode").textContent="admin";
  $('nav.tabs button[data-tab="overview"]').hidden=false;
  $('nav.tabs button[data-tab="search"]').hidden=false;
  $('nav.tabs button[data-tab="memory"]').hidden=false;
  $('nav.tabs button[data-tab="jobs"]').hidden=false;
  showTab("overview");
  // Quotas independently: a broken/unreadable quota store (503) must not hide the
  // otherwise-usable keys panel — and vice versa (external keys, local quotas).
  try{await loadQuotas();$('nav.tabs button[data-tab="quotas"]').hidden=false;}
  catch(e){/* leave the quotas tab hidden; the rest of the console still works */}
  // Audit tab is ALWAYS shown in admin mode: a configured-but-unreadable trail
  // must surface as a visible error (the read fails loud by design), not a
  // silently missing tab that masks the outage. Disabled auditing renders its
  // own how-to-enable notice inside the tab.
  try{await loadAudit();}
  catch(e){$("#a-status").textContent="audit log unreadable: "+e.message;$("#a-rows").innerHTML="";}
  $('nav.tabs button[data-tab="audit"]').hidden=false;
}
async function boot(){
  try{await loadBrowse();$("#keybar").hidden=true;await probeManage();}
  catch(e){
    if(e.status===401){$("#keybar").hidden=false;$("#mode").textContent="auth required";
      if(KEY)$("#keyerr").textContent="invalid or non-admin key";}
    else $("#status").textContent=e.message;
  }
}
$("#keygo").addEventListener("click",()=>{KEY=$("#key").value.trim();$("#keyerr").textContent="";boot();});
$("#key").addEventListener("keydown",e=>{if(e.key==="Enter")$("#keygo").click();});
boot();
