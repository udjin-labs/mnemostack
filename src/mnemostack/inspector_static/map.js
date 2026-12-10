// ---- memory map (Map tab) ----
// Uses the helpers from app.js ($, j, el, tenant, showTab, openMemory, memQuery).
// Data: GET /api/console/map. Layout: a small force simulation run to rest
// before drawing (no wobble); positions of nodes that stay are kept on refocus.
"use strict";
const SVGNS="http://www.w3.org/2000/svg";
const MAP={data:null,focus:null,depth:1,similar:false,tenant:"",history:[],pos:new Map(),
  view:{k:1,x:0,y:0},sel:null,cursor:null,seq:0,hideKinds:new Set(),hideEdges:new Set()};
const NODE_KINDS=[["memory","Memories"],["file","Files"],["tag","Tags"],["group","Groups"],["entity","Entities"]];
const EDGE_KINDS=[["file_link","File links"],["from_file","From file"],["tag","Tags"],["in_group","Groups"],
  ["next","Session timeline"],["fact","Facts"],["mentions","Mentions"],["similar","Similar"]];
const EDGE_TEXT={file_link:["links to","linked from"],from_file:["source file","memory from this file"],
  tag:["tag","tagged file"],in_group:["in group","member"],next:["next in session","previous in session"],
  fact:["fact","fact"],mentions:["mentions","mentioned in"],similar:["similar","similar"]};
const svg=n=>document.createElementNS(SVGNS,n);
const attrs=(e,a)=>{for(const k in a)e.setAttribute(k,a[k]);return e;};
const reduced=()=>window.matchMedia&&matchMedia("(prefers-reduced-motion: reduce)").matches;
const clip=(s,n)=>{s=String(s??"");return s.length>n?s.slice(0,n-1)+"…":s;};

function nodeLabel(n){
  if(n.kind==="memory")return clip(n.text||n.label||n.id,40);
  if(n.kind==="group")return (n.field||"group")+": "+clip(n.value??n.label,28);
  if(n.kind==="tag")return "#"+String(n.label||n.id.slice(2)).replace(/^#/,"");
  return clip(n.label||n.path||n.name||n.id.slice(2),34);
}
function focusKindOf(n){return n.kind==="group"?["group",n.id]:
  n.kind==="memory"?["memory",n.id.slice(2)]:n.kind==="file"?["file",n.path||n.name||n.label]:
  n.kind==="tag"?["tag",String(n.label||n.id.slice(2)).replace(/^#/,"")]:["entity",n.label||n.id.slice(2)];}

// ---- open / fetch ----
function openMap(kind,value,t){
  if(MAP.focus)MAP.history.push({focus:MAP.focus,depth:MAP.depth});
  MAP.focus={kind,value:String(value)};
  MAP.tenant=t!=null?t:(MAP.tenant||tenant()||"");
  $("#mp-tenant").value=MAP.tenant;
  showTab("map");loadMap();
}
async function loadMap(){
  if(!MAP.focus){renderEmpty("start");return;}
  const seq=++MAP.seq, stage=$("#mp-stage");
  stage.classList.add("loading");$("#mp-err").textContent="";
  const q=new URLSearchParams({focus_kind:MAP.focus.kind,focus:MAP.focus.value,depth:String(MAP.depth),limit:"200"});
  if(MAP.tenant)q.set("tenant",MAP.tenant);
  if(MAP.similar)q.set("similar","true");
  let d;try{d=await j("/api/console/map?"+q);}
  catch(e){if(seq!==MAP.seq)return;stage.classList.remove("loading");$("#mp-err").textContent=e.message;return;}
  if(seq!==MAP.seq)return;
  MAP.data=d;MAP.sel=null;MAP.cursor=null;
  layout(d);draw(true);renderChrome();closePanel();
  const f=d.nodes.find(n=>n.focus)||d.nodes[0];if(f){MAP.cursor=f.id;markCursor();}
}

// ---- layout: force simulation run to rest ----
function layout(d){
  const nodes=d.nodes, idx=new Map(nodes.map((n,i)=>[n.id,i])), N=nodes.length;
  const focusId=(nodes.find(n=>n.focus)||nodes[0]||{}).id;
  const P=nodes.map((n,i)=>{const old=MAP.pos.get(n.id);if(old)return {x:old.x,y:old.y,vx:0,vy:0};
    const a=i*2.399963, r=40+12*Math.sqrt(i);return {x:r*Math.cos(a),y:r*Math.sin(a),vx:0,vy:0};});
  const E=d.edges.map(e=>[idx.get(e.source),idx.get(e.target),e.kind]).filter(e=>e[0]!=null&&e[1]!=null);
  // new nodes start next to a placed neighbour, so a refocus doesn't jump
  for(const [a,b] of E){const na=nodes[a],nb=nodes[b];
    if(!MAP.pos.has(nb.id)&&MAP.pos.has(na.id)){P[b].x=P[a].x+(Math.random()-.5)*40;P[b].y=P[a].y+(Math.random()-.5)*40;}
    if(!MAP.pos.has(na.id)&&MAP.pos.has(nb.id)){P[a].x=P[b].x+(Math.random()-.5)*40;P[a].y=P[b].y+(Math.random()-.5)*40;}}
  const fi=idx.get(focusId);
  let alpha=1;const ticks=N>150?220:300;
  for(let t=0;t<ticks;t++){
    for(let i=0;i<N;i++)for(let k=i+1;k<N;k++){      // repulsion
      let dx=P[k].x-P[i].x,dy=P[k].y-P[i].y,d2=dx*dx+dy*dy;if(d2<1){dx=Math.random()-.5;dy=Math.random()-.5;d2=1;}
      if(d2>360000)continue;const f=-2200*alpha/d2;P[i].vx+=dx*f;P[i].vy+=dy*f;P[k].vx-=dx*f;P[k].vy-=dy*f;}
    for(const [a,b,kind] of E){                       // springs
      const L=kind==="in_group"?120:kind==="similar"?150:100;
      const dx=P[b].x-P[a].x,dy=P[b].y-P[a].y,dist=Math.sqrt(dx*dx+dy*dy)||1,f=(dist-L)/dist*.08*alpha;
      P[a].vx+=dx*f;P[a].vy+=dy*f;P[b].vx-=dx*f;P[b].vy-=dy*f;}
    for(let i=0;i<N;i++){P[i].vx-=P[i].x*.003*alpha;P[i].vy-=P[i].y*.003*alpha;   // gentle centring
      P[i].vx*=.6;P[i].vy*=.6;P[i].x+=P[i].vx;P[i].y+=P[i].vy;}
    if(fi!=null){P[fi].x=0;P[fi].y=0;}
    alpha*=.985;
  }
  MAP.pos=new Map(nodes.map((n,i)=>[n.id,{x:P[i].x,y:P[i].y}]));
}

// ---- drawing ----
const R={memory:7,file:7,tag:8,group:8,entity:7};
function shapeFor(n){
  const g=svg("g");
  if(n.kind==="memory"){const r=n.focus?11:R.memory;
    if(n.focus)g.appendChild(attrs(svg("circle"),{r:r+5,class:"halo"}));
    g.appendChild(attrs(svg("circle"),{r,class:"shape"}));}
  else if(n.kind==="file")g.appendChild(attrs(svg("rect"),{x:-7,y:-7,width:14,height:14,rx:2,class:"shape"}));
  else if(n.kind==="tag")g.appendChild(attrs(svg("rect"),{x:-8,y:-8,width:16,height:16,rx:4,class:"shape"}));
  else if(n.kind==="group")g.appendChild(attrs(svg("path"),{d:"M-9 0 L-4.5 -8 L4.5 -8 L9 0 L4.5 8 L-4.5 8 Z",class:"shape"}));
  else g.appendChild(attrs(svg("path"),{d:"M0 -8 L8 0 L0 8 L-8 0 Z",class:"shape"}));
  if(n.focus&&n.kind!=="memory")g.insertBefore(attrs(svg("circle"),{r:14,class:"halo"}),g.firstChild);
  return g;
}
function visible(){
  const d=MAP.data;if(!d)return {nodes:[],edges:[]};
  const nodes=d.nodes.filter(n=>n.focus||!MAP.hideKinds.has(n.kind));
  const ids=new Set(nodes.map(n=>n.id));
  const edges=d.edges.filter(e=>ids.has(e.source)&&ids.has(e.target)&&!MAP.hideEdges.has(e.kind));
  return {nodes,edges};
}
function draw(fresh){
  const {nodes,edges}=visible(), eg=$("#mp-edges"), ng=$("#mp-nodes");
  eg.textContent="";ng.textContent="";
  const byId=new Map(nodes.map(n=>[n.id,n]));
  for(const e of edges){
    const a=MAP.pos.get(e.source),b=MAP.pos.get(e.target);if(!a||!b)continue;
    const dx=b.x-a.x,dy=b.y-a.y,len=Math.sqrt(dx*dx+dy*dy)||1,cut=e.directed?12:0;
    const line=attrs(svg("line"),{x1:a.x,y1:a.y,x2:b.x-dx/len*cut,y2:b.y-dy/len*cut,
      class:"edge e-"+e.kind,"data-s":e.source,"data-t":e.target});
    if(e.directed)line.setAttribute("marker-end","url(#mp-arrow)");
    eg.appendChild(line);
    if(e.kind==="similar"&&e.score!=null){
      const t=attrs(svg("text"),{x:(a.x+b.x)/2+4,y:(a.y+b.y)/2-4,class:"e-score"});t.textContent="cos "+Number(e.score).toFixed(2);eg.appendChild(t);}
  }
  for(const n of nodes){
    const p=MAP.pos.get(n.id);if(!p)continue;
    const g=attrs(svg("g"),{class:"node k-"+n.kind+(n.focus?" is-focus":"")+(n.state==="retracted"?" is-retracted":""),
      transform:"translate("+p.x+","+p.y+")","data-id":n.id,id:"mpn-"+cssId(n.id)});
    g.appendChild(shapeFor(n));
    const side=n.kind!=="memory", t=attrs(svg("text"),side?{x:13,y:4,class:"lbl"}:{x:0,y:(n.focus?11:7)+15,"text-anchor":"middle",class:"lbl"});
    t.textContent=nodeLabel(n);g.appendChild(t);
    if(n.kind==="memory"&&n.state==="retracted"){const tl=attrs(svg("text"),{x:0,y:(n.focus?11:7)+28,"text-anchor":"middle",class:"tagline"});tl.textContent="retracted";g.appendChild(tl);}
    if(n.kind==="group"&&n.count!=null&&n.shown!=null&&n.shown<n.count){const tl=attrs(svg("text"),{x:13,y:17,class:"tagline"});tl.textContent=n.shown+" of "+n.count;g.appendChild(tl);}
    ng.appendChild(g);
  }
  // label backgrounds: measured after insertion so they fit the text
  const lbls=[...ng.querySelectorAll("text.lbl")],boxes=lbls.map(t=>t.getBBox());
  lbls.forEach((t,i)=>{const b=boxes[i];
    t.parentNode.insertBefore(attrs(svg("rect"),{x:b.x-4,y:b.y-1,width:b.width+8,height:b.height+2,rx:3,class:"lbl-bg"}),t);});
  if(fresh)fit();else applyView();
  const stage=$("#mp-stage");stage.classList.remove("loading");
  if(!reduced()){stage.classList.remove("fade");void stage.offsetWidth;stage.classList.add("fade");}
  markSel();markCursor();
}
const cssId=id=>id.replace(/[^A-Za-z0-9_-]/g,c=>"_"+c.charCodeAt(0).toString(16));

// ---- view: fit, zoom, pan ----
function applyView(){const v=MAP.view;$("#mp-view").setAttribute("transform","translate("+v.x+","+v.y+") scale("+v.k+")");}
function fit(){
  const st=$("#mp-stage"),W=st.clientWidth||800,H=st.clientHeight||600;
  const ps=[...visible().nodes].map(n=>MAP.pos.get(n.id)).filter(Boolean);
  if(!ps.length){MAP.view={k:1,x:W/2,y:H/2};applyView();return;}
  let x0=Math.min(...ps.map(p=>p.x)),x1=Math.max(...ps.map(p=>p.x)),y0=Math.min(...ps.map(p=>p.y)),y1=Math.max(...ps.map(p=>p.y));
  x0-=40;x1+=160;y0-=40;y1+=60;
  const k=Math.max(.55,Math.min(1.6,Math.min(W/(x1-x0),H/(y1-y0))));
  MAP.view={k,x:W/2-k*(x0+x1)/2,y:H/2-k*(y0+y1)/2};applyView();
}
function zoomAt(f,cx,cy){const v=MAP.view,k=Math.max(.2,Math.min(4,v.k*f));
  v.x=cx-(cx-v.x)*k/v.k;v.y=cy-(cy-v.y)*k/v.k;v.k=k;applyView();}
function zoomCenter(f){const st=$("#mp-stage");zoomAt(f,st.clientWidth/2,st.clientHeight/2);}

// ---- selection, cursor, panel ----
function nodeById(id){return MAP.data&&MAP.data.nodes.find(n=>n.id===id);}
function markSel(){
  for(const g of $$("#mp-nodes .node"))g.classList.toggle("is-sel",g.dataset.id===MAP.sel);
  for(const l of $$("#mp-edges .edge"))l.classList.toggle("is-sel",!!MAP.sel&&(l.dataset.s===MAP.sel||l.dataset.t===MAP.sel));
}
function markCursor(){
  for(const g of $$("#mp-nodes .node"))g.classList.toggle("is-cursor",g.dataset.id===MAP.cursor);
  const n=MAP.cursor&&nodeById(MAP.cursor);
  $("#mp-live").textContent=n?n.kind+": "+nodeLabel(n):"";
}
function neighbours(id){
  const out=[];for(const e of visible().edges){
    if(e.source===id)out.push({id:e.target,e,dir:0});else if(e.target===id)out.push({id:e.source,e,dir:1});}
  return out;
}
function pathFromFocus(id){
  const {nodes,edges}=visible();const f=(nodes.find(n=>n.focus)||{}).id;if(!f||f===id)return null;
  const adj=new Map();for(const e of edges){(adj.get(e.source)||adj.set(e.source,[]).get(e.source)).push(e.target);(adj.get(e.target)||adj.set(e.target,[]).get(e.target)).push(e.source);}
  const prev=new Map([[f,null]]),q=[f];
  while(q.length){const c=q.shift();if(c===id)break;for(const n of adj.get(c)||[])if(!prev.has(n)){prev.set(n,c);q.push(n);}}
  if(!prev.has(id))return null;const p=[];for(let c=id;c!=null;c=prev.get(c))p.unshift(c);return p;
}
function select(id){
  MAP.sel=id;MAP.cursor=id;markSel();markCursor();
  const n=nodeById(id);if(!n){closePanel();return;}
  const p=$("#mp-panel");p.hidden=false;
  const head=$("#mp-p-badges");head.textContent="";
  head.append(el("span","chip k-"+n.kind,n.kind));
  if(n.kind==="memory")head.append(el("span","chip "+(n.state==="retracted"?"retracted":"active"),n.state||"active"));
  $("#mp-p-id").textContent=n.kind==="memory"?n.id.slice(2):"";
  $("#mp-p-text").textContent=n.kind==="memory"?(n.text||""):nodeLabel(n);
  const dl=$("#mp-p-meta");dl.textContent="";
  const add=(k,v)=>{if(v==null||v==="")return;dl.append(el("dt","",k),el("dd","mono",String(v)));};
  if(n.kind==="memory"){add("source",n.source);add("timestamp",n.timestamp);add("session",n.session_id);add("project",n.project);}
  if(n.kind==="file"){add("path",n.path||n.name);add("index root",n.index_root);}
  if(n.kind==="group"){add("field",n.field);add("value",n.value);add("memories",n.count);if(n.shown!=null)add("shown",n.shown);}
  add("tenant",MAP.tenant||"default scope");
  const path=pathFromFocus(id),pr=$("#mp-p-path");pr.textContent="";
  $("#mp-p-pathbox").hidden=!path;
  if(path){path.forEach((pid,i)=>{if(i)pr.append(el("span","muted","→"));
    pr.append(el("span","step"+(pid===id?" here":""),i===0?"focus":nodeLabel(nodeById(pid))));});
    pr.append(el("span","muted"," · "+(path.length-1)+" step"+(path.length>2?"s":"")));}
  const ul=$("#mp-p-conn");ul.textContent="";const nb=neighbours(id);$("#mp-p-ncount").textContent=String(nb.length);
  for(const c of nb){const m=nodeById(c.id);if(!m)continue;
    const b=el("button","conn");b.type="button";b.dataset.id=c.id;
    const sw=el("span","sw k-"+m.kind);b.append(sw,el("span","conn-name",nodeLabel(m)));
    let rel=(EDGE_TEXT[c.e.kind]||[c.e.kind,c.e.kind])[c.e.directed?c.dir:0];
    if(c.e.kind==="fact"&&c.e.predicate)rel=c.e.predicate+(c.dir?" (incoming)":"");
    if(c.e.kind==="similar"&&c.e.score!=null)rel+=" · cos "+Number(c.e.score).toFixed(2);
    b.append(el("span","muted small",rel));b.addEventListener("click",()=>select(c.id));
    ul.append(b);}
  $("#mp-p-open").hidden=n.kind!=="memory";
  $("#mp-p-focus").hidden=!!n.focus;
}
function closePanel(){$("#mp-panel").hidden=true;MAP.sel=null;markSel();}
function refocus(id){const n=nodeById(id);if(!n||n.focus)return;const [k,v]=focusKindOf(n);openMap(k,v,MAP.tenant);}

// ---- chrome: stat line, filters, notices, empty states ----
function renderChrome(){
  const d=MAP.data,{nodes,edges}=visible();
  $("#mp-stat").textContent="depth "+MAP.depth+" · "+nodes.length+" nodes · "+edges.length+" links · cap 200";
  for(const b of $$("#mp-kinds button[data-kind]")){const k=b.dataset.kind;
    const c=d.nodes.filter(n=>n.kind===k).length;b.querySelector(".n").textContent=String(c);
    b.hidden=!c;b.setAttribute("aria-pressed",String(!MAP.hideKinds.has(k)));}
  for(const b of $$("#mp-kinds button[data-edge]")){const k=b.dataset.edge;
    if(k==="similar"){b.setAttribute("aria-pressed",String(MAP.similar));continue;}
    const c=d.edges.filter(e=>e.kind===k).length;b.hidden=!c;b.setAttribute("aria-pressed",String(!MAP.hideEdges.has(k)));}
  for(const b of $$("#mp-depth button"))b.setAttribute("aria-pressed",String(Number(b.dataset.d)===MAP.depth));
  $("#mp-back").disabled=!MAP.history.length;
  const fchip=$("#mp-focus-chip"),f=d.nodes.find(n=>n.focus);
  fchip.hidden=!f;if(f){$("#mp-focus-name").textContent=nodeLabel(f);fchip.className="focus-chip k-"+f.kind;}
  const note=$("#mp-notice");note.textContent="";note.hidden=true;
  if(d.truncated){note.hidden=false;note.className="mp-notice warn";
    note.append(el("b","","Showing "+d.nodes.length+" nodes"),el("span",""," more exist around this focus."));
    if(MAP.depth===2){const b=el("button","","Depth 1");b.type="button";b.addEventListener("click",()=>{MAP.depth=1;loadMap();});note.append(b);}}
  else if(d.graph_error){note.hidden=false;note.className="mp-notice warn";note.append(el("span","","Graph lookup failed: "+d.graph_error+". Groups and similar links still work."));}
  else if(!d.graph_available){note.hidden=false;note.className="mp-notice";note.append(el("span","","No graph configured: files, tags, facts and file links are not shown. Groups and similar links still work."));}
  const lonely=d.nodes.length<=1;
  if(lonely)renderEmpty(d.graph_available||MAP.focus.kind==="memory"?"lonely":"nograph");else $("#mp-empty").hidden=true;
}
function renderEmpty(kind){
  const box=$("#mp-empty");box.textContent="";box.hidden=false;
  if(kind==="start"){box.append(el("b","","Pick a focus"),el("p","muted","Search a memory, a #tag, a file path or an entity above, or use Open in map from a record."));return;}
  if(kind==="nograph"){box.append(el("b","","No map for this server"),el("p","muted","This focus needs the graph, and this server has none configured. Browse and Search still work."));
    const b=el("button","","Open Browse");b.type="button";b.addEventListener("click",()=>showTab("browse"));box.append(b);return;}
  box.append(el("b","","No links yet"),el("p","muted","No source file, groups or facts link to this memory. Inferred links can still show memories with close embeddings."));
  if(!MAP.similar){const b=el("button","primary","Show similar (inferred)");b.type="button";b.addEventListener("click",()=>{MAP.similar=true;loadMap();});box.append(b);}
  const f=MAP.data&&MAP.data.nodes[0];
  if(f&&f.kind==="memory"){const o=el("button","","Open record");o.type="button";o.addEventListener("click",()=>openMemory(f.id.slice(2),MAP.tenant));box.append(o);}
}

// ---- focus search ----
// SUGG_T: input debounce; SUGG_SEQ: bumped by every new search and every dismiss, so stale work drops its result
let SUGG_SEQ=0,SUGG_T=0;
async function suggest(withMemories,fromRow){
  clearTimeout(SUGG_T);SUGG_T=0;const seq=++SUGG_SEQ;
  const v=$("#mp-q").value.trim(),ul=$("#mp-sugg"),a=document.activeElement;
  // never drop focus with the rows: a focused row (or the list about to hide) hands it back to the input
  if(ul.contains(a)&&(a!==ul||!v))$("#mp-q").focus();
  ul.textContent="";if(!v){ul.hidden=true;return;}
  const opts=[];
  if(v.startsWith("#"))opts.push(["tag",v.slice(1),"Tag "+v],["group","tags:"+v.slice(1),"Group tags: "+v.slice(1)]);
  else if(/[\/\\]|\.md$/i.test(v))opts.push(["file",v,"File "+v]);
  else if(/^[A-Za-z_]+:./.test(v))opts.push(["group",v,"Group "+v]);
  opts.push(["entity",v,"Entity "+v]);
  const add=(k,val,label,sub)=>{const li=el("li");li.setAttribute("role","option");li.tabIndex=-1;
    li.append(el("span","sw k-"+k),el("span","",label));if(sub)li.append(el("span","muted small",sub));
    li.addEventListener("click",()=>{$("#mp-stage").focus();ul.hidden=true;$("#mp-q").value="";openMap(k,val,$("#mp-tenant").value.trim());});ul.append(li);};
  opts.forEach(o=>add(o[0],o[1],o[2]));ul.hidden=false;
  if(!withMemories){
    const li=el("li","mp-search-mem");li.setAttribute("role","option");li.tabIndex=-1;
    li.append(el("span","sw k-memory"),el("span","","Search memories for “"+clip(v,40)+"”"),el("span","muted small","Enter"));
    // keep focus on the list itself while the row is replaced, so Escape and focus moves still reach the widget
    const run=()=>{ul.focus();suggest(true,true);};
    li.addEventListener("click",e=>{e.stopPropagation();run();});
    li.addEventListener("keydown",e=>{if(e.key==="Enter"){e.preventDefault();e.stopPropagation();run();}});
    ul.append(li);return;}
  const busy=el("li","muted small busy","Searching memories…");busy.tabIndex=-1;ul.append(busy);
  try{const body={query:v,limit:6};const t=$("#mp-tenant").value.trim();if(t)body.tenant=t;
    const d=await j("/api/console/recall",{method:"POST",body:JSON.stringify(body)});
    if(seq!==SUGG_SEQ||$("#mp-q").value.trim()!==v)return;
    busy.remove();ul.hidden=false;
    const rows=d.memories||d.results||[];
    for(const m of rows)add("memory",m.id,clip(m.text,70),"memory");
    if(!rows.length){const none=el("li","muted small","No memories match.");none.tabIndex=-1;ul.append(none);}
    const first=ul.querySelectorAll('li[role=option]')[opts.length];if(fromRow&&first&&document.activeElement===ul)first.focus();}
  catch(e){if(seq===SUGG_SEQ&&$("#mp-q").value.trim()===v){busy.textContent="Memory search failed: "+e.message;}}
}

// ---- events ----
function wireMap(){
  const stage=$("#mp-stage");
  for(const [k,label] of NODE_KINDS){const b=el("button","fchip");b.type="button";b.dataset.kind=k;
    b.append(el("span","sw k-"+k),el("span","",label),el("span","n mono",""));
    b.addEventListener("click",()=>{MAP.hideKinds.has(k)?MAP.hideKinds.delete(k):MAP.hideKinds.add(k);draw(false);renderChrome();});
    $("#mp-kinds-nodes").append(b);}
  for(const [k,label] of EDGE_KINDS){const b=el("button","fchip");b.type="button";b.dataset.edge=k;
    b.append(el("span","swl e-"+k),el("span","",label));if(k==="similar")b.append(el("span","n","inferred"));
    b.addEventListener("click",()=>{if(k==="similar"){MAP.similar=!MAP.similar;loadMap();return;}
      MAP.hideEdges.has(k)?MAP.hideEdges.delete(k):MAP.hideEdges.add(k);draw(false);renderChrome();});
    $("#mp-kinds-edges").append(b);}
  for(const b of $$("#mp-depth button"))b.addEventListener("click",()=>{MAP.depth=Number(b.dataset.d);loadMap();});
  $("#mp-back").addEventListener("click",()=>{const h=MAP.history.pop();if(!h)return;MAP.focus=h.focus;MAP.depth=h.depth;loadMap();});
  $("#mp-fit").addEventListener("click",fit);
  $("#mp-zin").addEventListener("click",()=>zoomCenter(1.25));
  $("#mp-zout").addEventListener("click",()=>zoomCenter(.8));
  $("#mp-clear").addEventListener("click",()=>{MAP.focus=null;MAP.data=null;$("#mp-edges").textContent="";$("#mp-nodes").textContent="";$("#mp-focus-chip").hidden=true;$("#mp-notice").hidden=true;closePanel();renderEmpty("start");});
  $("#mp-filters-toggle").addEventListener("click",()=>{const k=$("#mp-kinds");k.classList.toggle("open");
    $("#mp-filters-toggle").setAttribute("aria-expanded",String(k.classList.contains("open")));});
  // every dismiss path cancels the pending debounce and any in-flight memory search
  const cancelSugg=()=>{clearTimeout(SUGG_T);SUGG_T=0;SUGG_SEQ++;$("#mp-sugg").hidden=true;};
  $("#mp-sugg").tabIndex=-1;
  $("#mp-q").addEventListener("input",()=>{clearTimeout(SUGG_T);SUGG_T=setTimeout(()=>{SUGG_T=0;suggest(false);},150);});
  // close the list on any pointer press outside it and the focus box
  document.addEventListener("pointerdown",e=>{if(!e.target.closest("#mp-sugg,.mp-focusbox"))cancelSugg();});
  // focus moving to any control outside the input and the list dismisses it
  const leave=e=>{const r=e.relatedTarget;if(r&&r!==$("#mp-q")&&!$("#mp-sugg").contains(r))cancelSugg();};
  $("#mp-q").addEventListener("focusout",leave);$("#mp-sugg").addEventListener("focusout",leave);
  $("#mp-q").addEventListener("keydown",e=>{if(e.key==="ArrowDown"&&SUGG_T)suggest(false);  // flush a pending rebuild first
    const items=$$("#mp-sugg li");
    if(e.key==="ArrowDown"&&items.length){e.preventDefault();items[0].focus();}
    if(e.key==="Enter"&&$("#mp-q").value.trim()){e.preventDefault();suggest(true);}
    if(e.key==="Escape"){if(!$("#mp-sugg").hidden){e.preventDefault();e.stopPropagation();}cancelSugg();}});
  $("#mp-sugg").addEventListener("keydown",e=>{const items=$$("#mp-sugg li"),i=items.indexOf(document.activeElement);
    if(e.key==="ArrowDown"&&i<items.length-1){e.preventDefault();items[i+1].focus();}
    if(e.key==="ArrowUp"){e.preventDefault();(i>0?items[i-1]:$("#mp-q")).focus();}
    if(e.key==="Enter"&&i>=0){e.preventDefault();items[i].click();}
    if(e.key==="Escape"){e.preventDefault();e.stopPropagation();cancelSugg();$("#mp-q").focus();}});
  $("#mp-tenant").addEventListener("change",()=>{MAP.tenant=$("#mp-tenant").value.trim();if(MAP.focus)loadMap();});
  // nodes: click selects, double-click refocuses
  $("#mp-nodes").addEventListener("click",e=>{const g=e.target.closest(".node");if(g){select(g.dataset.id);stage.focus({preventScroll:true});}});
  $("#mp-nodes").addEventListener("dblclick",e=>{const g=e.target.closest(".node");if(g)refocus(g.dataset.id);});
  $("#mp-p-close").addEventListener("click",closePanel);
  $("#mp-p-focus").addEventListener("click",()=>{if(MAP.sel)refocus(MAP.sel);});
  $("#mp-p-open").addEventListener("click",()=>{const n=MAP.sel&&nodeById(MAP.sel);if(n&&n.kind==="memory")openMemory(n.id.slice(2),MAP.tenant);});
  // pan (drag, one or two pointers) and zoom (wheel, pinch)
  const pts=new Map();let last=null,pinch=null;
  stage.addEventListener("pointerdown",e=>{if(e.target.closest(".node,button,.mp-legend,.mp-zoom"))return;
    stage.setPointerCapture(e.pointerId);pts.set(e.pointerId,{x:e.clientX,y:e.clientY});last={x:e.clientX,y:e.clientY};
    if(pts.size===2){const [a,b]=[...pts.values()];pinch=Math.hypot(a.x-b.x,a.y-b.y);}});
  stage.addEventListener("pointermove",e=>{if(!pts.has(e.pointerId))return;pts.set(e.pointerId,{x:e.clientX,y:e.clientY});
    if(pts.size===2&&pinch){const [a,b]=[...pts.values()],d=Math.hypot(a.x-b.x,a.y-b.y),r=stage.getBoundingClientRect();
      zoomAt(d/pinch,(a.x+b.x)/2-r.left,(a.y+b.y)/2-r.top);pinch=d;return;}
    MAP.view.x+=e.clientX-last.x;MAP.view.y+=e.clientY-last.y;last={x:e.clientX,y:e.clientY};applyView();});
  const up=e=>{pts.delete(e.pointerId);if(pts.size<2)pinch=null;if(pts.size===1){const p=[...pts.values()][0];last={x:p.x,y:p.y};}};
  stage.addEventListener("pointerup",up);stage.addEventListener("pointercancel",up);
  stage.addEventListener("wheel",e=>{e.preventDefault();const r=stage.getBoundingClientRect();
    zoomAt(e.deltaY<0?1.12:1/1.12,e.clientX-r.left,e.clientY-r.top);},{passive:false});
  // keyboard: one tab stop; arrows move along links toward that direction
  stage.addEventListener("keydown",e=>{
    if(e.metaKey||e.ctrlKey||e.altKey)return;
    const dirs={ArrowRight:[1,0],ArrowLeft:[-1,0],ArrowDown:[0,1],ArrowUp:[0,-1]};
    if(dirs[e.key]){e.preventDefault();moveCursor(...dirs[e.key]);return;}
    if(e.key==="Enter"&&MAP.cursor){e.preventDefault();select(MAP.cursor);return;}
    if((e.key==="f"||e.key==="F")&&(MAP.cursor||MAP.sel)){e.preventDefault();refocus(MAP.cursor||MAP.sel);return;}
    if(e.key==="+"||e.key==="="){e.preventDefault();zoomCenter(1.25);return;}
    if(e.key==="-"||e.key==="_"){e.preventDefault();zoomCenter(.8);return;}
    if(e.key==="Escape"&&!$("#mp-panel").hidden){e.preventDefault();e.stopPropagation();closePanel();}
  });
  window.addEventListener("resize",()=>{if(MAP.data&&!$("#tab-map").hidden)fit();});
}
function moveCursor(dx,dy){
  const from=MAP.cursor||MAP.sel;if(!from)return;const p=MAP.pos.get(from);if(!p)return;
  let best=null,bs=-Infinity;
  for(const c of neighbours(from)){const q=MAP.pos.get(c.id);if(!q)continue;
    const vx=q.x-p.x,vy=q.y-p.y,d=Math.hypot(vx,vy)||1,cos=(vx*dx+vy*dy)/d;
    if(cos<.3)continue;const s=cos*2-d/400;if(s>bs){bs=s;best=c.id;}}
  if(best){MAP.cursor=best;markCursor();}
}
wireMap();
