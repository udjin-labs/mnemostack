// ---- memory map (Map tab) ----
// Uses the helpers from app.js ($, j, el, tenant, showTab, openMemory, memQuery).
// Data: GET /api/console/map. Layout: a small force simulation run to rest
// before drawing (no wobble); positions of nodes that stay are kept on refocus.
"use strict";
const SVGNS="http://www.w3.org/2000/svg";
const MAP={data:null,focus:null,depth:1,similar:false,tenant:"",history:[],pos:new Map(),cache:new Map(),
  view:{k:1,x:0,y:0},sel:null,cursor:null,seq:0,hideKinds:new Set(),hideEdges:new Set(),
  retracted:false,age:false,from:null,drawn:null};   // from: the search this map was opened from
const NODE_KINDS=[["memory","Memories"],["file","Files"],["tag","Tags"],["group","Groups"],["entity","Entities"]];
const EDGE_KINDS=[["file_link","File links"],["from_file","From file"],["tag","Tagged"],["in_group","In group"],
  ["next","Session timeline"],["fact","Facts"],["mentions","Mentions"],["similar","Similar"]];
const EDGE_TEXT={file_link:["links to","linked from"],from_file:["source file","memory from this file"],
  tag:["tag","tagged"],in_group:["in group","member"],next:["next in session","previous in session"],
  fact:["fact","fact"],mentions:["mentions","mentioned in"],similar:["similar","similar"]};
// only these kinds have a direction, so only they get an arrowhead
const DIRECTED=new Set(["file_link","next","fact"]);
const ARROW={file_link:"mp-arrow",next:"mp-arrow-mute",fact:"mp-arrow-teal"};
// memory tags arrive as groups of the "tags" field: they are drawn, counted and filtered as tags
const dispKind=n=>n.kind==="group"&&n.field==="tags"?"tag":n.kind;
const svg=n=>document.createElementNS(SVGNS,n);
const attrs=(e,a)=>{for(const k in a)e.setAttribute(k,a[k]);return e;};
const reduced=()=>window.matchMedia&&matchMedia("(prefers-reduced-motion: reduce)").matches;
const clip=(s,n)=>{s=String(s??"");return s.length>n?s.slice(0,n-1)+"…":s;};

function nodeLabel(n){
  if(n.kind==="memory")return clip(excerptLine(String(n.text||n.label||n.id)),40);
  if(n.kind==="group"&&n.field==="tags")return "#"+clip(n.value??n.label,28);
  if(n.kind==="group")return (n.field||"group")+": "+clip(n.value??n.label,28);
  if(n.kind==="tag")return "#"+String(n.label||n.id.slice(2)).replace(/^#/,"");
  return clip(n.label||n.path||n.name||n.id.slice(2),34);
}
function focusKindOf(n){return n.kind==="group"?["group",n.id]:
  n.kind==="memory"?["memory",n.id.slice(2)]:n.kind==="file"?["file",n.path||n.name||n.label,null,n.index_root]:
  n.kind==="tag"?["tag",String(n.label||n.id.slice(2)).replace(/^#/,"")]:["entity",n.label||n.id.slice(2)];}

// ---- open / fetch ----
// Search hit to map: the query stays as a chip with a way back to the same list and scroll position
function openMapFromSearch(id,t,query){const y=window.scrollY;openMap("memory",id,t,"m:"+id);MAP.from={query:String(query||""),y};renderChrome();}
function openMap(kind,value,t,sel,root){
  MAP.from=null;   // a map opened from anywhere else is not "from search"
  MAP.openSel=sel||null;   // the node whose panel opens on arrival
  if(MAP.focus)MAP.history.push({focus:MAP.focus,depth:MAP.depth,tenant:MAP.focusTenant});
  MAP.focus={kind,value:String(value)};
  if(kind==="file"&&root!=null)MAP.focus.root=String(root);   // a file name is unique only within its index root
  if(t!=null)setTenant(t,{silent:true});  // the record's tenant becomes the console's tenant
  MAP.tenant=tenant();
  showTab("map");loadMap();
}
async function loadMap(){
  if(!MAP.focus){renderChrome();renderEmpty("start");return;}
  MAP.tenant=tenant();MAP.focusTenant=MAP.tenant;   // the tenant this request is for, recorded before it is sent;
  // focusTenant survives a tenant change (clear marks MAP.tenant), so Previous focus returns to the right tenant
  if(needsTenant()){MAP.seq++;MAP.openSel=null;MAP.data=null;$("#mp-edges").textContent="";$("#mp-nodes").textContent="";closePanel();renderChrome();renderEmpty("error","tenant is required");return;}
  const seq=++MAP.seq, stage=$("#mp-stage");
  stage.classList.add("loading");$("#mp-err").textContent="";
  const q=new URLSearchParams({focus_kind:MAP.focus.kind,focus:MAP.focus.value,depth:String(MAP.depth),limit:"200"});
  if(MAP.tenant)q.set("tenant",MAP.tenant);
  if(MAP.focus.root!=null)q.set("focus_root",MAP.focus.root);
  if(MAP.similar)q.set("similar","true");
  if(MAP.retracted)q.set("include_retracted","true");   // off by default, as in Search; the server leaves them out
  let d;try{d=await j("/api/console/map?"+q);}
  catch(e){if(seq!==MAP.seq)return;MAP.openSel=null;stage.classList.remove("loading");  // the message goes in the map box, not twice
    MAP.data=null;MAP.cursor=null;$("#mp-edges").textContent="";$("#mp-nodes").textContent="";closePanel();renderChrome();renderEmpty("error",e.message);return;}
  if(seq!==MAP.seq)return;
  MAP.data=d;MAP.sel=null;MAP.cursor=null;
  layout(d);draw(true);renderChrome();closePanel();
  const f=d.nodes.find(n=>n.focus)||d.nodes[0];if(f){MAP.cursor=f.id;markCursor();}
  // a hit opened from Search lands with its record panel open: that is what the person came to see
  const want=MAP.openSel;MAP.openSel=null;if(want&&nodeById(want))select(want);
}

// ---- layout: force simulation run to rest ----
function layout(d){
  const nodes=d.nodes, idx=new Map(nodes.map((n,i)=>[n.id,i])), N=nodes.length;
  const focusId=(nodes.find(n=>n.focus)||nodes[0]||{}).id;
  // keep the picture stable. Known positions come from this focus's own earlier picture (so a toggle and its undo
  // give the same picture), else from the picture on screen shifted so the new focus sits at the origin.
  if(MAP.posTenant!==MAP.tenant){MAP.pos=new Map();MAP.cache=new Map();MAP.posTenant=MAP.tenant;}  // one tenant's picture
  const cached=MAP.cache.get(focusId);let known;
  if(cached)known=new Map([...cached].map(([k,p])=>[k,{x:p.x,y:p.y}]));
  else{known=MAP.pos;const fo=known.get(focusId);if(fo&&(fo.x||fo.y)){const sx=fo.x,sy=fo.y;for(const p of known.values()){p.x-=sx;p.y-=sy;}}}
  const P=nodes.map((n,i)=>{const old=known.get(n.id);if(old)return {x:old.x,y:old.y,vx:0,vy:0};
    const a=i*2.399963, r=40+12*Math.sqrt(i);return {x:r*Math.cos(a),y:r*Math.sin(a),vx:0,vy:0};});
  const E=d.edges.map(e=>[idx.get(e.source),idx.get(e.target),e.kind]).filter(e=>e[0]!=null&&e[1]!=null);
  // new nodes start next to a placed neighbour, so a refocus doesn't jump
  for(const [a,b] of E){const na=nodes[a],nb=nodes[b];
    if(!known.has(nb.id)&&known.has(na.id)){P[b].x=P[a].x+(Math.random()-.5)*40;P[b].y=P[a].y+(Math.random()-.5)*40;}
    if(!known.has(na.id)&&known.has(nb.id)){P[a].x=P[b].x+(Math.random()-.5)*40;P[a].y=P[b].y+(Math.random()-.5)*40;}}
  // same focus as on screen: known nodes stay put (a toggle and its undo give the same picture) and only new
  // nodes settle; a new focus lays everything out again, starting from the known positions
  const fi=idx.get(focusId), keep=known.has(focusId), placed=nodes.map(n=>keep&&known.has(n.id)), fresh=placed.filter(x=>!x).length;
  const rate=placed.map(p=>p?0:1);
  let alpha=1;const ticks=fresh===0?0:N>150?220:300;
  for(let t=0;t<ticks;t++){
    for(let i=0;i<N;i++)for(let k=i+1;k<N;k++){      // repulsion
      let dx=P[k].x-P[i].x,dy=P[k].y-P[i].y,d2=dx*dx+dy*dy;if(d2<1){dx=Math.random()-.5;dy=Math.random()-.5;d2=1;}
      if(d2>360000)continue;const f=-2200*alpha/d2;P[i].vx+=dx*f;P[i].vy+=dy*f;P[k].vx-=dx*f;P[k].vy-=dy*f;}
    for(const [a,b,kind] of E){                       // springs
      const L=kind==="in_group"?120:kind==="similar"?150:100;
      const dx=P[b].x-P[a].x,dy=P[b].y-P[a].y,dist=Math.sqrt(dx*dx+dy*dy)||1,f=(dist-L)/dist*.08*alpha;
      P[a].vx+=dx*f;P[a].vy+=dy*f;P[b].vx-=dx*f;P[b].vy-=dy*f;}
    for(let i=0;i<N;i++){P[i].vx-=P[i].x*.003*alpha;P[i].vy-=P[i].y*.003*alpha;   // gentle centring
      P[i].vx*=.6;P[i].vy*=.6;P[i].x+=P[i].vx*rate[i];P[i].y+=P[i].vy*rate[i];}
    if(fi!=null){P[fi].x=0;P[fi].y=0;}
    alpha*=.985;
  }
  MAP.pos=new Map(nodes.map((n,i)=>[n.id,{x:P[i].x,y:P[i].y}]));
  const pic=cached||new Map();nodes.forEach((n,i)=>pic.set(n.id,{x:P[i].x,y:P[i].y}));   // this focus's picture, kept for its toggles
  MAP.cache.delete(focusId);MAP.cache.set(focusId,pic);if(MAP.cache.size>50)MAP.cache.delete(MAP.cache.keys().next().value);
}

// ---- drawing ----
const R={memory:7,file:7,tag:8,group:9,entity:8};
const hex=r=>`M${-r} 0 L${-r/2} ${-r*.89} L${r/2} ${-r*.89} L${r} 0 L${r/2} ${r*.89} L${-r/2} ${r*.89} Z`;
const diamond=r=>`M0 ${-r} L${r} 0 L0 ${r} L${-r} 0 Z`;
function shapeFor(n){
  const g=svg("g"),k=dispKind(n),s=n.focus?1.5:1,r=R[k]*s;
  if(n.focus)g.appendChild(attrs(svg("circle"),{r:Math.round(r+7),class:"halo"}));
  if(k==="memory")g.appendChild(attrs(svg("circle"),{r,class:"shape"}));
  else if(k==="file"||k==="tag")g.appendChild(attrs(svg("rect"),{x:-r,y:-r,width:2*r,height:2*r,rx:k==="tag"?4:2,class:"shape"}));
  else if(k==="group")g.appendChild(attrs(svg("path"),{d:hex(r),class:"shape"}));
  else g.appendChild(attrs(svg("path"),{d:diamond(r),class:"shape"}));
  return g;
}
function visible(){
  const d=MAP.data;if(!d)return {nodes:[],edges:[]};
  const nodes=d.nodes.filter(n=>n.focus||!MAP.hideKinds.has(dispKind(n)));
  const ids=new Set(nodes.map(n=>n.id));
  const edges=d.edges.filter(e=>ids.has(e.source)&&ids.has(e.target)&&!MAP.hideEdges.has(e.kind));
  return {nodes,edges};
}
function draw(fresh){
  const {nodes,edges}=visible(), eg=$("#mp-edges"), ng=$("#mp-nodes");
  eg.textContent="";ng.textContent="";
  const byId=new Map(nodes.map(n=>[n.id,n])),retr=id=>(byId.get(id)||{}).state==="retracted";
  // nodes a filter brings back fade in where they were laid out; a new map fades as a whole
  const enter=!fresh&&MAP.drawn&&!reduced()?new Set(nodes.filter(n=>!MAP.drawn.has(n.id)).map(n=>n.id)):null;
  MAP.drawn=new Set(nodes.map(n=>n.id));
  for(const e of edges){
    const a=MAP.pos.get(e.source),b=MAP.pos.get(e.target);if(!a||!b)continue;
    const dir=DIRECTED.has(e.kind),tn=byId.get(e.target),dx=b.x-a.x,dy=b.y-a.y,len=Math.sqrt(dx*dx+dy*dy)||1;
    const cut=dir?(tn&&tn.focus?20:13):0;
    const line=attrs(svg("line"),{x1:a.x,y1:a.y,x2:b.x-dx/len*cut,y2:b.y-dy/len*cut,
      class:"edge e-"+e.kind+(retr(e.source)||retr(e.target)?" to-retr":"")+(enter&&(enter.has(e.source)||enter.has(e.target))?" enter":""),"data-s":e.source,"data-t":e.target});
    if(dir){line.setAttribute("marker-end","url(#"+ARROW[e.kind]+")");line.dataset.arrow=ARROW[e.kind];}
    if(e.kind==="fact"){   // the relation shows on hover and when an end is selected, and as a tooltip
      const fg=attrs(svg("g"),{class:"fact-g","data-s":e.source,"data-t":e.target});
      const rel=relText(e);
      const hit=attrs(svg("line"),{x1:a.x,y1:a.y,x2:b.x,y2:b.y,class:"edge-hit"});
      const tt=svg("title");tt.textContent=rel;hit.appendChild(tt);
      const lg=labelGroup((a.x+b.x)/2,(a.y+b.y)/2);
      const lab=attrs(svg("text"),{x:0,y:-5,"text-anchor":"middle",class:"e-rel"});lab.textContent=e.predicate||"fact";lg.appendChild(lab);
      fg.append(hit,line,lg);eg.appendChild(fg);continue;}
    eg.appendChild(line);
    if(e.kind==="similar"&&e.score!=null){
      const t=attrs(svg("text"),{x:(a.x+b.x)/2+4,y:(a.y+b.y)/2-4,class:"e-score"});t.textContent="cos "+Number(e.score).toFixed(2);eg.appendChild(t);}
  }
  for(const n of nodes){
    const p=MAP.pos.get(n.id);if(!p)continue;
    const g=attrs(svg("g"),{class:"node k-"+dispKind(n)+(n.focus?" is-focus":"")+(n.state==="retracted"?" is-retracted":"")
      +(MAP.age?ageClass(n):"")+(enter&&enter.has(n.id)?" enter":""),
      transform:"translate("+p.x+","+p.y+")","data-id":n.id,id:"mpn-"+cssId(n.id)});
    g.appendChild(shapeFor(n));
    const sz=R[dispKind(n)]*(n.focus?1.5:1),side=n.kind!=="memory";
    // labels sit in a group anchored at the node's edge and scaled by 1/zoom, so they read at a fixed size
    const lg=side?labelGroup(sz,0):labelGroup(0,sz);g.appendChild(lg);
    const t=attrs(svg("text"),side?{x:7,y:4,class:"lbl"}:{x:0,y:15,"text-anchor":"middle",class:"lbl"});
    t.textContent=nodeLabel(n);lg.appendChild(t);
    if(n.kind==="memory"&&n.state==="retracted"){const tl=attrs(svg("text"),{x:0,y:28,"text-anchor":"middle",class:"tagline"});tl.textContent="retracted";lg.appendChild(tl);}
    if(n.kind==="group"&&n.count!=null&&n.shown!=null&&n.shown<n.count){const tl=attrs(svg("text"),{x:7,y:17,class:"tagline"});tl.textContent=n.shown+" of "+n.count;lg.appendChild(tl);}
    ng.appendChild(g);
  }
  scaleLabels(true);
  // label backgrounds: measured in the label's own units after insertion, so they fit the text at any zoom
  const lbls=[...ng.querySelectorAll("text.lbl")],boxes=lbls.map(t=>t.getBBox());
  lbls.forEach((t,i)=>{const b=boxes[i];
    t.parentNode.insertBefore(attrs(svg("rect"),{x:b.x-5,y:b.y-1,width:b.width+10,height:b.height+2,rx:3,class:"lbl-bg"}),t);});
  if(fresh)fit();else applyView();
  const stage=$("#mp-stage");stage.classList.remove("loading");
  if(fresh&&!reduced()){stage.classList.remove("fade");void stage.offsetWidth;stage.classList.add("fade");}
  markSel();markCursor();
}
// age shading: four named steps by the memory's timestamp; no timestamp, no shading; other kinds never
const AGE_STEPS=[[7,"last 7 days"],[30,"30 days"],[90,"90 days"],[Infinity,"older"]];
// timestamps arrive as ISO text or as epoch seconds or milliseconds (the configured timestamp format)
const tsMs=v=>typeof v==="number"?(v>=1e12?v:v*1000):/^\d+(\.\d+)?$/.test(String(v))?tsMs(Number(v)):Date.parse(v);
function ageClass(n){if(n.kind!=="memory"||n.timestamp==null||n.timestamp==="")return "";const t=tsMs(n.timestamp);if(!isFinite(t))return "";
  const days=(Date.now()-t)/864e5,i=AGE_STEPS.findIndex(([d])=>days<=d);return i>0?" age-"+i:"";}
const cssId=id=>id.replace(/[^A-Za-z0-9_-]/g,c=>"_"+c.charCodeAt(0).toString(16));

// ---- view: fit, zoom, pan ----
function applyView(){const v=MAP.view;$("#mp-view").setAttribute("transform","translate("+v.x+","+v.y+") scale("+v.k+")");scaleLabels();}
function labelGroup(x,y){return attrs(svg("g"),{class:"lblg","data-x":x,"data-y":y});}
function scaleLabels(force){const k=MAP.view.k||1;if(!force&&k===MAP.lblK)return;MAP.lblK=k;const s=1/k;
  for(const g of $$("#mp-view .lblg"))g.setAttribute("transform","translate("+g.dataset.x+","+g.dataset.y+") scale("+s+")");}
const CLEAR=56;   // px kept free on the right and bottom for the zoom buttons and the key bar
function fit(anim){
  MAP.userView=false;FIT_SEQ++;
  const st=$("#mp-stage"),W=(st.clientWidth||800)-CLEAR,H=(st.clientHeight||600)-CLEAR;
  const ps=[...visible().nodes].map(n=>MAP.pos.get(n.id)).filter(Boolean);
  let to;
  if(!ps.length)to={k:1,x:W/2,y:H/2};
  else{
    // the drawn extent, labels included, so no label is cut at an edge; positions only before the first draw.
    // Labels keep a fixed screen size, so their extent depends on the zoom: measure again at the zoom found.
    const saved=MAP.view.k;let k=saved,box;
    for(let pass=0;pass<3;pass++){let x0,x1,y0,y1,bb=null;
      MAP.view.k=k;scaleLabels();try{bb=$("#mp-nodes").getBBox();}catch(e){}
      if(bb&&bb.width){x0=bb.x-16;x1=bb.x+bb.width+16;y0=bb.y-16;y1=bb.y+bb.height+16;}
      else{x0=Math.min(...ps.map(p=>p.x))-40;x1=Math.max(...ps.map(p=>p.x))+160;y0=Math.min(...ps.map(p=>p.y))-40;y1=Math.max(...ps.map(p=>p.y))+60;}
      const nk=Math.max(.4,Math.min(1,Math.min(W/(x1-x0),H/(y1-y0))));   // a small map stays at 100%: a close-up, not stretched
      box=[x0,x1,y0,y1];if(Math.abs(nk-k)<.01){k=nk;break;}k=nk;
      if(pass===2){MAP.view.k=k;scaleLabels();try{const b=$("#mp-nodes").getBBox();if(b.width)box=[b.x-16,b.x+b.width+16,b.y-16,b.y+b.height+16];}catch(e){}}}
    MAP.view.k=saved;scaleLabels();
    to={k,x:W/2-k*(box[0]+box[1])/2,y:H/2-k*(box[2]+box[3])/2};}
  if(!anim||reduced()){MAP.view=to;applyView();return;}
  const from={...MAP.view},t0=performance.now(),id=FIT_SEQ;
  const step=now=>{if(id!==FIT_SEQ)return;const u=Math.min(1,(now-t0)/160),e=1-Math.pow(1-u,3);
    MAP.view={k:from.k+(to.k-from.k)*e,x:from.x+(to.x-from.x)*e,y:from.y+(to.y-from.y)*e};applyView();if(u<1)requestAnimationFrame(step);};
  requestAnimationFrame(step);
}
let FIT_SEQ=0;
const refitSoon=()=>requestAnimationFrame(()=>{if(MAP.data&&!MAP.userView)fit(true);});   // after the panel changes the stage width; a view the user moved stays
function zoomAt(f,cx,cy){MAP.userView=true;FIT_SEQ++;const v=MAP.view,k=Math.max(.2,Math.min(4,v.k*f));
  v.x=cx-(cx-v.x)*k/v.k;v.y=cy-(cy-v.y)*k/v.k;v.k=k;applyView();}
function zoomCenter(f){const st=$("#mp-stage");zoomAt(f,st.clientWidth/2,st.clientHeight/2);}

// ---- selection, cursor, panel ----
function nodeById(id){return MAP.data&&MAP.data.nodes.find(n=>n.id===id);}
function markSel(){
  // with nothing selected the focus counts as selected, so its own neighbours keep full strength under age shading
  const anchor=MAP.sel||(MAP.data&&(MAP.data.nodes.find(n=>n.focus)||{}).id),near=new Set();
  if(anchor)for(const e of visible().edges){if(e.source===anchor)near.add(e.target);if(e.target===anchor)near.add(e.source);}
  for(const g of $$("#mp-nodes .node")){g.classList.toggle("is-sel",g.dataset.id===MAP.sel);g.classList.toggle("near",near.has(g.dataset.id));}
  for(const l of $$("#mp-edges .edge, #mp-edges .fact-g")){const on=!!MAP.sel&&(l.dataset.s===MAP.sel||l.dataset.t===MAP.sel);
    l.classList.toggle("is-sel",on);   // a fact keeps its own teal: the highlight is width, not colour
    if(l.dataset.arrow)l.setAttribute("marker-end","url(#"+(on&&!l.classList.contains("e-fact")?"mp-arrow-sel":l.dataset.arrow)+")");}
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
  const p=$("#mp-panel"),was=p.hidden;p.hidden=false;if(was)refitSoon();
  const head=$("#mp-p-badges");head.textContent="";
  head.append(el("span","chip k-"+dispKind(n),n.kind==="group"&&n.field==="tags"?"tag":n.kind));
  if(n.kind==="memory")head.append(el("span","chip "+(n.state==="retracted"?"retracted":"active"),n.state||"active"));
  $("#mp-p-id").textContent=n.kind==="memory"?n.id.slice(2):"";
  // a memory reads as in Search: heading as title, Markdown as plain words, #tags as chips
  const tx=$("#mp-p-text");tx.textContent="";
  if(n.kind==="memory"){const x=excerpt(n.text||"");
    if(x.title)tx.append(el("p","mp-p-title",x.title));
    if(x.body)tx.append(el("p","",x.body));
    if(x.tags.length){const tg=el("div","hit-tags");for(const t of x.tags)tg.append(el("span","tagchip","#"+t));tx.append(tg);}}
  else tx.textContent=nodeLabel(n);
  const dl=$("#mp-p-meta");dl.textContent="";
  const add=(k,v)=>metaRow(dl,k,v,"mono");
  if(n.kind==="memory"){add("retracted at",n.retracted_at);add("source",n.source);add("timestamp",n.timestamp);add("session",n.session_id);add("project",n.project);}
  if(n.kind==="tag"&&n.count!=null)add("memories",n.count);
  if(n.kind==="file"){add("path",n.path||n.name);add("index root",n.index_root);}
  if(n.kind==="group"){add("field",n.field);add("value",n.value);add("memories",n.count);if(n.shown!=null)add("shown",n.shown);}
  add("tenant",MAP.tenant||"default scope");
  const path=pathFromFocus(id),pr=$("#mp-p-path");pr.textContent="";
  $("#mp-p-pathbox").hidden=!path;
  if(path){path.forEach((pid,i)=>{if(i)pr.append(el("span","muted","→"));
    pr.append(el("span","step"+(pid===id?" here":""),i===0?"focus":nodeLabel(nodeById(pid))));});
    pr.append(el("span","muted"," · "+(path.length-1)+" step"+(path.length>2?"s":"")));}
  const {nodes,edges}=visible(),rows=connRows(id,nodes,edges);$("#mp-p-ncount").textContent=String(rows.length);
  renderConn($("#mp-p-conn"),rows,r=>select(r.id));
  $("#mp-p-open").hidden=n.kind!=="memory";
  $("#mp-p-focus").hidden=!!n.focus;
}
function closePanel(){const p=$("#mp-panel"),was=!p.hidden;p.hidden=true;MAP.sel=null;markSel();if(was)refitSoon();}
// "Atlas → RUNS_ON → Kubernetes"
function relText(e,get=nodeById){const a=get(e.source),b=get(e.target);
  return (a?nodeLabel(a):e.source)+" → "+(e.predicate||"fact")+" → "+(b?nodeLabel(b):e.target);}
// One list of a node's links, used by the map panel, the Browse drawer and the Memory tab. A memory also lists
// the facts between the entities it mentions, so its record shows "Atlas → RUNS_ON → Kubernetes" everywhere.
function connRows(id,nodes,edges){
  const byId=new Map(nodes.map(n=>[n.id,n])),get=x=>byId.get(x),rows=[],ment=new Set();
  for(const e of edges){let other,dir;if(e.source===id){other=e.target;dir=0;}else if(e.target===id){other=e.source;dir=1;}else continue;
    const m=get(other);if(!m)continue;
    let rel=(EDGE_TEXT[e.kind]||[e.kind,e.kind])[e.directed?dir:0];   // wording by the API's direction, arrows by DIRECTED
    if(e.kind==="fact")rel=relText(e,get);
    if(e.kind==="similar"&&e.score!=null)rel+=" · cos "+Number(e.score).toFixed(2);
    if(e.kind==="mentions")ment.add(other);
    rows.push({id:other,node:m,rel});}
  if((get(id)||{}).kind==="memory")
    for(const e of edges)if(e.kind==="fact"&&ment.has(e.source)&&ment.has(e.target))rows.push({fact:e,rel:relText(e,get)});
  return rows;
}
function renderConn(box,rows,pick){box.textContent="";
  for(const r of rows){
    if(r.fact){const d=el("div","conn conn-fact");d.append(el("span","swl e-fact"),el("span","conn-name",r.rel));box.append(d);continue;}
    const b=el("button","conn k-"+dispKind(r.node));b.type="button";b.dataset.id=r.id;
    b.append(el("span","sw k-"+dispKind(r.node)+(r.node.state==="retracted"?" retr":"")),el("span","conn-name",nodeLabel(r.node)),el("span","muted small",r.rel));
    b.addEventListener("click",()=>pick(r));box.append(b);}
}
// the Browse drawer and the Memory tab: the record's links as the map draws them at depth 1
async function loadConnections(id,t,box,note,live){
  box.textContent="";note.textContent="loading…";
  const q=new URLSearchParams({focus_kind:"memory",focus:String(id)});if(t)q.set("tenant",t);
  let d;try{d=await j("/api/console/map?"+q);}catch(e){if(live())note.textContent=friendly(e.message);return;}
  if(!live())return;
  const f=(d.nodes||[]).find(n=>n.focus),rows=f?connRows(f.id,d.nodes,d.edges||[]):[];
  renderConn(box,rows,r=>{const [k,v,,root]=focusKindOf(r.node);openMap(k,v,t,null,root);});
  const bits=[];if(!rows.length)bits.push("none.");
  if(d.graph_error)bits.push("Graph lookup failed: "+d.graph_error);
  else if(!d.graph_available)bits.push("No graph configured: source files, file tags and facts are not shown.");
  if(d.truncated)bits.push("Some links were cut; Open in map shows them.");
  note.textContent=bits.join(" ");
}
function refocus(id){const n=nodeById(id);if(!n||n.focus)return;const [k,v,,root]=focusKindOf(n);openMap(k,v,MAP.tenant,null,root);}

// ---- chrome: stat line, filters, notices, empty states ----
// the filter row takes space only with a map or a switched-off kind to show
function kindsRow(){$("#mp-kinds").hidden=!MAP.data&&!$$("#mp-kinds .fchip").some(b=>!b.hidden);}
// after a filter change: the panel and the cursor never stay on a node that is no longer drawn
function keepOnVisible(){const shown=new Set(visible().nodes.map(n=>n.id));
  if(MAP.sel&&!shown.has(MAP.sel))closePanel();else if(MAP.sel)select(MAP.sel);
  if(MAP.data&&MAP.cursor&&!shown.has(MAP.cursor)){MAP.cursor=(MAP.data.nodes.find(n=>n.focus)||{}).id||null;markCursor();}}
function renderChrome(){
  // filter state and history first: they hold with or without a loaded map
  for(const b of $$("#mp-kinds button[data-kind]"))b.setAttribute("aria-pressed",String(!MAP.hideKinds.has(b.dataset.kind)));
  for(const b of $$("#mp-links .mrow"))b.setAttribute("aria-pressed",String(b.dataset.edge==="similar"?MAP.similar:!MAP.hideEdges.has(b.dataset.edge)));
  const off=MAP.hideKinds.size+MAP.hideEdges.size;$("#mp-reset").hidden=!off;
  $("#mp-filters-toggle").textContent=off?"Filters · "+off+" off":"Filters";
  $("#mp-back").disabled=!MAP.history.length;
  for(const b of $$("#mp-depth button"))b.setAttribute("aria-pressed",String(Number(b.dataset.d)===MAP.depth));
  $("#mp-retracted").setAttribute("aria-pressed",String(MAP.retracted));$("#mp-age").setAttribute("aria-pressed",String(MAP.age));
  $("#mp-legend-age").hidden=!MAP.age;
  const fr=$("#mp-from");fr.hidden=!MAP.from;if(MAP.from)$("#mp-from-q").textContent="“"+clip(MAP.from.query,60)+"”";
  if(!MAP.data){$("#mp-stat").textContent="";$("#mp-focus-chip").hidden=true;$("#mp-notice").hidden=true;
    // no map: show only the kinds that are switched off, so they can be switched back on
    for(const b of $$("#mp-kinds .fchip:not(.reset)")){b.hidden=!MAP.hideKinds.has(b.dataset.kind);b.querySelector(".n").textContent="";}
    for(const b of $$("#mp-links .mrow")){const k=b.dataset.edge;b.hidden=k!=="similar"&&!MAP.hideEdges.has(k);b.querySelector(".k").textContent=k==="similar"?(MAP.similar?"on":"off"):"";}
    $("#mp-links-n").textContent="";kindsRow();
    return;}
  const d=MAP.data,{nodes,edges}=visible();
  const nRetr=MAP.retracted?nodes.filter(n=>n.state==="retracted"&&!n.focus).length:0;
  $("#mp-stat").textContent="depth "+MAP.depth+" · "+nodes.length+" nodes · "+edges.length+" links · cap 200"+(nRetr?" · +"+nRetr+" retracted":"");
  // kinds with no results are hidden; a kind that is switched off always stays, so it can be switched back on
  for(const b of $$("#mp-kinds button[data-kind]")){const k=b.dataset.kind,off=MAP.hideKinds.has(k);
    const c=d.nodes.filter(n=>dispKind(n)===k).length;b.querySelector(".n").textContent=String(c);
    b.hidden=!c&&!off;b.setAttribute("aria-pressed",String(!off));}
  kindsRow();
  const shownIds=new Set(nodes.map(n=>n.id));let present=0,on=0;
  for(const b of $$("#mp-links .mrow")){const k=b.dataset.edge,cnt=b.querySelector(".k");
    if(k==="similar"){const n=d.edges.filter(e=>e.kind==="similar").length;cnt.textContent=MAP.similar?String(n):"off";b.hidden=false;continue;}
    const off=MAP.hideEdges.has(k),all=d.edges.filter(e=>e.kind===k);
    const ends=all.filter(e=>shownIds.has(e.source)&&shownIds.has(e.target)).length;
    cnt.textContent=(DIRECTED.has(k)?"→ ":"")+ends;b.hidden=!all.length&&!off;
    if(all.length){present++;if(!off)on++;}
    b.title=all.length&&!ends?"Hidden with the nodes it connects":"";b.setAttribute("aria-pressed",String(!off));}
  $("#mp-links-n").textContent=present?on+" of "+present+" kinds":"";
  const fchip=$("#mp-focus-chip"),f=d.nodes.find(n=>n.focus);
  fchip.hidden=!f;if(f){$("#mp-focus-name").textContent=nodeLabel(f);fchip.className="focus-chip";
    fchip.querySelector(".sw").className="sw k-"+dispKind(f);}   // the focus kind's own shape and colour
  const note=$("#mp-notice");note.textContent="";note.hidden=true;
  if(d.truncated){note.hidden=false;note.className="mp-notice warn";
    note.append(el("b","","Showing "+d.nodes.length+" nodes"),el("span",""," more exist around this focus."));
    if(MAP.depth===2){const b=el("button","","Depth 1");b.type="button";b.addEventListener("click",()=>{MAP.depth=1;loadMap();});note.append(b);}}
  else if(d.graph_error){note.hidden=false;note.className="mp-notice warn";note.append(el("span","","Graph lookup failed: "+d.graph_error+". Groups and similar links still work."));}
  else if(!d.graph_available){note.hidden=false;note.className="mp-notice";note.append(el("span","","No graph configured: files, file tags, facts and file links are not shown. Memory tags, groups and similar links still work."));}
  const lonely=d.nodes.length<=1;   // no node at all and no graph: this server cannot map this focus
  if(lonely)renderEmpty(d.graph_error?"graphfail":d.graph_available||(d.nodes.length&&["memory","group","tag"].includes(MAP.focus.kind))?"lonely":"nograph");else $("#mp-empty").hidden=true;
}
function renderEmpty(kind,detail){
  const box=$("#mp-empty");box.textContent="";box.hidden=false;
  if(kind==="error"){const need=/tenant is required/i.test(detail||""),missing=/not found/i.test(detail||"");
    const where=tenantLabel(MAP.tenant),what=MAP.focus?MAP.focus.kind+" “"+clip(MAP.focus.value,40)+"”":"this focus";
    box.append(el("b","",need?"Choose a tenant":missing?"Not in "+where:"Map not loaded"),
      el("p","muted",need?"The map shows one tenant at a time. Pick a tenant in the Tenant menu at the top.":missing?"There is no "+what+" in "+where+". Pick another tenant at the top, or search again.":friendly(detail)));
    if(need){const b=el("button","primary","Choose tenant");b.type="button";b.addEventListener("click",()=>$("#g-tenant").focus());box.append(b);}
    return;}
  if(kind==="start"){box.append(el("b","","Pick a focus"),el("p","muted","Search a memory, a #tag, a file path or an entity above, or use Open in map from a record."));return;}
  if(kind==="graphfail"){box.append(el("b","","Graph lookup failed"),el("p","muted","This focus needs the graph, and the graph did not answer. Try again, or use Browse and Search."));
    const b=el("button","","Try again");b.type="button";b.addEventListener("click",()=>loadMap());box.append(b);return;}
  if(kind==="nograph"){box.append(el("b","","No map for this server"),el("p","muted","This focus needs the graph, and this server has none configured. Browse and Search still work."));
    const b=el("button","","Open Browse");b.type="button";b.addEventListener("click",()=>showTab("browse"));box.append(b);return;}
  const fn=MAP.data&&MAP.data.nodes.find(n=>n.focus);
  if(fn&&fn.only_retracted&&!MAP.retracted){   // the server found only retracted memories for this group or tag
    box.append(el("b","","Only retracted memories"),el("p","muted","Every memory here is retracted. Switch on Include retracted to see them."));
    const b=el("button","primary","Include retracted");b.type="button";b.addEventListener("click",()=>$("#mp-retracted").click());box.append(b);return;}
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
  const v=$("#mp-q").value.trim(),ul=$("#mp-sugg"),a=document.activeElement,tq=tenant();
  // never drop focus with the rows: a focused row (or the list about to hide) hands it back to the input
  if(ul.contains(a)&&(a!==ul||!v))$("#mp-q").focus();
  ul.textContent="";if(!v){ul.hidden=true;return;}
  const opts=[];
  if(v.startsWith("#"))opts.push({k:"tag",val:v.slice(1),label:"#"+v.slice(1),mono:1});   // one tag node holds tagged files and tagged memories
  else{  // "project:/srv/x" is both a group and a path-like value: offer each that fits
    if(/^[A-Za-z_][A-Za-z0-9_]*:(?!\/\/|\\)./.test(v)&&!/^[A-Za-z]:[\/\\]/.test(v))opts.push({k:"group",val:v,label:v,mono:1});
    if(/[\/\\]|\.md$/i.test(v))opts.push({k:"file",val:v,label:v,mono:1});}
  opts.push({k:"entity",val:v,label:"Look up entity “"+v+"”"});
  const render=(rows,tail)=>{ul.textContent="";
    for(const [g,title] of SUGG_GROUPS){const rs=rows.filter(r=>(r.k==="tag"||r.k==="group"?"tags":r.k)===g);if(!rs.length)continue;
      const h=el("li","grp",title);h.setAttribute("role","presentation");ul.append(h);
      for(const r of rs){const li=el("li",r.k==="memory"?"is-mem":"");li.setAttribute("role","option");li.tabIndex=-1;
        const sk=r.k==="group"&&/^tags:/.test(r.val)?"tag":r.k;
        li.append(el("span","sw k-"+sk),el("span",r.mono?"mono":"",r.label));
        li.addEventListener("click",()=>{$("#mp-stage").focus();ul.hidden=true;$("#mp-q").value="";openMap(r.k,r.val,tq);});ul.append(li);}}
    if(tail)ul.append(tail);ul.hidden=false;};
  if(!withMemories){
    const li=el("li","mp-search-mem");li.setAttribute("role","option");li.tabIndex=-1;
    li.append(el("span","sw k-memory"),el("span","","Search memories for “"+clip(v,40)+"”"),el("span","muted small","Enter"));
    // keep focus on the list itself while the row is replaced, so Escape and focus moves still reach the widget
    const run=()=>{ul.focus();suggest(true,true);};
    li.addEventListener("click",e=>{e.stopPropagation();run();});
    li.addEventListener("keydown",e=>{if(e.key==="Enter"){e.preventDefault();e.stopPropagation();run();}});
    render(opts,li);return;}
  if(needsTenant()){const n=el("li","muted small",NEEDS_TENANT);n.tabIndex=-1;render(opts,n);return;}
  const busy=el("li","muted small busy","Searching memories…");busy.tabIndex=-1;render(opts,busy);
  try{const body={query:v,limit:6};if(tq)body.tenant=tq;
    const d=await j("/api/console/recall",{method:"POST",body:JSON.stringify(body)});
    if(seq!==SUGG_SEQ||$("#mp-q").value.trim()!==v)return;
    const mems=(d.memories||d.results||[]).map(m=>({k:"memory",val:m.id,label:clip(plain(m.text),70)}));
    let tail=null;if(!mems.length){tail=el("li","muted small","No memories match.");tail.tabIndex=-1;}
    render(mems.concat(opts),tail);
    const first=ul.querySelector("li.is-mem");if(fromRow&&first&&document.activeElement===ul)first.focus();}
  catch(e){if(seq===SUGG_SEQ&&$("#mp-q").value.trim()===v){busy.textContent="Memory search failed: "+friendly(e.message);}}
}
const SUGG_GROUPS=[["memory","Memories"],["file","Files"],["tags","Tags and groups"],["entity","Entities"]];

// ---- events ----
function wireMap(){
  const stage=$("#mp-stage");
  for(const [k,label] of NODE_KINDS){const b=el("button","fchip");b.type="button";b.dataset.kind=k;
    b.append(el("span","sw k-"+k),el("span","",label),el("span","n mono",""));
    b.addEventListener("click",()=>{MAP.hideKinds.has(k)?MAP.hideKinds.delete(k):MAP.hideKinds.add(k);draw(false);renderChrome();keepOnVisible();});
    $("#mp-kinds-nodes").append(b);}
  // link kinds live in one "Links" menu: a check, the line style, the name, and the count (→ for kinds with a direction)
  for(const [k,label] of EDGE_KINDS){const b=el("button","mrow");b.type="button";b.dataset.edge=k;
    b.append(el("span","chk"),el("span","swl e-"+k),el("span","",label));
    if(k==="similar")b.append(el("span","mono muted small","inferred"));
    b.append(el("span","k mono",""));
    b.addEventListener("click",()=>{if(k==="similar"){MAP.similar=!MAP.similar;loadMap();return;}
      MAP.hideEdges.has(k)?MAP.hideEdges.delete(k):MAP.hideEdges.add(k);draw(false);renderChrome();});
    $("#mp-links").append(b);}
  $("#mp-links").append(el("p","muted small mp-pop-note","→ marks the kinds that have a direction."));
  const reset=el("button","fchip reset","Show all");reset.type="button";reset.id="mp-reset";reset.hidden=true;
  reset.addEventListener("click",()=>{MAP.hideKinds.clear();MAP.hideEdges.clear();draw(false);renderChrome();});
  $("#mp-kinds-nodes").append(reset);
  // legend: the same shapes the map draws
  const lg=$("#mp-legend");lg.append(el("b","","Legend"));
  for(const [n,label] of [[{kind:"memory"},"memory"],[{kind:"memory",state:"retracted"},"retracted memory"],[{kind:"file"},"file"],
    [{kind:"tag"},"tag"],[{kind:"group"},"group"],[{kind:"entity"},"entity"],[{kind:"memory",focus:true},"focus (any kind)"]]){
    const row=el("span","lg-row"),sv=attrs(svg("svg"),{width:24,height:24,viewBox:"-12 -12 24 24","aria-hidden":"true"});
    const g=attrs(svg("g"),{class:"node k-"+n.kind+(n.state?" is-retracted":"")+(n.focus?" is-focus":""),transform:n.focus?"scale(.62)":""});
    g.appendChild(shapeFor(n));sv.appendChild(g);row.append(sv,el("span","",label));lg.append(row);}
  // age steps, shown while Shade by age is on
  const la=el("div","lg-age");la.id="mp-legend-age";la.hidden=true;la.append(el("b","","Age (memories)"));
  AGE_STEPS.forEach(([,label],i)=>{const row=el("span","lg-row"),sv=attrs(svg("svg"),{width:24,height:24,viewBox:"-12 -12 24 24","aria-hidden":"true"});
    const g=attrs(svg("g"),{class:"node k-memory"+(i?" age-"+i:"")});g.appendChild(shapeFor({kind:"memory"}));sv.appendChild(g);
    row.append(sv,el("span","",label));la.append(row);});
  lg.append(la);
  $("#mp-retracted").addEventListener("click",()=>{MAP.retracted=!MAP.retracted;renderChrome();if(MAP.focus)loadMap();});
  $("#mp-age").addEventListener("click",()=>{MAP.age=!MAP.age;if(MAP.data)draw(false);renderChrome();});
  $("#mp-from-x").addEventListener("click",()=>{MAP.from=null;renderChrome();});
  $("#mp-from-back").addEventListener("click",()=>{const f=MAP.from;if(!f)return;showTab("search");
    requestAnimationFrame(()=>{window.scrollTo(0,f.y);const s=$("#s-hits > li.sel");if(s)s.focus({preventScroll:true});});});
  for(const [k,label] of [["file_link","file link →"],["next","session timeline →"],["fact","fact →"],["mentions","mentions"],["similar","similar (inferred)"]]){
    const row=el("span","lg-row");row.append(el("span","swl e-"+k),el("span","",label));lg.append(row);}
  // menus: one open at a time; outside press or Escape closes
  const menus=[["#mp-links-btn","#mp-links"],["#mp-legend-btn","#mp-legend"]];
  const closeMenus=()=>{for(const [b,p] of menus){$(p).hidden=true;$(b).setAttribute("aria-expanded","false");}};
  for(const [b,p] of menus){
    $(b).addEventListener("click",()=>{const open=$(p).hidden;closeMenus();$(p).hidden=!open;$(b).setAttribute("aria-expanded",String(open));});
    $(p).parentNode.addEventListener("keydown",e=>{if(e.key==="Escape"&&!$(p).hidden){e.preventDefault();e.stopPropagation();closeMenus();$(b).focus();}});}
  document.addEventListener("pointerdown",e=>{if(!e.target.closest(".mp-menu"))closeMenus();});
  for(const b of $$("#mp-depth button"))b.addEventListener("click",()=>{MAP.depth=Number(b.dataset.d);loadMap();});
  $("#mp-back").addEventListener("click",()=>{const h=MAP.history.pop();if(!h)return;MAP.from=null;MAP.openSel=null;MAP.focus=h.focus;MAP.depth=h.depth;
    if(h.tenant!=null){setTenant(h.tenant,{silent:true});MAP.tenant=h.tenant;}loadMap();});
  $("#mp-fit").addEventListener("click",fit);
  $("#mp-zin").addEventListener("click",()=>zoomCenter(1.25));
  $("#mp-zout").addEventListener("click",()=>zoomCenter(.8));
  $("#mp-clear").addEventListener("click",()=>{MAP.seq++;MAP.openSel=null;$("#mp-stage").classList.remove("loading");MAP.focus=null;MAP.from=null;MAP.data=null;$("#mp-edges").textContent="";$("#mp-nodes").textContent="";$("#mp-focus-chip").hidden=true;$("#mp-notice").hidden=true;closePanel();renderChrome();renderEmpty("start");});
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
    const items=$$("#mp-sugg li[role=option]");
    if(e.key==="ArrowDown"&&items.length){e.preventDefault();items[0].focus();}
    if(e.key==="Enter"&&$("#mp-q").value.trim()){e.preventDefault();suggest(true);}
    if(e.key==="Escape"){if(!$("#mp-sugg").hidden){e.preventDefault();e.stopPropagation();}cancelSugg();}});
  $("#mp-sugg").addEventListener("keydown",e=>{const items=$$("#mp-sugg li[role=option]"),i=items.indexOf(document.activeElement);
    if(e.key==="ArrowDown"&&i<items.length-1){e.preventDefault();items[i+1].focus();}
    if(e.key==="ArrowUp"){e.preventDefault();(i>0?items[i-1]:$("#mp-q")).focus();}
    if(e.key==="Enter"&&i>=0){e.preventDefault();items[i].click();}
    if(e.key==="Escape"){e.preventDefault();e.stopPropagation();cancelSugg();$("#mp-q").focus();}});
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
    if(!MAP.userView&&Math.hypot(e.clientX-last.x,e.clientY-last.y)<3)return;
    MAP.userView=true;FIT_SEQ++;MAP.view.x+=e.clientX-last.x;MAP.view.y+=e.clientY-last.y;last={x:e.clientX,y:e.clientY};applyView();});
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
