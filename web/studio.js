const standalone = location.pathname.endsWith("/rvstudio/gallery");
const base = new URL("../../",import.meta.url);
const app = standalone ? {} : (window.comfyAPI?.app?.app ?? (await import(new URL("scripts/app.js",base))).app);
const api = standalone ? {
    apiURL: p=>new URL(".."+p,location.href).href,
    fetchApi: (p,opts)=>fetch(new URL(".."+p,location.href),opts)
} : (window.comfyAPI?.api?.api ?? (await import(new URL("scripts/api.js",base))).api);

const el = (tag, text = "") => {
    const child = document.createElement(tag);
    child.textContent = text;
    return child;
};
const url = (kind, key, v = "") => api.apiURL("/rvstudio/" + kind + "?" + new URLSearchParams({key,v}));
const style = el("style", `
.rv-panel { display:flex; flex-direction:column; gap:7px; background:#15191f; color:#e2e6ed;
 padding:9px; box-sizing:border-box; font:12px system-ui; border-radius:9px; overflow:hidden; }
.rv-panel button,.rv-panel select {background:#292f38; color:inherit; border:1px solid #444e5b;
 padding:6px; border-radius:6px; cursor:pointer; min-width:0; font:inherit;}
.rv-panel button:hover {background:#364351}
.rv-panel .rv-selected {border-color:#68d6bb; box-shadow:inset 0 0 0 1px #68d6bb; color:#8cebd3}
.rv-panel video {width:100%; min-height:0; flex:1; background:black; border-radius:5px}
.rv-panel video[hidden]{display:none}
.rv-panel header {display:flex; gap:6px}
.rv-panel select {flex:1}
.rv-panel main {display:grid; gap:6px; grid-template-columns:repeat(3,minmax(0,1fr));
 align-content:start; flex:1; min-height:95px; overflow:auto; overscroll-behavior:contain}
.rv-panel img {width:100%; aspect-ratio:16/9; object-fit:contain; display:block; background:#101317; margin-bottom:4px}
.rv-panel span {display:block; overflow:hidden; text-overflow:ellipsis; white-space:nowrap}
`);
document.head.append(style);

style.textContent += `
.rv-panel {width:100%;height:100%;min-height:190px;pointer-events:auto}
.rv-panel header {flex-shrink:0; flex-wrap:wrap}
.rv-panel main {min-height:76px;margin:0;padding:0}
.rv-panel video {flex:1 1 0;object-fit:contain;min-height:68px}
.rv-panel button {line-height:1.25}
.rv-panel header button {white-space:nowrap}
.rv-panel {container-type:size}
.rv-panel main button {padding:4px;min-width:0}
.rv-panel main img {height:min(16cqw,19cqh);width:100%;object-fit:contain}
.rv-panel > img.rv-picture {flex:1.2 1 0;min-height:68px;aspect-ratio:auto;object-fit:contain;border-radius:5px;margin:0;background:black}
.rv-panel > img.rv-picture[hidden]{display:none}
.rv-panel main:has(~ :is(video,.rv-picture):not([hidden])) {flex: 0.8 1 0}
.rv-panel video {flex:1.2 1 0}
@container (max-width:360px) { .rv-panel main {grid-template-columns:repeat(2,minmax(0,1fr))} .rv-panel main img {height:min(23cqw,20cqh)} }

.rv-panel > span {flex-shrink:0}
.rv-modal {position:fixed;inset:0;width:min(960px,92vw);height:85vh;padding:0;border:0;color:white;background:#15191f}
.rv-modal::backdrop {background:#000a}
.rv-modal .rv-panel {height:calc(100% - 38px)}
.rv-modal > button {width:100%;height:38px;background:#364351;color:white;cursor:pointer}
`;

const widget=(n,k)=>n?.widgets?.find(w=>w.name===k);
const upstream=(n,k="video")=>n?.getInputNode?.(n.inputs?.findIndex(i=>i.name===k));
const children=(n,t)=>(n?.graph?._nodes||[]).filter(o=>o.type===t && upstream(o)?.id===n.id);
const endpoint=(op,key)=>api.apiURL("/rvstudio13/"+op+"?"+new URLSearchParams({key}));
const request=async(op,key="")=>{
    const r=await api.fetchApi("/rvstudio13/"+op+"?"+new URLSearchParams({key}),{cache:"no-store"});
    if(!r.ok)throw Error(await r.text());
    return r.json();
};
function set(n,key,value){
    const w=widget(n,key);
    if(w){w.value=value;n.setDirtyCanvas(true,true);}
}
function cfg(n){
    try{return JSON.parse(widget(n,"options").value||"{}");}catch{return {};}
}
function update(n,fields){
    set(n,"options",JSON.stringify({...cfg(n),...fields}));
    n.graph?.change?.();
}
function button(label,fn,title=""){
    const b=el("button",label);b.title=title;b.onclick=fn;return b;
}
function selectBox(names,fn){
    const s=el("select");for(const name of names)s.add(new Option(name,name));
    s.onchange=()=>fn(s.value);return s;
}
function input(type,value,min=0,max=1,step=.05){
    const i=el("input");Object.assign(i,{type,min,max,step,value});return i;
}
function row(...children){
    const r=el("div");r.className="rv-row";r.append(...children);return r;
}
function fmt(t){
    return Number.isFinite(t)?Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0"):"–";
}
const css=el("style",`
.rv13 {color:#dce8ed;accent-color:#60dcbc}
.rv13 input,.rv13 select {font:inherit;min-width:0;border:1px solid #43525b;border-radius:5px;padding:4px;background:#202933;color:inherit}
.rv13 input[type=range] {padding:0;min-width:35px;flex:1}
.rv13 .rv-row {display:flex;gap:5px;align-items:center;flex-shrink:0}
.rv13 .rv-row>* {min-width:0}
.rv13 .rv-row span,.rv13 .rv-row select {flex:1}
.rv13 .rv-row button {white-space:nowrap}
.rv13 .rv-on,.rv13 button:active {background:#245247;color:#8cf9db;border-color:#60cead}
.rv13 main button {position:relative}
.rv13 main small {position:absolute;right:6px;top:6px;background:#070d13dd;padding:2px 4px;border-radius:4px}
.rv13 main video {position:absolute;inset:3%;width:94%;height:75%;pointer-events:none}
.rv13 main button[data-picked] {box-shadow:inset 0 0 0 2px #f9be61}
.rv13 details {background:#1f2931;padding:6px;border-radius:5px}
.rv13 summary {cursor:pointer;color:#a3ded4}
.rv13 .rv-scroll details{flex:none;padding:8px 10px}
.rv13 .rv-scroll details[open]{box-shadow:inset 2px 0 #60dcbc}
.rv13 .rv-scroll summary{font-weight:600}
.rv13 .rv-scroll .rv-row{min-height:23px;gap:8px}
.rv13 .rv-scroll .rv-row span{white-space:normal;line-height:1.2}
.rv13 .rv-scroll .rv-row label:not(:empty){min-width:38px;text-align:right;color:#9be8da;font-variant-numeric:tabular-nums}
.rv13 .rv-scroll .rv-row label:empty{display:none}
.rv13 .rv-scroll select{max-width:51%}
.rv13 .rv-scroll select[multiple]{max-width:100%}
.rv13 .rv-scroll .rv-row input[type=checkbox]{min-width:16px;height:16px}
.rv13 .rv-scroll .rv-row[title] span{cursor:help}
.rv13 .rv-scroll summary::marker{color:#64bfae}
.rv13 details .rv-row {margin-top:6px}
.rv13 .rv-scroll{overflow:auto;display:flex;flex-direction:column;gap:5px;min-height:45px;flex:1}
.rv13 .rv-stage {position:relative;flex:1;min-height:90px;background:#090c10;overflow:hidden}
.rv13 .rv-stage video,.rv13 .rv-stage img {position:absolute;width:100%;height:100%;inset:0;object-fit:contain;min-height:0;margin:0}
.rv13 .rv-stage :is(video,img)[hidden]{display:none}
.rv13 .rv-stage .before {pointer-events:none;background:black}
.rv13 progress {width:100%;height:9px}
.rv13 .rv-info {color:#9cd1cd;font-variant-numeric:tabular-nums}
.rv13 .rv-range {height:6px;background:#35444e;position:relative;border-radius:3px}
.rv13 .rv-range div {background:#62dabc;position:absolute;height:100%}
.rv13:fullscreen {height:100vh;width:100vw}
`);
document.head.append(css);

async function photoInfo(op,key){
    const r=await api.fetchApi("/rvstudio/images/"+op+"?"+new URLSearchParams({key}),{cache:"no-store"});
    if(!r.ok)throw Error("Image unavailable: "+key);
    return r.json();
}

async function importClip(file,signal,photo=false){
    const response=await api.fetchApi((photo?"/rvstudio/images/import?":"/rvstudio/import?")+new URLSearchParams({name:file.name}),{
        method:"POST",body:file,headers:{"X-RV-Import":"1"},signal
    });
    if(!response.ok)throw Error(file.name+" · HTTP "+response.status);
    return response.json();
}

// Keep directory handles in this browser. Workflows only contain an opaque ID.
const localFolders = new Map();
const favoriteEvents = new EventTarget();
const folderLists = new Map();

async function directoryStore(key, action, write = false) {
  const db = await new Promise((resolve, reject) => {
    const req = indexedDB.open(key + ".directories", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("folders");
    req.onerror = () => reject(req.error);
    req.onsuccess = () => resolve(req.result);
  });
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction("folders", write ? "readwrite" : "readonly");
      tx.onabort = () => reject(tx.error);
      const req = action(tx.objectStore("folders"));
      tx.oncomplete = () => resolve(req.result);
    });
  } finally {
    db.close();
  }
}

function readBookmarks(key) {
  if (!folderLists.has(key)) {
    const ready = directoryStore(key, store => store.getAll()).then(rows => {
      const ids = new Set(rows.map(row => row.id));
      for (const [id, item] of localFolders) {
        if (item.key === key && item.handle && !ids.has(id)) item.favorite = false;
      }
      for (const {id, handle} of rows) {
        localFolders.set(id, {key, handle, name: handle.name, favorite: true});
      }
      favoriteEvents.dispatchEvent(new Event(key));
    }).catch(() => folderLists.delete(key));
    folderLists.set(key, ready);
  }
  return folderLists.get(key);
}

// Match the directory input fallback, including nested files with identical names.
async function directoryFiles(handle, pictures, cancelled) {
  const extensions = pictures ? /\.(png|jpe?g|webp|gif|bmp|avif)$/i : /\.(mp4|m4v|mov|mkv|avi|webm|mpg|mpeg|ts)$/i;
  const files = [];
  async function scan(dir, prefix) {
    for await (const entry of dir.values()) {
      if (cancelled()) return;
      const path = prefix + "/" + entry.name;
      if (entry.kind === "directory") await scan(entry, path);
      else if (extensions.test(entry.name)) {
        const file = await entry.getFile();
        Object.defineProperty(file, "webkitRelativePath", {value: path});
        files.push(file);
      }
    }
  }
  await scan(handle, handle.name);
  return files.sort((a, b) => a.webkitRelativePath.localeCompare(b.webkitRelativePath));
}

// A fresh directory scan can reorder the files. Match the preview without
// embedding the user's local path in a workflow or its PNG metadata.
function previewKey(file) {
  let hash = 0;
  for (const c of file.webkitRelativePath || file.name) hash = (Math.imul(hash, 31) + c.charCodeAt(0)) | 0;
  return [hash, file.size, file.lastModified].join(":");
}

function folderBookmarks(node, key, status, change, showLocal, pictures, loadServer) {
  const menu = el("select");
  const star = button("☆", toggle);
  const session = () => localFolders.get(node.properties?.gallerySession);
  const newId = () => "local:" + crypto.getRandomValues(new Uint32Array(4)).join("-");
  let current = "", displayed = null, generation = 0, writing = false;
  function saved() {
    try {
      const list = JSON.parse(localStorage.getItem(key) || "[]");
      return Array.isArray(list) ? [...new Set(list.filter(k => typeof k === "string" && k))] : [];
    } catch {
      return [];
    }
  }
  function refresh() {
    const list = saved();
    menu.replaceChildren(new Option("★ Folders", ""));
    for (const path of list) menu.add(new Option(path, path));
    for (const [id, item] of localFolders) {
      if (item.key === key && item.favorite) menu.add(new Option("Local · " + item.name + (item.handle ? "" : " (tab)"), id));
    }
    const local = session();
    const active = local ? local.favorite : list.includes(current);
    star.textContent = active ? "★" : "☆";
    star.setAttribute("aria-pressed", String(active));
    star.disabled = writing || (!local && !current);
    star.title = local && !local.handle ? "Bookmark for this tab only" : "Save/remove folder in this browser";
  }
  async function toggle() {
    if (writing) return;
    const local = session();
    const id = node.properties?.gallerySession;
    if (local?.handle) {
      writing = true;
      refresh();
      const add = !local.favorite;
      try {
        await directoryStore(key, store => add ? store.put({id, handle: local.handle}, id) : store.delete(id), true);
        local.favorite = add;
        try { localStorage.setItem(key + ".sync", newId()); } catch {}
      } catch {
        status.textContent = "Cannot update local favorites. Check browser storage permissions.";
      } finally {
        writing = false;
      }
    } else if (local) local.favorite = !local.favorite;
    else if (current) {
      const list = saved();
      try {
        localStorage.setItem(key, JSON.stringify(list.includes(current) ? list.filter(k => k !== current) : [...list, current]));
      } catch {
        status.textContent = "Cannot save favorites in browser storage.";
        return;
      }
    }
    favoriteEvents.dispatchEvent(new Event(key));
  }
  menu.onchange = () => {
    const id = menu.value;
    menu.value = "";
    if (!id) return;
    if (localFolders.has(id)) open(id, id === node.properties.gallerySession, true);
    else change(id);
  };
  async function open(id, restoring, interactive) {
    const ticket = ++generation;
    const stale = () => ticket !== generation;
    if (!localFolders.has(id)) await readBookmarks(key);
    if (stale()) return;
    const item = localFolders.get(id);
    if (!item || item.key !== key) {
      clear();
      if (restoring) await loadServer();
      return;
    }
    if (restoring) {
      displayed = id;
      current = "";
      refresh();
    }
    try {
      let files = item.files;
      if (item.handle) {
        const access = {mode: "read"};
        // Only ask from a click. Opening a workflow must not raise a permission prompt.
        const permission = interactive ? await item.handle.requestPermission(access) : await item.handle.queryPermission(access);
        if (stale()) return;
        if (permission !== "granted") {
          status.textContent = "Allow read access to " + item.name + " via ★ Folders" + (restoring ? " or ↻." : ".");
          return;
        }
        status.textContent = "Reading " + item.name + "…";
        files = await directoryFiles(item.handle, pictures, stale);
        if (stale()) return;
      }
      if (!restoring) delete node.properties.galleryIndex;
      node.properties.gallerySession = displayed = id;
      current = "";
      refresh();
      await showLocal(files, restoring, item.name);
    } catch (e) {
      if (!stale()) status.textContent = "Cannot read " + item.name + ". Retry via ★ Folders or choose Local folder. " + e.message;
    }
  }
  function clear() {
    ++generation;
    displayed = null;
    delete node.properties.gallerySession;
    delete node.properties.galleryIndex;
    current = "";
    refresh();
  }
  const storage = e => {
    if (e.key === key + ".sync") {
      folderLists.delete(key);
      readBookmarks(key);
    }
    if (!e.key || e.key === key) refresh();
  };
  favoriteEvents.addEventListener(key, refresh);
  window.addEventListener("storage", storage);
  const remove = node.onRemoved;
  node.onRemoved = function (...args) {
    ++generation;
    favoriteEvents.removeEventListener(key, refresh);
    window.removeEventListener("storage", storage);
    return remove?.apply(this, args);
  };
  refresh();
  readBookmarks(key);
  return {
    star, menu,
    server(path) {
      displayed = null;
      current = path || "";
      refresh();
    },
    clear,
    async browse(fallback) {
      if (!window.showDirectoryPicker || !window.isSecureContext) return fallback();
      const ticket = ++generation;
      try {
        const handle = await window.showDirectoryPicker({mode: "read", id: pictures ? "images" : "videos"});
        await readBookmarks(key);
        for (const [id, item] of localFolders) {
          if (item.key === key && item.handle && await item.handle.isSameEntry(handle)) {
            if (ticket === generation) return open(id, false, true);
            return;
          }
        }
        if (ticket !== generation) return;
        const id = newId();
        localFolders.set(id, {key, handle, name: handle.name, favorite: false});
        return open(id, false, true);
      } catch (e) {
        if (e.name !== "AbortError" && ticket === generation) fallback();
      }
    },
    pick(files) {
      if (!files.length) {
        status.textContent = "No supported files in this folder.";
        return;
      }
      const id = newId();
      const name = files[0].webkitRelativePath?.split("/")[0] || "folder";
      localFolders.set(id, { files, key, name, favorite: false });
      open(id, false, false);
    },
    restore(force = false) {
      const id = node.properties?.gallerySession;
      if (!id) return false;
      if (force || displayed !== id) open(id, true, force);
      return true;
    },
  };
}

function toolsForLoad(node,ui){
    const {box,header,dirs,grid,player,folder,selected,status,change}=ui;
    box.classList.add("rv13");
    const photo=ui.pictures;
    const swap=()=>photo?node.graph?._nodes.find(o=>o.type==="RVPhotoSwap"&&upstream(o,"original_photo")?.id===node.id):children(node,"RVSwap")[0];
    const favKey=photo?"rv19.photo.favs":"rv13favs";
    const sizeKey=photo?"rv19.photo.size":"rv13size";
    const search=input("search","");search.placeholder=photo?"Search images":"Search videos";search.style.flex="1";
    const sort=selectBox(photo?["Name","Newest","Largest"]:["Name","Newest","Largest","Longest"],()=>reorder());
    const size=input("range",localStorage[sizeKey]||3,1,6,1);
    size.title="Thumbnail columns";
    size.oninput=()=>{
        grid.style.gridTemplateColumns="repeat("+size.value+",minmax(0,1fr))";
        grid.style.setProperty("--thumbH",(51/Number(size.value))+"cqw");
        localStorage[sizeKey]=size.value;
    };
    size.oninput();
    css.textContent+=" .rv13 main button img{height:var(--thumbH,16cqw)}";
    let picked=new Set(),lastIndex=-1,metadata={},lock=false,server=true,stamp="",loading=false;
    const localFiles=new Map();
    node.rv13={player,picked,info:()=>metadata,async collect(){
        const keys=[...picked];
        if(!server){
            const files=keys.map(k=>localFiles.get(k));
            for(const [i,file] of files.entries()){
                status.textContent="Importing "+(i+1)+"/"+files.length;
                const data=await importClip(file,undefined,photo);
                keys[i]=data.folder+"/"+data.selected;
            }
        }
        return keys;
    }};
    function reorder(){
        const cards=Array.from(grid.children);
        const prop={Newest:"mtime",Largest:"size",Longest:"duration"}[sort.value];
        cards.sort((a,b)=> (prop?Number(b.dataset[prop]||0)-Number(a.dataset[prop]||0):0)||a.title.localeCompare(b.title,undefined,{numeric:true}));
        for(const card of cards){
            card.hidden=!card.title.toLowerCase().includes(search.value.toLowerCase());
            grid.append(card);
        }
    }
    search.oninput=reorder;
    const bookmarks=folderBookmarks(node,favKey,status,change,ui.showLocal,photo,ui.load);
    const {star,menu:favs}=bookmarks;
    const info=el("span",photo?"Choose a photo":"Choose a video");info.className="rv-info";
    const thumbTools=row(search,sort,size), batch=button("Queue selected",async()=>{
        try{
            const builder=node.graph?._nodes.find(o=>o.type==="RVIdentityBuilder"&&upstream(o,photo?"images":"video")?.id===node.id);
            if(!swap()&&builder?.rvBuild)return builder.rvBuild();
            if(!swap())throw Error(photo?"Connect to original_photo on RV Image FaceSwap.":"Connect RV FaceSwap first.");
            if(!picked.size)throw Error("Ctrl / Shift + click to select thumbnails.");
            const target=swap(), keys=[...picked], labels=[];
            if(!server){
                // Snapshot File objects before importing so folder changes cannot redirect a job.
                const files=keys.map(k=>localFiles.get(k));
                for(const [i,file] of files.entries()){
                    status.textContent="Importing "+(i+1)+"/"+files.length+" · "+file.name;
                    const data=await importClip(file,undefined,photo);
                    keys[i]=data.folder+"/"+data.selected;
                    labels.push(file.name);
                }
                status.textContent="Imported "+files.length+(photo?" local photos":" local videos");
            }
            await target.rvRun("batch",keys,labels);
        }catch(e){status.textContent=e.message;}
    });
    const clear=button("Clear",()=>{picked.clear();if(photo)lastIndex=-1;mark();});
    batch.title="Ctrl + click to toggle items, Shift + click to extend a range. Queue one job for each selection.";
    if(photo){
        const all=button("Select visible",()=>{for(const card of grid.children)if(!card.hidden)picked.add(card.dataset.key);mark();},"Select all images matching the search.");
        thumbTools.append(all);
    }
    function mark(){
        for(const b of grid.children)b.toggleAttribute("data-picked",picked.has(b.dataset.key));
        batch.textContent="Queue selected ("+picked.size+")";
    }
    const toolbar=row(star,favs,batch,clear);
    header.after(toolbar,thumbTools);
    let duration=0,draw=()=>{},current=()=>{},lockBtn;
    if(photo){
        const resetPoint=()=>{
            if(swap())update(swap(),{photo_point:null});
            player.style.cursor="";lock=false;lockBtn.textContent="Pick face";
        };
        node.rv13.resetPoint=resetPoint;
        lockBtn=button("Pick face",()=>{
            if(!swap()||!selected.value){status.textContent="Select a photo and connect Image FaceSwap.";return;}
            if(lock||cfg(swap()).photo_point){resetPoint();return;}
            lock=true;player.style.cursor="crosshair";lockBtn.textContent="Click a face…";
        },"Click inside a face in the selected photo. Batch jobs use the Face Selection rule instead.");
        player.addEventListener("click",e=>{
            if(!lock||!swap()||!player.naturalWidth)return;
            const rect=player.getBoundingClientRect();
            const scale=Math.min(rect.width/player.naturalWidth,rect.height/player.naturalHeight);
            const x=.5+(e.clientX-rect.left-rect.width/2)/(scale*player.naturalWidth);
            const y=.5+(e.clientY-rect.top-rect.height/2)/(scale*player.naturalHeight);
            if(Math.min(x,y)<0||Math.max(x,y)>1)return;
            update(swap(),{photo_point:[x,y]});
            lock=false;player.style.cursor="";lockBtn.textContent="Clear point";
            status.textContent="Face selected at "+Math.round(100*x)+"%, "+Math.round(100*y)+"%";
        });
        player.onload=()=>{info.textContent=player.naturalWidth+" × "+player.naturalHeight+" px";};
        box.append(row(info,lockBtn));
    }else{
        const seek=input("range",0,0,1,.001);
        const bars=el("div"),range=el("div");bars.className="rv-range";bars.append(range);

        draw=function(){
            const n=swap(),start=Number(widget(n,"start_seconds")?.value||0);
            const len=Number(widget(n,"duration_seconds")?.value||0);
            const end=Math.min(duration,len?start+len:duration);
            const fps=metadata.fps||0;
            info.textContent=(player.videoWidth||metadata.width||0)+"×"+(player.videoHeight||metadata.height||0)+" · "+(fps?fps.toFixed(3)+" FPS":"FPS …")+" · "+player.currentTime.toFixed(3)+" / "+fmt(duration)+" · IN "+start.toFixed(2)+"  OUT "+end.toFixed(2)+" · "+Math.max(0,Math.ceil((end-start)*(Number(widget(n,"fps")?.value)||fps)-1e-6))+" f";
            range.style.left=Math.min(100,start/Math.max(duration,.001)*100)+"%";
            range.style.width=Math.max(0,(end-start)/Math.max(duration,.001)*100)+"%";
            seek.value=player.currentTime;
        }
        function setRange(action){
            const n=swap();
            if(!n||!duration){status.textContent="Connect FaceSwap and load a video.";return;}
            let start=Number(widget(n,"start_seconds").value),len=Number(widget(n,"duration_seconds").value);
            let end=len?Math.min(duration,start+len):duration;
            if(action==="in"){start=player.currentTime;if(end<=start)end=duration;}
            if(action==="out"){end=player.currentTime;if(end<=start)start=0;}
            if(action==="all"){start=0;end=duration;}
            if(end<=start)return;
            set(n,"start_seconds",+start.toFixed(6));
            set(n,"duration_seconds",action==="all"?0:+(end-start).toFixed(6));
            n.graph.change?.();draw();
        }
        function jump(t){
            player.pause();
            player.currentTime=Math.min(Math.max(0,t),Math.max(0,duration-.0001));
        }
        seek.oninput=()=>jump(+seek.value);
        const step=dir=>{const fps=metadata.fps||30;jump((Math.round(player.currentTime*fps)+dir)/fps);};
        bars.style.cssText="height:12px;cursor:ew-resize;touch-action:none";
        bars.title="Drag the closest IN or OUT marker";
        let drag=null;
        function moveMarker(e){
            const n=swap();if(!n||!duration||!drag)return;
            const rect=bars.getBoundingClientRect();
            const t=Math.max(0,Math.min(duration,duration*(e.clientX-rect.left)/rect.width));
            const gap=1/(metadata.fps||30);
            const start=drag.which==="in"?Math.max(0,Math.min(t,drag.end-gap)):drag.start;
            const end=drag.which==="out"?Math.min(duration,Math.max(t,drag.start+gap)):drag.end;
            set(n,"start_seconds",+start.toFixed(6));
            set(n,"duration_seconds",+Math.max(.0001,end-start).toFixed(6));
            jump(drag.which==="in"?start:end);draw();
        }
        bars.onpointerdown=e=>{
            if(!swap()||!duration)return;
            const start=Number(widget(swap(),"start_seconds").value);
            const end=Math.min(duration,start+(Number(widget(swap(),"duration_seconds").value)||duration));
            const rect=bars.getBoundingClientRect(),t=duration*(e.clientX-rect.left)/rect.width;
            drag={start,end,which:t<(start+end)/2?"in":"out"};bars.setPointerCapture(e.pointerId);moveMarker(e);
        };
        bars.onpointermove=moveMarker;
        bars.onpointerup=bars.onpointercancel=()=>{drag=null;node.graph?.change?.();};
        lockBtn=button("Lock face",()=>{
            if(!swap())return;
            if(cfg(swap()).lock){update(swap(),{lock:null});lockBtn.textContent="Lock face";return;}
            lock=!lock;player.pause();player.style.cursor=lock?"crosshair":"";
            lockBtn.textContent=lock?"Click face…":"Lock face";
        });
        player.addEventListener("click",e=>{
            if(!lock||!player.videoWidth)return;
            const rect=player.getBoundingClientRect(),s=Math.min(rect.width/player.videoWidth,rect.height/player.videoHeight);
            const x=.5+(e.clientX-rect.left-rect.width/2)/(player.videoWidth*s),y=.5+(e.clientY-rect.top-rect.height/2)/(player.videoHeight*s);
            if(Math.min(x,y)<0||Math.max(x,y)>1)return;
            e.preventDefault();player.pause();lock=false;player.style.cursor="";
            update(swap(),{lock:[x,y,player.currentTime]});lockBtn.textContent="Unlock face";
            status.textContent="Identity anchor · "+player.currentTime.toFixed(3)+" s";
        },true);
        box.append(info,bars,row(button("◀",()=>step(-1)),seek,button("▶",()=>step(1))),
            row(button("Set IN",()=>setRange("in")),button("Set OUT",()=>setRange("out")),button("All",()=>setRange("all")),lockBtn));
        player.addEventListener("timeupdate",draw);
        player.addEventListener("loadedmetadata",()=>{
            duration=Number.isFinite(player.duration)?player.duration:metadata.duration||0;
            seek.max=duration;draw();
        });
        current=function(key){
            if(!key)return;
            request("info",key).then(d=>{
                if(folder.value+"/"+selected.value===key){metadata=d;duration=d.duration||player.duration;seek.max=duration;draw();}
            }).catch(()=>{});
        }
    }
    let hover,delay;
    function leave(){clearTimeout(delay);if(hover){hover.pause?.();hover.removeAttribute("src");hover.load?.();hover.remove();hover=null;}}
    function decorate(card,f,blob,file){
        if(file)localFiles.set(f.key,file);
        card.dataset.key=f.key;card.dataset.size=f.size;card.dataset.mtime=f.mtime;
        const badge=el("small","…");card.append(badge);
        let meta;
        if(photo){
            badge.textContent=f.size<1048576?Math.ceil(f.size/1024)+" KB":(f.size/1048576).toFixed(1)+" MB";
            card.onmouseenter=()=>{leave();delay=setTimeout(()=>{
                hover=el("img");hover.src=blob||url("images/view",f.key,f.v);
                hover.style.cssText="position:absolute;bottom:40px;left:5%;width:90%;height:45%;object-fit:contain;background:#101317;pointer-events:none;z-index:5";
                box.style.position="relative";box.append(hover);
            },450);};
        }else{
            if(blob){
                const v=el("video");v.preload="metadata";v.src=blob;
                v.onloadedmetadata=()=>{badge.textContent=fmt(v.duration);card.dataset.duration=v.duration;v.removeAttribute("src");if(sort.value==="Longest")reorder();};
            }else{
                meta=()=>request("info",f.key).then(d=>{
                    badge.textContent=fmt(d.duration);card.dataset.duration=d.duration;
                    if(sort.value==="Longest")reorder();
                }).catch(()=>badge.textContent="?");
            }
            card.onmouseenter=()=>{leave();delay=setTimeout(()=>{
                hover=el("video");hover.muted=true;hover.loop=true;hover.playsInline=true;
                hover.src=blob||url("play",f.key,f.v);card.append(hover);hover.play().catch(()=>{});
            },420);};
        }
        card.onmouseleave=leave;
        card.addEventListener("click",e=>{
            leave();
            if(e.ctrlKey||e.metaKey||e.shiftKey){
                e.stopImmediatePropagation();e.preventDefault();
                const list=Array.from(grid.children).filter(b=>!b.hidden),i=list.indexOf(card);
                if(e.shiftKey&&lastIndex>=0){
                    for(const b of list.slice(Math.min(i,lastIndex),Math.max(i,lastIndex)+1))picked.add(b.dataset.key);
                }else if(picked.has(f.key))picked.delete(f.key);else picked.add(f.key);
                lastIndex=i;mark();return;
            }
            if(photo){
                lastIndex=Array.from(grid.children).filter(b=>!b.hidden).indexOf(card);
                if(cfg(swap())?.photo_point)update(swap(),{photo_point:null});
                lockBtn.textContent="Pick face";player.style.cursor="";lock=false;
                return;
            }
            if(swap()&&cfg(swap()).lock){update(swap(),{lock:null});lockBtn.textContent="Lock face";}
            metadata={};
            if(!blob)queueMicrotask(()=>current(f.key));
        },true);
        return meta;
    }
    function fill(data){
        server=true;loading=false;
        stamp=JSON.stringify(data);
        bookmarks.server(data.key);
        const jobs=[];
        for(const [i,b] of Array.from(grid.children).entries())jobs.push(decorate(b,data.files[i]));
        reorder();mark();
        if(photo){
            lockBtn.textContent=cfg(swap()).photo_point?"Clear point":"Pick face";
            return;
        }
        const work=async()=>{while(jobs.length&&server)await jobs.shift()();};
        queueMicrotask(()=>{work();work();work();});
        if(selected.value)current(folder.value+"/"+selected.value);
        lockBtn.textContent=cfg(swap()).lock?"Unlock face":"Lock face";
    }
    for(const key of ["start_seconds","duration_seconds","fps"]){
        const w=widget(swap(),key);if(!w)continue;
        const cb=w.callback;
        w.callback=function(...args){cb?.apply(this,args);draw();};
    }
    const timer=setInterval(async()=>{
        if(box.isConnected&&player.paused&&duration)draw();
        if(node.properties?.gallerySession||!box.isConnected||!server||loading||document.hidden||!folder.value)return;
        try{
            const key=folder.value;
            const data=await (photo?photoInfo:request)("list",key);
            if(key!==folder.value||!server||stamp===JSON.stringify(data))return;
            if(player.paused&&player.hidden)ui.load();
            else ui.refreshGrid(data);
        }catch{}
    },7500);
    const removed=node.onRemoved;
    node.onRemoved=function(...args){clearInterval(timer);leave();return removed?.apply(this,args);};
    function resetLocal(){
        leave();
        localFiles.clear();picked.clear();lastIndex=-1;mark();
    }
    let previous=folder.value;
    function resetPhoto(){
        resetLocal();lock=false;lockBtn.textContent="Pick face";info.textContent="Choose a photo";player.style.cursor="";
        if(swap()&&cfg(swap()).photo_point)update(swap(),{photo_point:null});
    }
    return {fill,decorate,current,reorder,bookmarks,
        local(){if(photo)resetPhoto();else resetLocal();server=false;loading=false;},
        loading(){
            if(photo&&(!server||previous!==folder.value)&&!selected.value)resetPhoto();
            else if(!server||previous!==folder.value)resetLocal();
            previous=folder.value;loading=true;
        }};

}

// A connected Save Image node owns the actual write. Only remember confirmed outputs.
const photoJobs=new Map();
async function photoOutputsExist(record){
    try{
        const names=JSON.parse(record);
        if(!Array.isArray(names)||!names.length)return false;
        for(const name of names)await photoInfo("info","output/"+name);
        return true;
    }catch{return false;}
}
if(!standalone){
    api.addEventListener("executed",({detail:d})=>{
        const job=photoJobs.get(d.prompt_id);
        if(!job||!job.waiting.has(String(d.node)))return;
        const outputs=d.output?.images?.filter(img=>img.type==="output"&&img.filename);
        if(!outputs?.length)return;
        for(const img of outputs)job.files.push([img.subfolder,img.filename].filter(Boolean).join("/").replaceAll("\\","/"));
        job.waiting.delete(String(d.node));
        if(!job.waiting.size){
            photoJobs.delete(d.prompt_id);
            localStorage.setItem("rv19.photo.done."+job.id,JSON.stringify(job.files));
        }
    });
    for(const type of ["execution_error","execution_interrupted","execution_success"])
        api.addEventListener(type,({detail})=>photoJobs.delete(detail.prompt_id));
}

function mountSwap(node,photo=false){
    // Workflows saved before 1.5 can restore the old three-slot output array.
    function ensurePreview(){
        if(!photo&&node.outputs?.length===3)node.addOutput("preview_image","IMAGE");
    }
    ensurePreview();
    const options=widget(node,"options");
    if(!options)return;
    if(photo){options.draw=()=>{};options.hidden=true;}
    options.type="converted-widget";options.computeSize=()=>[0,-4];
    const box=el("div");box.className="rv-panel rv13";
    const scroll=el("div");scroll.className="rv-scroll";
    if(photo)box.dataset.node="RVPhotoSwap";
    const status=el("span",photo?"Ready · use Queue or Queue selected":"Ready · use timeline in Load Video");status.className="rv-info";
    node.rvInfo=status;
    const progress=el("progress");progress.max=1;progress.value=0;
    const defaults={};
    // Every processing field starts from its declared default, including hidden groups.
    const presets={
        Draft:{expression:"Off",mask:"Basic",size:8,stability:"Fast",detection_mode:"Legacy",protection:"Normal",soft:false,edge:0,gpu_masks:false},
        Fast:{expression:"Off",mask:"BiSeNet",size:8,stability:"Fast",color:.3},
        Balanced:{expression:"Balanced",mask:"Hybrid",size:4,stability:"Balanced",color:.45,texture:.15,smart_dual:true},
        Quality:{expression:"Balanced",mask:"Hybrid",size:2,stability:"Quality",boost:256,restore:"Adaptive",color:.5,texture:.25},
        Ultra:{expression:"LivePortrait",mask:"Hybrid",size:2,stability:"Quality",boost:384,restore:"Adaptive",color:.7,texture:.4,detection_mode:"Enhanced",lp_limit:1}
    };
    const stability={
        Fast:{dual:false,protection:"Adaptive",margin:3,sensitivity:.6,temporal:false,history:.4,soft:true,edge:2},
        Balanced:{dual:true,protection:"Adaptive",margin:5,sensitivity:.75,temporal:true,history:.55,soft:true,edge:4},
        Quality:{dual:true,protection:"Adaptive",margin:7,sensitivity:.85,temporal:true,history:.7,soft:true,edge:6}
    };
    if(photo){
        for(const group of Object.values(stability)){delete group.temporal;delete group.history;}
        delete presets.Balanced.smart_dual;
        Object.assign(presets.Quality,{detection_mode:"Enhanced",visibility:.3,color:.45,texture:.1});
        Object.assign(presets.Ultra,{visibility:.35,color:.5,texture:.15});
        delete presets.Ultra.lp_limit;
    }
    const stabilityPreset=selectBox(Object.keys(stability),v=>{
        custom({stability:v,...(photo?{}:{smart_dual:false}),...stability[v]});sync();
    });
    const fields={};
    const preset=selectBox(["Custom",...Object.keys(presets)],v=>{
        if(!presets[v])return custom({});
        const {native,options}=recipe(v);
        for(const [k,value] of Object.entries(native))set(node,k,value);
        update(node,options);sync();
    });
    function recipe(v){
        const {expression,mask,size,...extra}=presets[v];
        const native={expression_mode:expression,expression_strength:.8,occlusion:mask,parallel_frames:size};
        if(photo)delete native.parallel_frames;
        return {native,options:{...defaults,...stability[extra.stability],...extra,processing:"True Batch",direct:true,tuned:null,preset:v}};
    }
    function custom(change){
        preset.value="Custom";
        update(node,{...change,preset:"Custom",tuned:null});
    }
    function checkPreset(){
        const c=cfg(node);
        if(!Object.hasOwn(presets,c.preset))return;
        const {native,options}=recipe(c.preset);
        if(Object.entries(native).some(([k,v])=>widget(node,k)?.value!==v)||
           Object.entries(options).some(([k,v])=>c[k]!==v))custom({});
    }
    for(const key of ["parallel_frames","expression_mode","expression_strength","occlusion"]){
        const w=widget(node,key);
        if(!w)continue;
        const cb=w.callback;
        w.callback=function(...args){
            const result=cb?.apply(this,args);
            queueMicrotask(checkPreset);
            return result;
        };
    }
    const previousChange=node.onWidgetChanged;
    node.onWidgetChanged=function(name,...args){
        if(["parallel_frames","expression_mode","expression_strength","occlusion"].includes(name))queueMicrotask(checkPreset);
        return previousChange?.call(this,name,...args);
    };
    const nativeLabels={start_seconds:"Start (s)",duration_seconds:"Duration (s)",fps:"Output FPS",parallel_frames:"Batch Size",expression_mode:"Expression Transfer",expression_strength:"Expression Strength",occlusion:"Occlusion Model"};
    for(const [key,name] of Object.entries(nativeLabels)){
        const w=widget(node,key);if(w)w.label=name;
    }
    const size=widget(node,"parallel_frames");
    const processing=selectBox(["Legacy","True Batch"],v=>{
        custom({processing:v});
        if(v==="Legacy"&&size?.value>8)set(node,"parallel_frames",8);
    });
    const benchmarkInfo=el("span","");
    const bench=button("Run Hardware Benchmark",()=>node.rvRun("benchmark"),"Compare processing modes on up to 16 frames. Applies the winner to this node.");
    const clip=input("number",2,1,3,.5);clip.style.width="45px";
    const frame=button("Preview Frame",()=>node.rvRun("frame"));
    const preview=button("Preview Clip",()=>node.rvRun("clip"));
    function explain(control,name,text){
        control.title=text;
        control.setAttribute("aria-label",name);
        return control;
    }
    explain(processing,"Processing Mode","Legacy uses independent workers. True Batch groups model calls and limits them by available memory.");
    explain(preset,"Quality Preset","Resets all processing and hardware options. Editing any of them switches to Custom. Clip and face selection stay unchanged.");
    explain(stabilityPreset,"Stability Preset","Applies mouth protection, edge and temporal settings. You can adjust each value afterwards.");
    explain(clip,"Preview Length","Length of the clip preview in seconds, from 1 to 3.");
    frame.title="Process the paused frame. Inspect detection, alignment and masks in Preview & Save.";
    preview.title="Preview motion around the playhead without exporting the clip.";
    const processingRow=row(el("span","Processing Mode"),processing),presetRow=row(el("span","Quality Preset"),preset);
    processingRow.title=processing.title;presetRow.title=preset.title;
    const target=selectBox(["Largest","Leftmost","Rightmost"],v=>{
        update(node,{photo_target:v,photo_point:null});
        const load=upstream(node,"original_photo");
        load?.rv13?.resetPoint?.();
    });
    if(photo){
        explain(target,"Face Selection","Choose one target per photo. A picked point overrides this rule for the current image only.");
        explain(preset,"Quality Preset","Reset processing controls. Quality uses enhanced alignment, full dual parsing and conservative restoration.");
        presetRow.title=preset.title;
        explain(stabilityPreset,"Protection Preset","Sets edge softness, mouth protection and occlusion sensitivity for this image.");
        box.append(presetRow,row(el("span","Face Selection"),target),processingRow,scroll,status);
    }else box.append(processingRow,presetRow,scroll,row(frame,preview,clip,el("label","sec")),progress,status);
    const help={
        detection_mode:"Legacy uses the original five points. Adaptive checks uncertain faces. Enhanced checks every detected face, even when tracking is enabled.",
        detection_sensitivity:"Higher values trigger more crop checks in Adaptive mode. This does not lower the face detector threshold.",
        crop_margin:"Extra space on each side of the detected face for the second pass. Larger margins include more context.",
        refinement:"Blend reliable mesh points into the five alignment landmarks. Zero keeps crop redetection but skips mesh refinement.",
        lock_threshold:"Minimum identity similarity when a face is locked in Load Video. Higher values reduce mistaken matches but may miss profiles.",
        tracking:"Reuse five points for up to four frames with optical flow. Off checks each frame. Ignored for Enhanced and locked faces.",
        boost:"128 uses one tile per face. 256, 384 and 512 use 4, 9 and 16 tiles respectively and increase processing cost.",
        restore:"Enhance facial detail after swapping. Adaptive skips small or sharp faces. Off saves time and VRAM.",
        direct:"True Batch processes the aligned swap directly and pastes once. Disable for classic ReActor blending.",
        min_span:"Adaptive restoration skips faces with less than this eye spacing in the source frame. Zero disables the size check.",
        sharpness:"Adaptive skips faces above this Laplacian variance at 128 px. Lower values skip more faces. Zero disables this check.",
        restore_io:"Transfer 8-bit crops for compatible fixed-size CUDA restoration models in True Batch. Falls back to standard ONNX.",
        reserve:"Free VRAM headroom in MiB for adaptive limits. This is a scheduling estimate, not a memory guarantee.",
        visibility:"Blend restored details into the swapped face. Zero skips restoration.",
        color:"Match the swapped face to the original lighting and colors.",
        texture:"Bring back fine texture from the original face. High values may also bring back noise.",
        cache:"Reuse detections and masks for the same frames. Turn off for a cold performance comparison.",
        nvdec:"Try NVIDIA video decoding on supported installations. Falls back to software if unavailable.",
        adaptive:"Limit concurrency using free VRAM. Keep on when using restoration or LivePortrait.",
        gpu_masks:"Use CUDA for compatible mask postprocessing in True Batch. Turn off to compare CPU processing.",
        gpu_mesh:"Request CUDA for Balanced expression landmarks in True Batch when available.",
        lp_limit:"Maximum faces per LivePortrait call in True Batch. Choose 1 to reduce VRAM use.",
        dual:"Also parse the generated mouth to protect against displaced or doubled lips.",
        smart_dual:"Skip some secondary mouth checks in True Batch. Leave off for difficult occlusions.",
        protection:"Adaptive protects blocked or mismatched mouths. Preserve Original always keeps the original mouth. Normal disables this guard.",
        margin:"Expand the protected mouth region in aligned face pixels.",
        sensitivity:"Higher values protect more foreground objects and trigger mouth protection earlier.",
        temporal:"Use motion to stabilize the mask across frames. Single-frame previews have no history.",
        history:"Weight of the previous mask. Higher values smooth changes but can delay recovery.",
        soft:"Use soft segmentation probabilities for gentler transitions around the face.",
        edge:"Soften segmentation boundaries in the 256 px aligned face.",
        mouth:"Retain the original mouth interior when expression transfer is enabled.",
        eyes:"Retain original eye detail when expression transfer is enabled.",
        opacity:"Overall swap strength. Zero shows the original frame.",
        erode:"Shrink the swap mask in aligned pixels to avoid hair or background spill.",
        feather:"Blur the final mask boundary in aligned pixels. Large values can soften fine details."
    };
    const groups={
        "Face Detection":[["detection_mode","Detection Mode","Adaptive",["Legacy","Adaptive","Enhanced"]],["detection_sensitivity","Detection Sensitivity",.55],["crop_margin","Crop Margin",.45],["refinement","Landmark Refinement",.65],["lock_threshold","Face Lock Threshold",.4],["tracking","Optical Flow Tracking",false]],
        "Face Detail & Color":[["boost","Pixel Boost",128,[128,256,384,512]],["restore","Face Restoration","Off",["Off","Adaptive","GFPGAN","CodeFormer","GPEN 512","GPEN 1024"]],["visibility","Restoration Strength",.4],["min_span","Minimum Eye Distance (px)",36,null,160,1],["sharpness","Sharpness Threshold",180,null,1000,5],["color","Color Match",0],["texture","Original Texture",0]],
        "Expression & Blending":[["mouth","Keep Mouth Interior",.95],["eyes","Keep Eye Detail",.34],["opacity","Swap Opacity",1],["erode","Mask Erosion (px)",0,null,8,1],["feather","Mask Feather (px)",0,null,12,.5]],
        "Stability & Protection":[["dual","Dual Face Parsing",true],["smart_dual","Smart Dual Parsing",false],["protection","Mouth Protection","Adaptive",["Normal","Adaptive","Preserve Original"]],["margin","Mouth Margin (px)",5,null,20,1],["sensitivity","Occlusion Sensitivity",.75],["soft","Soft Segmentation",true],["edge","Edge Softness (px)",4,null,16,1],["temporal","Temporal Mask",true],["history","Temporal Strength",.55,null,.95,.05]],
        "Performance":[["cache","Cache Analysis",true],["nvdec","NVIDIA Video Decode",false],["adaptive","Limit by Free VRAM",true],["reserve","VRAM Reserve (MiB)",2048,null,6144,256]],
        "True Batch · Hardware":[["direct","Single Paste",false],["restore_io","CUDA Restoration I/O",true],["gpu_masks","GPU Mask Processing",true],["gpu_mesh","GPU Expression Mesh",false],["lp_limit","LivePortrait Batch Limit",2,[1,2,3,4]]]
    };
    if(photo){
        groups["Face Detail & Color"].splice(3,0,["photo_detail","Keep Restoration Resolution",true]);
        help.photo_detail="Keep a restored face at the restoration model’s resolution until the final paste. Requires True Batch and Single Paste.";
        help.detection_mode="Enhanced checks the target again on an original-resolution face crop and refines reliable landmarks. Adaptive checks uncertain faces only.";
        help.cache="Reuse detections and parsing for identical image pixels.";
        processing.title=processingRow.title="True Batch groups Pixel Boost tiles on one face. Legacy uses the original ReActor paste.";
    }
    for(const [title,items] of Object.entries(groups)){
        const details=el("details");details.append(el("summary",title));scroll.append(details);
        if(!photo&&title==="Performance")details.append(row(bench),benchmarkInfo);
        if(title==="Stability & Protection"){
            const line=row(el("span",photo?"Protection Preset":"Stability Preset"),stabilityPreset,button("Reset",()=>stabilityPreset.onchange(),"Reapply the selected stability settings."));
            line.title=stabilityPreset.title;details.append(line);
        }
        for(const [key,label,def,values,max,step] of items){
            if(photo&&["tracking","lock_threshold","temporal","history","nvdec","lp_limit","smart_dual"].includes(key))continue;
            defaults[key]=def;
            const toggle=typeof def==="boolean",value=el("label");
            const field=values?selectBox(values,()=>{}):input(toggle?"checkbox":"range",def,0,max||1,step||.05);
            const line=row(el("span",label),field,value);
            explain(field,label,help[key]);line.title=help[key];
            fields[key]=()=>{
                const v=cfg(node)[key]??stability[stabilityPreset.value]?.[key]??def;
                if(toggle)field.checked=v;else field.value=v;
                value.textContent=values||toggle?"":key==="crop_margin"?Math.round(v*100)+"%":String(v);
            };
            field.oninput=field.onchange=()=>{
                const v=toggle?field.checked:typeof def==="number"?+field.value:field.value;
                if(cfg(node)[key]!==v)custom({[key]:v});
                fields[key]();
            };
            details.append(line);
        }
    }
    const refs=el("select");refs.multiple=true;refs.size=3;refs.style.width="100%";
    const forget=button("Reset completed list",()=>{
        for(const k of Object.keys(localStorage))if(k.startsWith(photo?"rv19.photo.done.":"rv13.done."))localStorage.removeItem(k);
        status.textContent="Batch history cleared · files kept";
    });
    const batch=el("details");batch.append(el("summary","Batch · reference images"),button("Load input images",async()=>{
        try{refs.replaceChildren(...(await request("references")).map(k=>new Option(k,k)));}
        catch(e){status.textContent=e.message;}
    }),refs,button("Queue references",()=>node.rvRun("batch",[])),forget);
    explain(refs,"Reference Images","Select one or more input images to queue separate swaps. Use the Load Image connection.");
    [...batch.querySelectorAll("button")].forEach((b,i)=>b.title=["List the images in the ComfyUI input folder.","Queue a separate job for each selected reference.","Clear the completed-job history without deleting files."][i]);
    scroll.append(batch);
    const sync=()=>{
        checkPreset();
        if(photo)target.value=cfg(node).photo_target||"Largest";
        processing.value=cfg(node).processing||"Legacy";
        stabilityPreset.value=cfg(node).stability||"Balanced";
        preset.value=cfg(node).preset||"Custom";Object.values(fields).forEach(f=>f());
    };
    const w=node.addDOMWidget("rv_panel","RV_PANEL",box,{serialize:false,hideOnZoom:false,getMinHeight:()=>375});
    w.computeSize=width=>[width,375];
    box.style.minHeight="375px";
    function resize(){
        ensurePreview();
        if(node.size[1]<(photo?600:690)||node.size[0]<405)
            node.setSize([Math.max(405,node.size[0]),Math.max(photo?635:710,node.size[1])]);
        sync();
    }
    const configured=node.onConfigure;
    node.onConfigure=function(...args){configured?.apply(this,args);queueMicrotask(resize);};
    queueMicrotask(resize);
    const report=e=>{
        const d=e.detail;
        if(String(node.id)!==String(d.node))return;
        progress.max=d.total;progress.value=d.done;
        status.textContent=d.done+" / "+d.total+" frames · "+d.fps+" FPS · ETA "+d.eta+" s";
    };
    const tune=e=>{
        const d=e.detail;
        if(String(node.id)!==String(d.node))return;
        const r=d.best||d.trial;
        benchmarkInfo.textContent=(d.best?"Applied ":"Testing ")+r.processing+" × "+r.batch_size+" · "+r.fps+" FPS";
        if(d.best){
            benchmarkInfo.title=d.trials.map(t=>t.processing+" × "+t.batch_size+" · "+t.fps+" FPS").join("\n");
            update(node,{preset:"Custom",processing:r.processing,tuned:d.key,gpu_masks:r.gpu_masks??true,gpu_mesh:r.gpu_mesh??false,lp_limit:r.lp_limit??2});
            set(node,"parallel_frames",r.batch_size);sync();
        }
    };
    api.addEventListener("rv16.benchmark",tune);
    api.addEventListener("rv13.progress",report);
    const removed=node.onRemoved;
    node.onRemoved=function(...args){api.removeEventListener("rv16.benchmark",tune);api.removeEventListener("rv13.progress",report);return removed?.apply(this,args);};
    node.rvRun=async(kind,keys=[],labels=[])=>{
        try{
            const load=upstream(node,photo?"original_photo":"video"),save=photo?null:children(node,"RVSave")[0];
            if(photo&&load?.type!=="RVPhotoLoad")throw Error("Connect Load Image Gallery to original_photo to queue a batch.");
            if(!load)throw Error("Connect Load Video to FaceSwap.");
            if(kind==="batch"&&!keys.length&&!refs.selectedOptions.length)throw Error("Select reference images first.");
            const p=await app.graphToPrompt();
            const sub={};
            function add(id){
                if(sub[id])return;
                const def=p.output[id];
                if(!def)throw Error("Missing input node "+id);
                sub[id]=def;
                for(const arg of Object.values(def.inputs))if(Array.isArray(arg)&&p.output[arg[0]])add(arg[0]);
            }
            const saveIds=[];
            if(photo){
                let hasFinal=false;
                for(const [id,def] of Object.entries(p.output)){
                    if(!["SaveImage","PreviewImage"].includes(def.class_type))continue;
                    let link=def.inputs?.images;
                    if(!Array.isArray(link))continue;
                    if(p.output[link[0]]?.class_type==="MaskToImage")link=p.output[link[0]].inputs.mask;
                    if(!Array.isArray(link)||String(link[0])!==String(node.id))continue;
                    add(id);
                    if(link[1]===1){
                        hasFinal=true;
                        if(def.class_type==="SaveImage")saveIds.push(id);
                    }
                }
                if(!hasFinal)throw Error("Connect final_image to Save Image or Preview Image.");
            }
            if(save && p.output[save.id])add(save.id);
            // Only include explicit still-image destinations on the preview socket.
            if(kind==="frame"){
                for(const [id,def] of Object.entries(p.output)){
                    const link=def.inputs?.images;
                    if(["SaveImage","PreviewImage"].includes(def.class_type) &&
                        Array.isArray(link) && String(link[0])===String(node.id) && link[1]===3)add(id);
                }
            }
            if(!sub[node.id])throw Error(kind==="frame"?
                "Connect preview_image to Save Image or video to Preview & Save.":
                "Connect video to Preview & Save.");
            const selectedRefs=kind==="batch"?Array.from(refs.selectedOptions,o=>o.value):[];
            const src=upstream(node,photo?"reference_image":"source_image");
            if(selectedRefs.length&&(!src||src.type!=="LoadImage"||upstream(node,"face_model")))throw Error("Use Load Image only for multiple references.");
            if(!keys.length)keys=[null];
            if(!selectedRefs.length)selectedRefs.push(null);
            let count=0,skipped=0;
            // Assign positions after filtering completed jobs. Keep run IDs out of resume hashes.
            const jobs=[],snapshot=cfg(node);
            let preparationError;
            try{
                for(const [videoIndex,key] of keys.entries())for(const ref of selectedRefs){
                    const output=JSON.parse(JSON.stringify(sub));
                    const args=output[node.id].inputs,settings={...snapshot};
                    if(key){
                        const sep=key.lastIndexOf("/");
                        Object.assign(output[load.id].inputs,{folder:key.slice(0,sep),selected:key.slice(sep+1)});
                        delete settings.lock;
                        if(photo)delete settings.photo_point;
                    }
                    if(!output[load.id].inputs.selected)throw Error(photo?"Select a photo first.":"Select a video first.");
                    if(ref)output[src.id].inputs.image=ref;
                    if(kind!=="batch"){
                        const v=load.rv13.player;
                        if(!v.readyState)throw Error("Wait for the video to load.");
                        v.pause();
                        const duration=Math.min(3,Math.max(1,Number(clip.value)||2));
                        const rate=load.rv13.info().fps||30;
                        args.start_seconds=Math.max(0,Math.min(v.currentTime, v.duration-1/rate)-(kind==="frame"?0:duration/2));
                        args.duration_seconds=kind==="frame"?1/rate:duration;
                        if(kind==="benchmark"){
                            args.start_seconds=Math.max(0,Math.min(v.currentTime,v.duration-16/rate));
                            args.duration_seconds=1/rate;
                            settings.benchmark=true;
                        }
                        settings.preview=kind==="benchmark"?"frame":kind;
                        settings.nonce=Date.now();
                    }else{
                        args.options=JSON.stringify(settings);
                        const chosen=output[load.id].inputs;
                        const meta=await (photo?photoInfo:request)("info",chosen.folder+"/"+chosen.selected);
                        const versions=[output,meta.version];
                        if(photo&&src?.type==="LoadImage"&&!upstream(node,"face_model")){
                            const reference=output[src.id].inputs.image;
                            try{versions.push((await photoInfo("info","input/"+reference)).version);}
                            catch{/* Some Load Image providers use virtual paths. */}
                        }
                        const data=new TextEncoder().encode(JSON.stringify(versions));
                        if(crypto.subtle){
                            const id=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",data))).join("-");
                            if(photo&&saveIds.length){
                                const record=localStorage.getItem("rv19.photo.done."+id);
                                if(record&&await photoOutputsExist(record)){skipped++;continue;}
                            }
                            const done=!photo&&localStorage.getItem("rv13.done."+id);
                            if(done&&await api.fetchApi("/rvstudio13/info?"+new URLSearchParams({key:"output/"+done})).then(r=>r.ok)){skipped++;continue;}
                            settings.batch=id;
                        }
                    }
                    const label=labels[videoIndex]||output[load.id].inputs.selected;
                    jobs.push({output,settings,name:ref?label+" / "+ref:label});
                }
            }catch(error){preparationError=error;}
            const run=Array.from(crypto.getRandomValues(new Uint32Array(4))).join("-");
            for(const {output,settings,name} of jobs){
                if(kind==="batch"){
                    settings.batch_run={run,index:count,total:jobs.length,name};
                    if(photo)settings.batch_run.photo=true;
                    if(!count)settings.batch_run.names=jobs.map(job=>job.name);
                }
                output[node.id].inputs.options=JSON.stringify(settings);
                const submission=await api.queuePrompt(0,{workflow:p.workflow,output});
                if(photo&&settings.batch&&saveIds.length&&submission?.prompt_id){
                    if(photoJobs.size>=2048)photoJobs.delete(photoJobs.keys().next().value);
                    photoJobs.set(submission.prompt_id,{id:settings.batch,waiting:new Set(saveIds),files:[]});
                }
                count++;
                status.textContent="Queued "+count+" · skipped "+skipped;
            }
            if(preparationError)throw preparationError;
            if(!count)status.textContent="Already complete · "+skipped;
        }catch(e){status.title=status.textContent=e.message;console.error("[RV]",e);}
    };
    return {reload:resize};
}

function comparison(node,box,status,player){
    box.classList.add("rv13");
    const stage=el("div");stage.className="rv-stage";
    const original=el("video"),image=el("img"),before=el("img");
    original.muted=true;original.playsInline=true;
    before.className=original.className="before";
    stage.append(player,image,original,before);
    image.hidden=original.hidden=before.hidden=true;
    let offset=0,isFrame=false,current=null,compare=false;
    const slide=input("range",50,0,100,1);
    function split(){
        before.hidden=!isFrame||!compare;
        original.hidden=isFrame||!compare;
        original.style.clipPath=before.style.clipPath="inset(0 "+(100-slide.value)+"% 0 0)";
        slide.disabled=!compare;
    }
    const sync=()=>{
        if(!compare||isFrame||!original.readyState)return;
        const t=player.currentTime+offset;
        if(Math.abs(original.currentTime-t)>.06)original.currentTime=t;
        original.playbackRate=player.playbackRate;
        if(!player.paused&&original.paused)original.play().catch(()=>{});
    };
    original.onloadedmetadata=()=>{original.currentTime=offset+player.currentTime;sync();};
    for(const evt of ["play","seeked","timeupdate","ratechange","playing"])player.addEventListener(evt,sync);
    for(const evt of ["pause","waiting","ended"])player.addEventListener(evt,()=>original.pause());
    const toggle=button("Before / After",()=>{
        compare=!compare;toggle.classList.toggle("rv-on",compare);split();
        if(compare)sync();else original.pause();
    });
    slide.oninput=split;
    const views=selectBox(["Swapped","Original","Mask","Overlay","Occlusion","Detection","Landmarks","Alignment","Confidence"],v=>{
        if(!isFrame||!current)return;
        image.src=endpoint("temp",current.file.replace(/(?:_frame\.png|\.mp4)$/,"_"+({Swapped:"frame",Original:"source",Mask:"mask",Overlay:"overlay",Occlusion:"occ",Detection:"detection",Landmarks:"landmarks",Alignment:"alignment",Confidence:"confidence"}[v])+".png"));
    });
    views.title="Detection compares initial and selected points. Landmarks shows the mesh. Alignment shows the input crop. Confidence reports detector score and geometry risk.";
    const loop=button("Loop",()=>{player.loop=!player.loop;loop.classList.toggle("rv-on",player.loop);});
    const full=button("⛶",()=>document.fullscreenElement?document.exitFullscreen():box.requestFullscreen(),"Fullscreen");
    const open=button("Output ↗",async()=>{
        const r=await api.fetchApi("/rvstudio13/open-output",{method:"POST",headers:{"X-RV-Local":"1"}});
        if(!r.ok)status.textContent=await r.text();
    });
    const cleanup=node.onRemoved;
    node.onRemoved=function(...args){original.pause();original.removeAttribute("src");original.load();return cleanup?.apply(this,args);};
    const details=el("details"),stats=el("pre");stats.style.cssText="white-space:pre-wrap;max-height:95px;overflow:auto";
    let diagnostics=null;
    const download=button("Download diagnostics",()=>{
        if(!diagnostics)return;
        const link=el("a");
        link.download="RVStudio-performance-"+Date.now()+".json";
        link.href=URL.createObjectURL(new Blob([JSON.stringify(diagnostics,null,2)],{type:"application/json"}));
        link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
    });
    download.disabled=true;
    details.append(el("summary","Performance"),download,stats);
    box.append(status,stage,row(toggle,slide),row(views,loop,full,open),details);
    views.disabled=toggle.disabled=true;split();
    const exec=node.onExecuted;
    node.onExecuted=function(data){
        exec?.call(this,data);
        const name=data?.rv_saved?.[0],m=data?.rv_preview?.[0]||data?.rv_meta?.[0];
        if(!m&&!name)return;
        current=m||{};offset=current.start||0;
        player.pause();original.pause();player.onerror=null;
        for(const v of [player,original]){v.removeAttribute("src");v.load();}
        isFrame=current.preview==="frame";
        views.disabled=!isFrame;views.value="Swapped";
        toggle.disabled=!current.source;
        if(toggle.disabled)compare=false;
        image.hidden=!isFrame;player.hidden=isFrame;
        if(isFrame){
            views.onchange();before.src=endpoint("temp",current.file.replace(/(?:_frame\.png|\.mp4)$/,"_source.png"));
        }else{
            if(current.source){
                original.onerror=()=>{original.onerror=null;original.src=endpoint("proxy",current.source);};
                original.src=url("play",current.source);
            }
            if(name){
                player.onerror=()=>{player.onerror=null;player.src=endpoint("proxy","output/"+name);};
                player.src=url("play","output/"+name);
            }else player.src=endpoint("temp",current.file);
        }
        if(current.batch&&name)localStorage.setItem("rv13.done."+current.batch,name);
        status.title=status.textContent=name||("Preview · "+offset.toFixed(3)+" s · "+current.frames+" frames");
        const perf=current.stats||{};
        diagnostics={benchmark:current.benchmark_report,render:perf,frames:current.frames,faces:current.hits,
            settings:Object.fromEntries(["preset","processing","parallel_frames","direct","detection_mode","detection_sensitivity","crop_margin","refinement","lock_threshold","expression_mode","expression_strength","occlusion","boost","restore","visibility","min_span","sharpness","restore_io","color","texture","dual","smart_dual","protection","margin","sensitivity","soft","edge","tracking","temporal","history","opacity","mouth","eyes","erode","feather","adaptive","reserve","lp_limit","gpu_masks","gpu_mesh","cache","hardware_decode","rate"].map(k=>[k,current[k]]))};
        download.disabled=false;
        const test=current.benchmark_report;
        const summary=test?"Processing "+test.best.fps+" FPS · End-to-end "+(test.end_to_end?.render_fps??"–")+" FPS":
            isFrame?"Preview "+Math.round((perf.render_s||0)*1000)+" ms":"End-to-end "+(perf.render_fps??perf.fps??"–")+" FPS";
        stats.textContent=summary+"\n"+JSON.stringify(diagnostics,null,2);
        const swap=upstream(node);
        if(swap?.rvInfo&&perf.fps)swap.rvInfo.textContent=current.frames+" frames · "+perf.fps+" FPS · "+perf.elapsed+" s";
        split();
    };
}

function mountIdentity(node){
    const options=widget(node,"options"), preset=widget(node,"preset");
    if(!options||!preset)return;
    options.type="converted-widget";options.computeSize=()=>[0,-4];options.hidden=true;options.draw=()=>{};
    const box=el("div");box.className="rv-panel rv13";box.dataset.node="RVIdentityBuilder";
    for(const type of ["wheel","pointerdown","mousedown","dblclick"])box.addEventListener(type,e=>e.stopPropagation());
    const info=el("div","One person per project · largest face in each frame.");
    info.style.cssText="color:#ace4d6;overflow-wrap:anywhere";
    const scroll=el("div");scroll.className="rv-scroll";
    const custom=el("span","");
    const controls=[];
    const profiles={Fast:{fps:1,visibility:0,tests:0,finalists:0,self_test:false},Balanced:{fps:2,tests:4,finalists:2,primaries:3},Ultra:{fps:6,batch:8}};
    const sync=()=>{
        const values=cfg(node),base=profiles[preset.value]||{};
        for(const [key,control,value] of controls){
            const v=values[key]??base[key]??value;
            if(control.type==="checkbox")control.checked=v;else control.value=v;
        }
        custom.textContent=Object.keys(values).length?"Custom · "+preset.value:preset.value;
    };
    const reset=()=>{set(node,"options","{}");sync();};
    const change=preset.callback;
    preset.callback=function(...args){change?.apply(this,args);reset();};
    function group(title,fields){
        const details=el("details");details.append(el("summary",title));
        for(const [key,label,tip,value,min,max,step=1] of fields){
            const flag=typeof value==="boolean";
            const control=input(flag?"checkbox":"number",value,min,max,step);
            control.style.cssText=flag?"flex:none":"width:78px;flex:none";
            control.onchange=()=>{
                update(node,{[key]:flag?control.checked:Math.max(min,Math.min(max,Number(control.value)))});
                sync();
            };
            const field=row(el("span",label),control);field.title=tip;
            details.append(field);controls.push([key,control,value]);
        }
        scroll.append(details);
    }
    group("Frame selection",[
        ["fps","Analysis FPS","Samples per second of each video.",3,.1,30,.1],
        ["yaw","Yaw limit °","Maximum estimated turn left or right.",20,1,90],
        ["pitch","Pitch limit °","Maximum estimated angle up or down.",20,1,90],
        ["roll","Roll limit °","Maximum estimated head tilt.",20,1,90],
        ["confidence","Detection confidence","Minimum detector confidence. Face pixel size only affects ranking.",.65,0,1,.01],
        ["sharpness","Blur threshold","Minimum Laplacian variance on an aligned face. Zero disables rejection.",16,0,1000],
        ["visibility","Visible face fraction","Minimum central XSeg coverage. Zero skips XSeg.",.75,0,1,.01],
        ["duplicates","Remove near duplicates","Keep the higher-quality crop of visually similar faces.",true]
    ]);
    group("Model building",[
        ["maximum","Reference limit","Compare the top 5, 10, 15, 20 and the last partial group up to this cap.",20,1,20],
        ["singles","Single portraits","Also test each of the top ranked images separately.",5,1,5],
        ["Mean","Mean","Average raw ReActor embeddings.",true],
        ["Median","Median","Take the median of each embedding component.",true],
        ["Mode","Mode","Component-wise mode. Ties use the smallest value, as in SciPy.",true],
        ["Weighted","Weighted mean","Average normalized embeddings using frame quality.",true]
    ]);
    group("Optimization & validation",[
        ["tests","Test portraits","Synthetic target portraits per candidate. Zero ranks by embedding similarity only.",8,0,8],
        ["finalists","Blends to refine","Select up to three group models. Zero skips extra passes.",3,0,3],
        ["primaries","Primary references","Try emphasizing each of the first N images separately.",5,0,5],
        ["influence","Primary influence","Mix this fraction of one reference into the normalized group vector.",.25,0,.95,.05],
        ["batch","Swap batch size","Maximum simultaneous validation targets on CUDA. CPU uses single calls.",4,1,8],
        ["self_test","Self-swap preview","Show up to four original and swapped pairs for the winner. Does not affect ranking.",true]
    ]);
    const build=button("Build selected",async()=>{
        build.disabled=true;
        try{
            const p=await app.graphToPrompt(),output={},selection={};
            function add(id){
                if(output[id])return;
                const def=p.output[id];if(!def)throw Error("Missing node "+id);
                output[id]=def;
                for(const link of Object.values(def.inputs))if(Array.isArray(link)&&p.output[link[0]])add(link[0]);
            }
            add(node.id);
            for(const key of ["video","images"]){
                const loader=upstream(node,key);
                if(!loader?.rv13?.picked.size)continue;
                const keys=await loader.rv13.collect();
                selection[key]=keys;
                const cut=keys[0].lastIndexOf("/");
                Object.assign(output[loader.id].inputs,{folder:keys[0].slice(0,cut),selected:keys[0].slice(cut+1)});
            }
            if(!Object.keys(selection).length)throw Error("Ctrl or Shift + click gallery thumbnails first.");
            output[node.id].inputs.options=JSON.stringify({...cfg(node),selection});
            await api.queuePrompt(0,{workflow:p.workflow,output});
            info.textContent="Queued one model from "+Object.values(selection).flat().length+" selected files.";
        }catch(e){info.textContent=e.message||String(e);}finally{build.disabled=false;}
    },"Rank all selected photos with a usable face, including duplicates, up to the reference limit. Quality filters still apply to video. Queues this builder only.");
    node.rvBuild=()=>build.click();
    const tabs=row(),view=el("div");
    view.style.cssText="overflow:auto;min-height:155px;flex:1.6;background:#141b21;padding:5px;border-radius:6px";
    let report;
    function render(tab){
        view.replaceChildren();
        for(const b of tabs.children)b.classList.toggle("rv-on",b.textContent===tab);
        if(!report){
            view.append(el("p","Queue processes the active clip or photo. For one model from several files, Ctrl / Shift + click thumbnails and use Build selected."));return;
        }
        const photo=(i)=>{
            const img=el("img");
            img.src=api.apiURL("/view?"+new URLSearchParams({type:"temp",filename:report.previews[i]}));
            img.style.cssText="width:100%;display:block;border-radius:4px;cursor:zoom-in";
            img.onclick=()=>window.open(img.src,"_blank","noopener");return img;
        };
        const best=report.candidates[0];
        if(tab==="References"){
            const grid=el("div");grid.style.cssText="display:grid;grid-template-columns:repeat(auto-fill,minmax(94px,1fr));gap:6px";
            report.references.forEach((r,i)=>{
                const cell=el("div"),active=best.ranks.includes(i+1);
                cell.style.color=active?"#7ce6bf":"#a0aeba";
                cell.title=r.source+" · "+(r.pixels||[]).join(" × ")+" px · pitch, yaw, roll "+r.pose.map(Math.round).join(", ");
                cell.append(photo(i+1),el("small",(active?"✓ ":"")+"#"+(i+1)+" · "+Math.round(r.quality*100)+"/100"));
                grid.append(cell);
            });
            view.append(grid);
        }else if(tab==="Comparison"){
            view.append(el("p",report.targets||report.self_similarity.length?
                "Original → swap · "+report.targets+" synthetic targets, then "+report.self_similarity.length+" self tests":"Swap tests off. Showing selected crops."),photo(0));
        }else{
            const table=el("table");table.style.cssText="width:100%;text-align:left;font-variant-numeric:tabular-nums";
            const header=el("tr");for(const h of ["Method","N","Primary","Score","Transfer"])header.append(el("th",h));
            table.append(header);
            report.candidates.forEach((c,i)=>{
                const tr=el("tr");if(!i)tr.style.background="#285244";
                for(const v of [c.method,c.images,c.primary|| (c.images===1?c.ranks[0]:"–"),c.score.toFixed(4),c.transfer?.toFixed(4)??"–"])tr.append(el("td",String(v)));
                table.append(tr);
            });
            const validation=report.validation.length?report.validation.length+" held out":"scored against build photos";
            view.append(el("p",report.samples+" samples · "+validation+" · rejected "+JSON.stringify(report.rejected)),table);
        }
    }
    for(const key of ["References","Comparison","Results"])tabs.append(button(key,()=>render(key)));
    box.append(row(custom,button("Reset",reset,"Restore preset defaults."),build),scroll,info,tabs,view);
    const done=node.onExecuted;
    node.onExecuted=function(data){
        done?.call(this,data);
        if(!data.rv_identity)return;
        report=data.rv_identity[0];
        const best=report.candidates[0];
        info.textContent=(report.model||"In memory")+" · "+best.method+" × "+best.images+" · score "+best.score.toFixed(4);
        render("References");
    };
    const panel=node.addDOMWidget("rv_panel","RV_PANEL",box,{serialize:false,hideOnZoom:false,getMinHeight:()=>405});
    panel.computeSize=w=>[w,405];
    queueMicrotask(()=>{node.setSize([Math.max(445,node.size[0]),Math.max(685,node.size[1])]);sync();});
    render("References");return {reload:sync};
}

function mount(node,type) {
    if(type==="RVIdentityBuilder")return mountIdentity(node);
    if(type==="RVSwap"||type==="RVPhotoSwap")return mountSwap(node,type==="RVPhotoSwap");
    const pictures = type==="RVImageViewer"||type==="RVPhotoLoad";
    const viewer = type==="RVImageViewer" || type==="RVViewer", save = type==="RVSave";
    const folder=node.widgets?.find(w=>w.name==="folder");
    const selected=node.widgets?.find(w=>w.name==="selected");
    if (!save && (!folder || (!viewer && !selected))) return;
    const host=el("div"), box=el("div");
    host.style.cssText="width:100%;height:100%;pointer-events:auto;";
    if(type==="RVPhotoLoad"&&app.ui?.settings?.getSettingValue?.("Comfy.VueNodes.Enabled")){
        host.style.transform="translateY(98px)";
    }
    host.append(box);
    box.className="rv-panel";
    box.dataset.node=type;
    for (const evt of ["wheel","pointerdown","mousedown","dblclick"]) box.addEventListener(evt,e=>e.stopPropagation());
    const player=el(pictures?"img":"video"), status=el("span",save?"Run workflow to save a video":"Loading…");
    if(pictures){
        player.className="rv-picture";
        player.alt="Selected image";
    }else{
        player.controls=true;
        player.playsInline=true;
        player.preload="metadata";
    }
    player.hidden=!save;
    let dialog, pending, revision=0;
    const blobs=[];
    function reset(){
        ++revision;
        pending?.abort();
        player.onerror=null;
        if(!pictures)player.pause();
        player.removeAttribute("src");
        if(!pictures)player.load();
        player.hidden=true;
        for(const b of blobs) URL.revokeObjectURL(b);
        blobs.length=0;
    }
    function play(key,v,auto,blob=null){
        player.hidden=false;
        if(pictures){
            player.onerror=()=>{status.textContent="Cannot display this image in the browser.";};
            player.src=blob||url("images/view",key,v);
            return;
        }
        let retried=false;
        player.onerror=()=>{
            if(blob || retried){
                status.textContent="Codec unsupported. Try a server folder or MP4 (H.264).";
                return;
            }
            retried=true;
            player.src=viewer?url("preview",key,v):endpoint("proxy",key);
            if(auto) player.play().catch(()=>{});
        };
        player.src=blob || url("play",key,v);
        if(auto) player.play().catch(()=>{});
    }
    function expand(){
        if(dialog?.open) return;
        dialog=el("dialog");
        dialog.className="rv-modal";
        const close=el("button","Close gallery  ×");
        close.onclick=()=>dialog.close();
        dialog.append(close,box);
        document.body.append(dialog);
        dialog.onclose=()=>{host.append(box);dialog.remove();};
        dialog.showModal();
    }
    const reserve=save?245:viewer?165:200;
    const minimum=save?340:viewer?290:485;
    const available=()=>Math.max(minimum,Math.floor((node.size?.[1]||600)-reserve));
    if(!standalone && !save){
        const button=node.addWidget("button","Open gallery ↗",null,expand,{serialize:false});
        button.serialize=false;
    }
    const w=node.addDOMWidget("rv_panel","RV_PANEL",host,{
        serialize:false,hideOnZoom:false,getMinHeight:()=>minimum,getHeight:available
    });
    w.computeSize=width=>[width,minimum];
    function fit(size){
        if(standalone)return;
        const h=Math.max(minimum,Math.floor((size?.[1]||node.size[1])-reserve));
        host.style.height=h+"px";
        host.style.minHeight=h+"px";
    }
    const oldResize=node.onResize;
    node.onResize=function(size,...args){
        const result=oldResize?.call(this,size,...args);
        fit(size);
        return result;
    };
    function resize(){
        if(standalone)return;
        if(node.size[0]<325 || node.size[1]<minimum+reserve)
            node.setSize([Math.max(node.size[0],430),Math.max(node.size[1],save?705:viewer?660:805)]);
        fit(node.size);
    }
    resize();
    const oldRemove=node.onRemoved;
    node.onRemoved=function(...args){
        reset();
        dialog?.close();
        return oldRemove?.apply(this,args);
    };
    if(save){
        comparison(node,box,status,player);
        return {reload:resize};
    }

    const header=el("header"), up=el("button","↑"), dirs=el("select"), refresh=el("button","↻");
    const local=el("button","Local folder…"), picker=el("input"), grid=el("main");
    picker.type="file";
    picker.webkitdirectory=true;
    picker.multiple=true;
    picker.hidden=true;
    up.title="Parent folder / input / output";
    refresh.title="Refresh server folder";
    local.title=type==="RVPhotoLoad"?"Select local images. Clicking one or queueing selected images copies them to input/RVImports.":pictures?"View local images in your browser":viewer?"Play local videos in your browser":"Click to import one clip or Ctrl / Shift + click and Queue selected to import a batch to input/RVImports";
    const fallback=()=>{picker.value="";picker.click();};
    local.onclick=()=>tools?tools.bookmarks.browse(fallback):fallback();
    header.append(up,dirs,refresh,local,picker);
    box.append(header,grid,status,player);
    let tools;
    const changed=()=>{
        node.setDirtyCanvas?.(true,true);
        node.graph?.change?.();
    };
    function select(folderName,fileName){
        folder.value=folderName;
        if(selected) selected.value=fileName;
        changed();
    }
    function highlight(card){
        grid.querySelector(".rv-selected")?.classList.remove("rv-selected");
        card.classList.add("rv-selected");
    }
    function cardFor(label){
        const card=el("button");
        card.title=label;
        const img=el("img");
        img.alt=pictures?label:"▶";
        img.loading="lazy";
        card.append(img,el("span",label));
        grid.append(card);
        return {card,img};
    }
    function refreshGrid(data){
        grid.replaceChildren();
        for(const f of data.files){
            const {card,img}=cardFor(f.label);
            img.src=pictures?url("images/thumb",f.key,f.v):endpoint("thumb",f.key);
            if(selected.value===f.label)highlight(card);
            card.onclick=()=>{highlight(card);select(data.key,f.label);status.textContent=f.label;play(f.key,f.v,true);};
        }
        tools.fill(data);
    }
    async function load(){
        reset();
        const current=revision;
        const key=String(folder.value||"").trim().replaceAll("\\","/").replace(/\/+$/,"");
        grid.replaceChildren();
        dirs.replaceChildren(new Option(key||"Choose server folder",""));
        up.disabled=!key;
        status.textContent="Loading…";
        try{
            tools?.bookmarks.server("");
            tools?.loading();
            const r=await api.fetchApi((pictures?"/rvstudio/images/list?":tools?"/rvstudio13/list?":"/rvstudio/list?")+new URLSearchParams({key}),{cache:"no-store"});
            if(!r.ok) throw Error("HTTP "+r.status);
            const data=await r.json();
            if(current!==revision)return;
            if(tools&&data.key!==folder.value){folder.value=data.key;dirs.options[0].text=data.key;}
            for(const f of data.folders)dirs.add(new Option(f.label,f.key));
            status.textContent=data.files.length?data.files.length+(pictures?" images":" videos"):key?"Empty folder · choose another or Local folder…":"Choose input or output above";
            for(const f of data.files){
                const {card,img}=cardFor(f.label);
                img.src=tools&&!pictures?endpoint("thumb",f.key)+"&v="+f.v:url(pictures?"images/thumb":"thumb",f.key,f.v);
                if(selected?.value===f.label){highlight(card);play(f.key,f.v,false);}
                card.onclick=()=>{
                    highlight(card);
                    if(!viewer) select(data.key??key,f.label);
                    status.textContent=f.label;
                    play(f.key,f.v,true);
                };
            }
            tools?.fill(data);
        }catch(e){
            if(current===revision)status.textContent="Folder unavailable ("+e.message+"). Try ↑ or Local folder…";
        }
    }
    function change(key){tools?.bookmarks.clear();select(key,"");load();}
    up.onclick=()=>change(String(folder.value||"").split("/").slice(0,-1).join("/"));
    dirs.onchange=()=>change(dirs.value);
    refresh.onclick=()=>{if(!tools?.bookmarks.restore(true))load();};

    picker.onchange=async()=>{
        const files=Array.from(picker.files).filter(f=>pictures?/\.(png|jpe?g|webp|gif|bmp|avif)$/i.test(f.name):/\.(mp4|m4v|mov|mkv|avi|webm|mpg|mpeg|ts)$/i.test(f.name));
        if(tools)tools.bookmarks.pick(files);
        else showLocal(files,false);
    };
    async function showLocal(files,restoring,name){
        tools?.local();
        reset();
        const current=revision;
        grid.replaceChildren();
        dirs.replaceChildren(new Option("Local · "+(name||files[0]?.webkitRelativePath.split("/")[0]||"folder"),""));
        up.disabled=false;
        if(selected&&!restoring)select("input","");
        status.textContent=files.length+(pictures?(viewer?" local images":" local images · Ctrl / Shift + click for batch"):viewer?" local videos":" local videos · click to import or Ctrl / Shift + click for batch");
        const thumbs=[];
        for(const [index,file] of files.entries()){
            const blob=URL.createObjectURL(file);
            blobs.push(blob);
            const {card,img}=cardFor(file.name);
            tools?.decorate(card,{key:file.webkitRelativePath||file.name,mtime:file.lastModified,size:file.size},blob,file);
            if(pictures)img.src=blob;else thumbs.push([blob,img]);
            if(restoring&&selected?.value&&(node.properties.galleryIndex===index||node.properties.galleryIndex===previewKey(file))){
                highlight(card);play(file.name,"",false,blob);
            }
            card.onclick=async()=>{
                highlight(card);
                play(file.name,"",true,blob);
                status.textContent=file.name;
                if(viewer)return;
                select("input","");
                pending?.abort();
                const ctl=pending=new AbortController();
                status.textContent="Importing to input/RVImports…";
                try{
                    const data=await importClip(file,ctl.signal,pictures);
                    if(current!==revision || ctl.signal.aborted)return;
                    if(tools)node.properties.galleryIndex=previewKey(file);
                    select(data.folder,data.selected);
                    tools?.current(data.folder+"/"+data.selected);
                    status.textContent="Ready · "+data.selected;
                    if(player.error)play(data.folder+"/"+data.selected,"",true);
                }catch(e){
                    if(!ctl.signal.aborted)status.textContent="Import failed: "+e.message;
                }
            };
        }
        if(pictures)tools?.reorder();
        async function worker(){
            while(thumbs.length && current===revision){
                const [src,img]=thumbs.shift();
                const clip=el("video");
                clip.muted=true;
                await new Promise(done=>{
                    const timeout=setTimeout(done,5000);
                    clip.onerror=done;
                    clip.onloadedmetadata=()=>{clip.currentTime=Math.min(.5,clip.duration/3)||0;};
                    clip.onseeked=()=>{
                        const c=el("canvas");c.width=448;c.height=252;
                        const s=Math.min(c.width/clip.videoWidth,c.height/clip.videoHeight);
                        const x=clip.videoWidth*s,y=clip.videoHeight*s;
                        c.getContext("2d").drawImage(clip,(448-x)/2,(252-y)/2,x,y);
                        img.src=c.toDataURL("image/jpeg",.8);
                        clearTimeout(timeout);done();
                    };
                    clip.src=src;
                });
                clip.removeAttribute("src");clip.load();
            }
        }
        await Promise.all([worker(),worker()]);
    }
    if(!viewer&&!standalone)tools=toolsForLoad(node,{pictures,box,header,dirs,grid,player,folder,selected,status,change,load,refreshGrid,showLocal});
    const cb=folder.callback;
    folder.callback=function(...args){cb?.apply(this,args);tools?.bookmarks.clear();if(selected)selected.value="";queueMicrotask(load);};
    const onSelect=selected?.callback;
    if(selected)selected.callback=function(...args){onSelect?.apply(this,args);queueMicrotask(load);};
    const reload=()=>{resize();if(!tools?.bookmarks.restore())load();};
    const configure=node.onConfigure;
    node.onConfigure=function(...args){configure?.apply(this,args);queueMicrotask(reload);};
    queueMicrotask(reload);
    return {reload};
}

if(standalone){
    const widgets=["folder","selected"].map(name=>{
        const input=document.getElementById(name);
        input.value=name==="folder"?"input":"";
        return {name,get value(){return input.value;},set value(v){input.value=v;}};
    });
    mount({widgets,addDOMWidget(name,type,host){
        host.style.height="78vh";
        document.getElementById("panel").append(host);
        return {};
    }},"RVLoad");
}else{
    const instances=new WeakMap();
    function attach(node,reload=false){
        const type=node.comfyClass||node.type;
        if(!["RVIdentityBuilder","RVLoad","RVViewer","RVImageViewer","RVSave","RVSwap","RVPhotoLoad","RVPhotoSwap"].includes(type))return;
        if(instances.has(node)){
            if(reload)instances.get(node).reload();
            return;
        }
        if(node.widgets?.some(w=>w.name==="rv_panel"))return;
        try{
            const panel=mount(node,type);
            if(panel)instances.set(node,panel);
        }catch(error){console.error("[RV Studio 2.5.0]",type,error);}
    }
    app.registerExtension({
        name:"RVStudio.Studio130",
        nodeCreated(node){attach(node);},
        loadedGraphNode(node){queueMicrotask(()=>attach(node,true));},
        afterConfigureGraph(){for(const node of app.graph?._nodes||[])attach(node,true);},
        setup(){for(const node of app.graph?._nodes||[])attach(node);}
    });
    console.info("[RV Studio 2.5.0] Gallery extension loaded");
}
