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
.rv-panel main:has(~ video:not([hidden])) {flex: 0.8 1 0}
.rv-panel video {flex:1.2 1 0}
@container (max-width:360px) { .rv-panel main {grid-template-columns:repeat(2,minmax(0,1fr))} .rv-panel main img {height:min(23cqw,20cqh)} }

.rv-panel > span {flex-shrink:0}
.rv-modal {position:fixed;inset:0;width:min(960px,92vw);height:85vh;padding:0;border:0;color:white;background:#15191f}
.rv-modal::backdrop {background:#000a}
.rv-modal .rv-panel {height:calc(100% - 38px)}
.rv-modal > button {width:100%;height:38px;background:#364351;color:white;cursor:pointer}
`;

function mount(node,type) {
    const viewer = type==="RVViewer", save = type==="RVSave";
    const folder=node.widgets?.find(w=>w.name==="folder");
    const selected=node.widgets?.find(w=>w.name==="selected");
    if (!save && (!folder || (!viewer && !selected))) return;
    const host=el("div"), box=el("div");
    host.style.cssText="width:100%;height:100%;pointer-events:auto;";
    host.append(box);
    box.className="rv-panel";
    box.dataset.node=type;
    for (const evt of ["wheel","pointerdown","mousedown","dblclick"]) box.addEventListener(evt,e=>e.stopPropagation());
    const player=el("video"), status=el("span",save?"Run workflow to save a video":"Loading…");
    player.controls=true;
    player.playsInline=true;
    player.preload="metadata";
    player.hidden=!save;
    let dialog, pending, revision=0;
    const blobs=[];
    function reset(){
        ++revision;
        pending?.abort();
        player.onerror=null;
        player.pause();
        player.removeAttribute("src");
        player.load();
        player.hidden=true;
        for(const b of blobs) URL.revokeObjectURL(b);
        blobs.length=0;
    }
    function play(key,v,auto,blob=null){
        player.hidden=false;
        let retried=false;
        player.onerror=()=>{
            if(blob || retried){
                status.textContent="Codec unsupported. Try a server folder or MP4 (H.264).";
                return;
            }
            retried=true;
            player.src=url("preview",key,v);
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
    const reserve=save?110:viewer?165:200;
    const minimum=save?145:290;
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
            node.setSize([Math.max(node.size[0],430),Math.max(node.size[1],save?420:660)]);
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
        box.append(status,player);
        const exec=node.onExecuted;
        node.onExecuted=function(data){
            exec?.call(this,data);
            const name=data?.rv_saved?.[0];
            if(name){status.textContent=name;play("output/"+name,"",false);}
        };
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
    local.title=viewer?"Play local videos in your browser":"Only the selected clip is copied to input/RVImports";
    local.onclick=()=>{picker.value="";picker.click();};
    header.append(up,dirs,refresh,local,picker);
    box.append(header,grid,status,player);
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
        img.alt="▶";
        img.loading="lazy";
        card.append(img,el("span",label));
        grid.append(card);
        return {card,img};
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
            const r=await api.fetchApi("/rvstudio/list?"+new URLSearchParams({key}),{cache:"no-store"});
            if(!r.ok) throw Error("HTTP "+r.status);
            const data=await r.json();
            if(current!==revision)return;
            for(const f of data.folders)dirs.add(new Option(f.label,f.key));
            status.textContent=data.files.length?data.files.length+" videos":key?"Empty folder · choose another or Local folder…":"Choose input or output above";
            for(const f of data.files){
                const {card,img}=cardFor(f.label);
                img.src=url("thumb",f.key,f.v);
                if(selected?.value===f.label){highlight(card);play(f.key,f.v,false);}
                card.onclick=()=>{
                    highlight(card);
                    if(!viewer) select(key,f.label);
                    status.textContent=f.label;
                    play(f.key,f.v,true);
                };
            }
        }catch(e){
            if(current===revision)status.textContent="Folder unavailable ("+e.message+"). Try ↑ or Local folder…";
        }
    }
    function change(key){select(key,"");load();}
    up.onclick=()=>change(String(folder.value||"").split("/").slice(0,-1).join("/"));
    dirs.onchange=()=>change(dirs.value);
    refresh.onclick=load;

    picker.onchange=async()=>{
        const files=Array.from(picker.files).filter(f=>/\.(mp4|m4v|mov|mkv|avi|webm|mpg|mpeg|ts)$/i.test(f.name));
        reset();
        const current=revision;
        grid.replaceChildren();
        dirs.replaceChildren(new Option("Local · "+(files[0]?.webkitRelativePath.split("/")[0]||"folder"),""));
        up.disabled=false;
        if(selected)select("input","");
        status.textContent=files.length+(viewer?" local videos":" local videos · click to import one clip");
        const thumbs=[];
        for(const file of files){
            const blob=URL.createObjectURL(file);
            blobs.push(blob);
            const {card,img}=cardFor(file.name);
            thumbs.push([blob,img]);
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
                    const r=await api.fetchApi("/rvstudio/import?"+new URLSearchParams({name:file.name}),{
                        method:"POST",body:file,headers:{"X-RV-Import":"1"},signal:ctl.signal
                    });
                    if(!r.ok)throw Error("HTTP "+r.status);
                    const data=await r.json();
                    if(current!==revision || ctl.signal.aborted)return;
                    select(data.folder,data.selected);
                    status.textContent="Ready · "+data.selected;
                    if(player.error)play(data.folder+"/"+data.selected,"",true);
                }catch(e){
                    if(!ctl.signal.aborted)status.textContent="Import failed: "+e.message;
                }
            };
        }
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
    };
    const cb=folder.callback;
    folder.callback=function(...args){cb?.apply(this,args);if(selected)selected.value="";queueMicrotask(load);};
    const onSelect=selected?.callback;
    if(selected)selected.callback=function(...args){onSelect?.apply(this,args);queueMicrotask(load);};
    const reload=()=>{resize();load();};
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
        if(!["RVLoad","RVViewer","RVSave"].includes(type))return;
        if(instances.has(node)){
            if(reload)instances.get(node).reload();
            return;
        }
        if(node.widgets?.some(w=>w.name==="rv_panel"))return;
        try{
            const panel=mount(node,type);
            if(panel)instances.set(node,panel);
        }catch(error){console.error("[RV Studio 1.2]",type,error);}
    }
    app.registerExtension({
        name:"RVStudio.Gallery120",
        nodeCreated(node){attach(node);},
        loadedGraphNode(node){queueMicrotask(()=>attach(node,true));},
        afterConfigureGraph(){for(const node of app.graph?._nodes||[])attach(node,true);},
        setup(){for(const node of app.graph?._nodes||[])attach(node);}
    });
    console.info("[RV Studio 1.2] Gallery extension loaded");
}
