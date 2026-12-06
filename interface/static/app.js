const pages=['Overview','Dataset Explorer','Perception Studio','Modality Ablation','Domain Shift Analysis','Model Adaptation','Experiment Results','Failure Case Explorer','Live Demonstration','System & Reproducibility','Sensor Service Monitor','Perception Pipeline','Model Comparison'];
let data=null, page=location.hash==='#comparison'?12:2, drive='dusk_clear_0', frame='', points=[], meta=null, angle=.7, tilt=.68, scale=3.5, pointSize=1, controller=null, radar=[], outputs=null, selected=-1, showGT=true, showPred=true, showROI=false, showRadar=true, colour="height";
const $=s=>document.querySelector(s), app=$('#app');
const card=(title,body,extra='')=>`<section class="card ${extra}"><div class="cardhead"><h2>${title}</h2></div>${body}</section>`;
const pending=(text='Experiment pending — verified results not yet available.')=>`<div class="pending"><strong>Awaiting verified artifacts</strong>${text}</div>`;
const row=(a,b,cls='')=>`<div class="row"><span>${a}</span><strong class="${cls}">${b}</strong></div>`;
const stat=(n,l,s)=>`<div class="card stat"><div class="eyebrow">${l}</div><div class="value">${n}</div><small>${s}</small></div>`;
function layout(body,desc){app.innerHTML=`<div class="layout"><aside class="side"><div class="brand"><span aria-hidden="true">◈</span> DSERT Adapt</div><div class="sub">3D perception research</div><div class="navlabel">Workspace</div><nav class="nav">${[['Explore',[0,1,2,10]],['Research',[3,4,5,6,7,12]],['Reference',[11,8,9]]].map(([group,ids])=>`<div class="nav-group"><div class="nav-group-label">${group}</div>${ids.map(i=>`<button data-page="${i}" class="${i===page?'active':''}" ${i===page?'aria-current="page"':''}><span class="nav-icon" aria-hidden="true">${['◫','▦','◎','◉','↗','◇','▥','⌕','▶','⚙','◈','↳','⇄'][i]}</span>${pages[i]}</button>`).join('')}</div>`).join('')}</nav><div class="sidefoot"><span class="dot"></span> Read-only workspace</div></aside><main class="main"><header class="top"><strong>DSERT-RoLL <span style="color:#587788">/</span> CMHT</strong><span><span class="dot"></span>Local research workspace &nbsp; <span class="badge">CPU only</span></span></header><div class="content"><div class="intro"><div><h1>${pages[page]}</h1><p>${desc}</p></div><span class="badge ok">● &nbsp; READ-ONLY</span></div>${body}</div></main></div>`; document.querySelectorAll('[data-page]').forEach(b=>b.onclick=()=>{page=+b.dataset.page; render()});}
function overview(){let c=data.contract,m=data.manifest;layout(`<div class="grid stats">${stat(c.source.frames,'Source pilot frames','22 sequences · 6 weather categories')}${stat(c.target.frames.toLocaleString(),'Eligible target frames','4 CMHT drives')}${stat(c.target.excluded,'Documented exclusions','Missing thermal input')}${stat('121,712,405','Detector parameters','Original DSERT-RoLL')}</div><div class="grid columns">${card('Research workflow',`<p>Measure cross-dataset degradation and evaluate whether selective or parameter-efficient adaptation recovers performance on held-out drives.</p><div class="flow"><span>Dataset</span><b>→</b><span>Preprocessing</span><b>→</b><span>Multimodal perception</span><b>→</b><span>3D detection</span><b>→</b><span>Adaptation</span><b>→</b><span>Evaluation</span></div><div class="note">Released-label comparison only. Equivalent annotation completeness and support to 70 m remain unverified. Transfer loss cannot be attributed to a single sensor or condition.</div>`)}${card('Research milestones',`<div class="rows">${row('Source and target label audits','Verified','status done')}${row('Detector & geometry smoke checks','Verified','status done')}${row('Sealed scoring contract','Approved · v1','status done')}${row('Bulk acquisition','See active research records','status')}${row('Frozen evaluation','Pending','status')}${row('A3 / A4 adaptation','Pending','status')}${row('Comparative evaluation','Pending','status')}</div>`)}</div><div style="margin-top:14px" class="grid split">${card('Source domain','<p>Five-sensor DSERT-RoLL pilot spanning clear, fog, rain and snow. The original model fuses camera features with range-sensor proposals.</p>')}${card('Target domain','<p>CMHT has four dusk / night drives, no event camera and a different sensor geometry. Radar is retained only for dusk in the approved target policy.</p>')}</div>`,'A research workspace for multimodal 3D perception and domain adaptation.');}
function controls(){let fs=data.drives[drive]||[]; if(!fs.includes(frame)) frame=fs[0]||'';return `<div class="controls"><label>Dataset</label><select disabled><option>CMHT · verified geometry sample</option></select><label>Drive</label><select id="drive">${Object.keys(data.drives).map(d=>`<option ${d===drive?'selected':''}>${d}</option>`).join('')}</select><label>Original frame</label><select id="frame">${fs.map(f=>`<option ${f===frame?'selected':''}>${f}</option>`).join('')}</select><button id="prev">← Previous</button><button id="next">Next →</button><span class="badge">${fs.length} locally verified samples</span></div>`}
function setControls(){ $('#drive').onchange=e=>{drive=e.target.value;frame='';render()}; $('#frame').onchange=e=>{frame=e.target.value;loadFrame()}; $('#prev').onclick=()=>step(-1);$('#next').onclick=()=>step(1)}
function step(n){let f=data.drives[drive]||[];if(!f.length)return;let i=f.indexOf(frame); frame=f[Math.max(0,Math.min(f.length-1,i+n))];$('#frame').value=frame;loadFrame()}
function asset(sensor){return `/api/asset?drive=${encodeURIComponent(drive)}&frame=${encodeURIComponent(frame)}&sensor=${sensor}`}
function sensor(title,key){return `<div class="card sensor"><div class="cardhead"><h3>${title}</h3><span class="badge" id="${key}-status">Loading</span></div><div id="${key}-panel" class="empty">Loading sensor…</div></div>`}
let bulkSelection=null, bulkRequest=null;
let updateSealedInspection=()=>{};
function sealedBrowser(){
  layout('<div class="controls" id="sealed-controls">Loading sealed catalog…</div><div class="workstation"><div>'+viewer()+'</div><aside class="work-side"><div id="sealed-status" role="status"></div><details open><summary>Annotations and calibration</summary><div id="sealed-annotations"></div></details>'+sensor('RGB','rgb')+sensor('Thermal','thermal')+'<details class="card"><summary>Event voxel</summary><label>Temporal bin <select id="event-bin"><option>0</option><option>1</option><option>2</option><option>3</option><option>4</option></select></label><p id="event-state"></p><canvas id="event-canvas" hidden></canvas></details><details class="card" open><summary>Spatial inspection</summary><div id="spatial"></div><div id="boxes"></div></details></aside></div>', 'Browse source sequences and target drives from completed acquisition receipts.');
  const toolbar=$('#sealed-controls');
  fetch('/api/sealed-catalog').then(r=>{if(!r.ok)throw Error();return r.json()}).then(entries=>{
    if(!toolbar.isConnected)return;
    toolbar.innerHTML='<label>Dataset <select id="bd"><option value="source">DSERT-RoLL</option><option value="target">CMHT</option></select></label><label>Weather / sequence or drive <select id="bs"></select></label><label>Original frame <select id="bf"></select></label><label>Find ID <input id="bfind" type="search" size="7"></label><button id="bplay">Play</button><label>Display interval <select id="brate"><option value="1200">1.2 s</option><option value="600" selected>0.6 s</option><option value="300">0.3 s</option></select></label><input id="bseek" aria-label="Frame timeline" type="range" min="0" step="1"><button id="bp">Previous</button><button id="bn">Next</button><button id="bopen">Open in Studio</button><label>Recorded model <select id="recorded-model" disabled><option value="">Unavailable</option></select></label><label><input id="image-overlays" type="checkbox" checked> Camera boxes</label><button id="bsample">Geometry samples</button>';
    let d=$('#bd'),seq=$('#bs'),fr=$('#bf'), rows=[];
    let prefetched, prefetchController;
    const model=$('#recorded-model'), imageOverlay=$('#image-overlays');
    const options=(el,values)=>el.replaceChildren(...values.map(v=>new Option(v,v)));
    function sequences(){options(seq,[...new Set(entries.filter(e=>e.dataset===d.value).map(e=>e.sequence))].sort());if(bulkSelection?.dataset===d.value)seq.value=bulkSelection.sequence;frames()}
    function frames(){rows=entries.filter(e=>e.dataset===d.value&&e.sequence===seq.value).sort((a,b)=>a.frame-b.frame);options(fr,rows.map(e=>e.frame));if(bulkSelection?.sequence===seq.value&&rows.some(e=>e.frame===bulkSelection.frame))fr.value=bulkSelection.frame;load()}
    async function load(){
      bulkRequest?.abort();bulkRequest=new AbortController();const signal=bulkRequest.signal;
      $('#bseek').max=Math.max(0,rows.length-1);$('#bseek').value=Math.max(0,fr.selectedIndex);$('#sealed-annotations').replaceChildren();
      const record=rows.find(r=>r.frame===fr.value),status=$('#sealed-status');
      points=new Float32Array();radar=[];outputs=null;meta=null;selected=-1;draw();
      $('#boxes').replaceChildren();$('#spatial').replaceChildren();
      model.replaceChildren(new Option('Unavailable',''));model.disabled=true;
      $('#event-canvas').hidden=true;$('#event-state').textContent='Checking local event availability';
      updateSealedInspection=()=>{};
      for(const key of ['rgb','thermal']){const old=$('#'+key+'-panel');(old.closest('.camera-layer')||old).outerHTML='<div id="'+key+'-panel" class="empty">Unavailable</div>';$('#'+key+'-status').textContent='Unavailable'}
      if(!record){status.textContent='No sealed frames';return}
      bulkSelection=record;status.textContent='Validating frame '+record.frame+' · '+rows.length+' sealed frame IDs in this sequence';
      const endpoint=key=>'/api/sealed-sensor?'+new URLSearchParams({dataset:record.dataset,sequence:record.sequence,frame:record.frame,sensor:key});
      const frameUrl=endpoint('lidar');
      async function readCloud(url, abortSignal){
        const response=await fetch(url,{signal:abortSignal});
        if(!response.ok)throw Error('LiDAR validation failed');
        return response.arrayBuffer();
      }
      let annotations=[],calibration={},modelRequest,eventRequest;
      const scoped=()=>!signal.aborted&&toolbar.isConnected;
      updateSealedInspection=()=>{
        if(!scoped())return;
        spatialPlot($('#spatial'),annotations,outputs,selected,i=>{selected=i;renderBoxes();draw();updateSealedInspection()});
        for(const [sensor,camera] of [['rgb','RGB_L'],['thermal','Thermal_L']]){
          const image=$('#'+sensor+'-panel');
          if(image?.tagName!=='IMG')continue;
          image.parentElement.querySelector('svg')?.remove();
          if(imageOverlay.checked)projectScene(image.parentElement,image,calibration[camera],
            showGT?annotations:[],showPred?outputs?.predictions||[]:[],selected,true);
        }
      };
      imageOverlay.onchange=updateSealedInspection;
      function requestEvent(){
        eventRequest?.abort();
        $('#event-canvas').hidden=true;
        if(!record.sensors.includes('event')){$('#event-state').textContent=record.dataset==='target'?'Unsupported by CMHT':'Voxel artifact unavailable';return}
        eventRequest=new AbortController();
        const current=eventRequest;
        signal.addEventListener('abort',()=>current.abort(),{once:true});
        $('#event-state').textContent='Decoding sealed event voxel';
        fetch(endpoint('event')+'&bin='+$('#event-bin').value,{signal:current.signal})
          .then(r=>{if(!r.ok)throw Error();return r.arrayBuffer()}).then(buffer=>{
            if(!scoped()||current.signal.aborted)return;
            drawEvent($('#event-canvas'),new Float32Array(buffer));$('#event-canvas').hidden=false;
            $('#event-state').textContent='Preprocessed signed voxel · bin '+$('#event-bin').value+' of 0–4 · teal positive / orange negative';
          }).catch(()=>{if(scoped()&&!current.signal.aborted)$('#event-state').textContent='Event voxel unavailable or invalid'});
      }
      $('#event-bin').onchange=requestEvent;
      requestEvent();
      async function loadModel(){
        modelRequest?.abort();outputs=null;selected=-1;$('#record-status').textContent='SEALED SENSOR FRAME';renderBoxes();draw();updateSealedInspection();
        const mode=model.value;
        if(!mode)return;
        modelRequest=new AbortController();
        const current=modelRequest;
        signal.addEventListener('abort',()=>current.abort(),{once:true});
        try{
          const r=await fetch(endpoint('').replace('/api/sealed-sensor','/api/recorded-output')+'&model='+encodeURIComponent(mode),{signal:current.signal});
          if(!r.ok)throw Error();
          const payload=await r.json();
          if(!scoped()||current.signal.aborted||model.value!==mode)return;
          outputs=payload;$('#record-status').textContent='RECORDED · '+mode;
          renderBoxes();draw();updateSealedInspection();
        }catch{if(scoped()&&!current.signal.aborted)$('#record-status').textContent='RECORDING UNAVAILABLE'}
      }
      model.onchange=loadModel;
      fetch(endpoint('').replace('/api/sealed-sensor','/api/recorded-models'),{signal}).then(r=>r.json()).then(registry=>{
        if(!scoped())return;
        const modes=Object.keys(registry);
        if(!modes.length)return;
        model.replaceChildren(new Option('Ground truth only',''),...modes.map(mode=>new Option(mode,mode)));model.disabled=false;
      }).catch(()=>{});
      try{
        const buffered=prefetched?.url===frameUrl?prefetched:null;
        if(!buffered)prefetchController?.abort();
        prefetched=null;
        const cloud=await (buffered?.promise||readCloud(frameUrl,signal));
        if(!cloud)throw Error('Prefetch unavailable');
        if(signal.aborted||!toolbar.isConnected)return;
        points=new Float32Array(cloud);initCanvas();
        $('.viewport-head h2').textContent=record.sequence+' / '+record.frame;
        $('#record-status').textContent='SEALED SENSOR FRAME';
        status.textContent='LiDAR receipt verified and decoded · recorded predictions unavailable in bulk view';
        fetch(endpoint('label').replace('/api/sealed-sensor','/api/sealed-scene'),{signal}).then(r=>{if(!r.ok)throw Error();return r.json()}).then(scene=>{
          if(signal.aborted||!toolbar.isConnected)return;
          annotations=scene.annotations;calibration=scene.calibration;
          meta={yaw_corners:scene.annotations.map(a=>corners(a.box))};
          const panel=$('#sealed-annotations');
          const counts=d3.rollups(scene.annotations, rows=>rows.length, a=>a.original);
          panel.textContent=scene.annotations.length+' original annotations · '+scene.annotations.filter(a=>a.mapped==='Vehicle').length+' mapped Vehicle labels';
          const chart=d3.select(panel).append('ul');
          chart.selectAll('li').data(counts).join('li').text(([label,count])=>label+' · '+count);
          const details=document.createElement('details'),summary=document.createElement('summary'),pre=document.createElement('pre');
          summary.textContent='Camera calibration';pre.textContent=JSON.stringify(scene.calibration,null,2);details.append(summary,pre);panel.append(details);annotationPlots(panel,annotations);
          draw();updateSealedInspection();
        }).catch(()=>{if(!signal.aborted&&toolbar.isConnected)$('#sealed-annotations').textContent='Annotation or calibration validation failed'});
        if(record.sensors.includes('radar'))fetch(endpoint('radar'),{signal}).then(r=>{if(!r.ok)throw Error();return r.arrayBuffer()}).then(bytes=>{
          if(signal.aborted||!toolbar.isConnected)return;
          radar=new Float32Array(bytes);status.textContent+=' · calibrated radar decoded';draw();
        }).catch(()=>{if(!signal.aborted&&toolbar.isConnected)status.textContent+=' · radar unavailable'});
        for(const key of ['rgb','thermal'])if(record.sensors.includes(key)){
          const image=document.createElement('img');image.id=key+'-panel';image.alt=key+' frame '+record.frame;
          image.onload=()=>{if(scoped()){$('#'+key+'-status').textContent='Verified';updateSealedInspection()}};
          image.onerror=()=>{if(!signal.aborted&&toolbar.isConnected)image.replaceWith(Object.assign(document.createElement('div'),{id:key+'-panel',textContent:'Unavailable'}))};
          const container=document.createElement('div');container.className='camera-layer';container.append(image);$('#'+key+'-panel').replaceWith(container);image.src=endpoint(key);
        }
        const next=rows[fr.selectedIndex+1];
        if(next&&scoped()){
          prefetchController=new AbortController();
          const url='/api/sealed-sensor?'+new URLSearchParams({dataset:next.dataset,sequence:next.sequence,frame:next.frame,sensor:'lidar'});
          prefetched={url,promise:readCloud(url,prefetchController.signal).catch(()=>null)};
        }
      }catch(e){if(!signal.aborted&&toolbar.isConnected)status.textContent='LiDAR unavailable or verification failed'}
    }
    d.value=bulkSelection?.dataset||'source';d.onchange=sequences;seq.onchange=frames;fr.onchange=load;
    $('#bfind').onchange=e=>{const id=String(Number(e.target.value.trim()));if(rows.some(r=>r.frame===id)){fr.value=id;load()}};
    for(const [id,delta] of [['bp',-1],['bn',1]])$('#'+id).onclick=()=>{fr.selectedIndex=Math.max(0,Math.min(rows.length-1,fr.selectedIndex+delta));load()};
    $('#bseek').oninput=e=>{fr.selectedIndex=Number(e.target.value);load()};
    let timer;
    function tick(){
      if(!toolbar.isConnected)return;
      if(fr.selectedIndex>=rows.length-1){timer=null;$('#bplay').textContent='Play';return}
      if(!$('#sealed-status').textContent.startsWith('Validating'))$('#bn').click();
      timer=setTimeout(tick,Number($('#brate').value));
    }
    $('#bplay').onclick=()=>{if(timer){clearTimeout(timer);timer=null;$('#bplay').textContent='Play'}else{$('#bplay').textContent='Pause';tick()}};
    $('#bopen').onclick=()=>{page=2;openSensors()};$('#bsample').onclick=()=>{bulkSelection=null;page=2;render()};sequences();
  }).catch(()=>{toolbar.textContent='Sealed catalog unavailable'});
}
function explore(studio=false){if(!studio||bulkSelection){sealedBrowser();return;}layout(`${controls()}<div class="workstation"><div class="work-main"><p class="kaggle-scene-note"><a class="kaggle-scene-link" target="_blank" rel="noopener noreferrer" href="https://www.kaggle.com/code/playera/dsert-roll-single-frame-inference/output">Open DSERT-RoLL frame 67 on Kaggle ↗</a></p>${viewer()}<div class="timeline"><span class="badge ok">RECORDED RESULTS</span><button id="play">▶ Play</button><input id="timeline" aria-label="Original frame timeline" type="range" min="0" max="${Math.max(0,(data.drives[drive]||[]).length-1)}" value="${Math.max(0,(data.drives[drive]||[]).indexOf(frame))}"><span id="timeline-label">${frame}</span><label>Speed <select id="speed"><option value="2000">0.5×</option><option value="1000" selected>1×</option><option value="500">2×</option></select></label><button id="fullscreen">Full screen</button><span class="badge warn">LIVE INFERENCE DISABLED</span></div></div><aside class="work-side"><div class="grid sensor-grid">${sensor('RGB','rgb')}${sensor('Thermal','thermal')}</div><div class="card compact"><div class="cardhead"><h2>Bird’s-eye view</h2><span class="badge">SYNCHRONIZED</span></div><canvas id="bev" height="180"></canvas></div><details class="card compact" open><summary>Detection inspector</summary><div id="service-strip" class="service-strip"></div><div id="details" class="empty">Loading frame…</div><div id="boxes"></div></details></aside></div>`,studio?'Recorded sensor data and detector outputs. No inference is launched.':'Browse verified sample scenes.');setControls();let t=$('#timeline');t.oninput=()=>{frame=data.drives[drive][+t.value];$('#frame').value=frame;loadFrame()};let timer=null;$('#play').onclick=e=>{if(timer){clearInterval(timer);timer=null;e.target.textContent='▶ Play';return}e.target.textContent='Ⅱ Pause';timer=setInterval(()=>{if(!document.body.contains(e.target)){clearInterval(timer);return}let fs=data.drives[drive],i=fs.indexOf(frame);if(i>=fs.length-1){clearInterval(timer);timer=null;e.target.textContent='▶ Play';return}step(1)},Number($('#speed').value))};$('#fullscreen').onclick=()=>{if(!document.fullscreenElement)document.documentElement.requestFullscreen();else document.exitFullscreen()};initCanvas();loadFrame()}
function viewer(){return `<div class="viewport"><div class="viewport-head"><h2>3D PERCEPTION <span class="muted">/ ${drive} / ${frame}</span></h2><span class="badge" id="record-status">LOADING RECORD</span></div><div class="controls viewport-controls"><button id="persp" aria-pressed="true">Perspective</button><button id="topview" aria-pressed="false">BEV</button><button id="reset">Reset</button><label><input id="gt" type="checkbox" checked> GT</label><label><input id="pred" type="checkbox" checked> Predictions</label><label><input id="roi" type="checkbox"> Proposals</label><label><input id="radar" type="checkbox" checked> Radar</label><label>Color <select id="colour"><option value="height">Height</option><option value="intensity">Intensity</option></select></label><label>Size <input id="size" type="range" min="1" max="4" value="1"></label></div><div class="viewer"><canvas id="cloud" tabindex="0" aria-label="Interactive 3D sensor viewport" aria-describedby="scene-help"></canvas><span id="scene-status" class="scene-status">Coordinate grid only · no frame loaded</span><small id="scene-help">Drag or use arrow keys to orbit · scroll or use + / − to zoom</small></div><div class="legend"><span><i style="background:#5ac9dc"></i>LiDAR</span><span><i style="background:#63dda4"></i>Ground truth</span><span><i style="background:#4ed5ef"></i>Predictions</span><span><i style="background:#ecba67"></i>Proposals</span><span><i style="background:#dc75e8"></i>Radar</span></div></div>`}
async function loadFrame(){if(controller)controller.abort();controller=new AbortController();let sig=controller.signal;let base=`drive=${encodeURIComponent(drive)}&frame=${encodeURIComponent(frame)}`;outputs=null;radar=[];selected=-1;meta=null;points=[];draw();const status=$("#record-status");if(status)status.textContent="Loading record";try{let [m,p]=await Promise.all([fetch(`/api/frame?${base}`,{signal:sig}).then(r=>{if(!r.ok)throw Error();return r.json()}),fetch(`/api/points?${base}&sensor=lidar`,{signal:sig}).then(r=>{if(!r.ok)throw Error();return r.arrayBuffer()})]);meta=m;points=new Float32Array(p);let extra=[];if(m.models.includes('frozen-target'))extra.push(fetch(`/api/predictions?${base}&model=frozen-target`,{signal:sig}).then(r=>r.ok?r.json():null).then(x=>outputs=x));if(m.sensors.radar)extra.push(fetch(`/api/points?${base}&sensor=radar`,{signal:sig}).then(r=>r.ok?r.arrayBuffer():null).then(x=>{if(x)radar=new Float32Array(x)}));await Promise.all(extra);$('#record-status').textContent=outputs?'RECORDED SMOKE · FP32':'NO RECORDED OUTPUT';for(let s of ['rgb','thermal']){let panel=$(`#${s}-panel`), status=$(`#${s}-status`);if(panel){status.textContent=m.sensors[s]?'AVAILABLE':'UNAVAILABLE';panel.outerHTML=m.sensors[s]?`<img id="${s}-panel" src="${asset(s)}" alt="${s} sensor frame">`:`<div id="${s}-panel" class="empty">Unavailable</div>`}}$('#timeline').value=data.drives[drive].indexOf(frame);$('#timeline-label').textContent=frame;$('.viewport-head h2').innerHTML=`3D PERCEPTION <span class="muted">/ ${drive} / ${frame}</span>`;$('#service-strip').innerHTML=m.sensor_services.services.map(s=>`<span class="service-chip ${s.base.status}" title="${s.base.status.replaceAll('_',' ')}">${s.base.sensor.toUpperCase()}</span>`).join('');$('#details').className='';$('#details').innerHTML=`<div class="inspector-meta">Frame ${m.frame} · ${m.drive}<br>LiDAR ${m.sensors.lidar?'available':'unavailable'} · Radar ${m.sensors.radar?'available':'unavailable'} · Event suppressed<br>${outputs?'Frozen target · verified recorded smoke output':'No compatible recorded predictions'}</div>`;renderBoxes();initCanvas()}catch(e){if(e.name==='AbortError'||sig.aborted||!$('#details'))return;$('#record-status').textContent='Frame unavailable';$('#details').textContent='Frame artifact unavailable or unsupported.';for(const sensor of ['rgb','thermal']){const image=$('#'+sensor+'-panel');if(image)image.outerHTML='<div id="'+sensor+'-panel" class="empty">No frame mounted</div>';const label=$('#'+sensor+'-status');if(label)label.textContent='Unavailable'}renderBoxes();draw()}}
function renderBoxes(){let el=$('#boxes');if(!el)return;el.innerHTML=outputs?`<table class="table detection-table"><thead><tr><th>Class</th><th>Score</th><th>Range</th><th>Azimuth</th></tr></thead><tbody>${outputs.predictions.map((d,i)=>{let b=d.box;return `<tr data-det="${i}" class="${i===selected?'selected':''}"><td>${d.label===1?'Vehicle':'Class '+d.label}</td><td>${d.score.toFixed(3)}</td><td>${Math.hypot(b[0],b[1]).toFixed(1)} m</td><td>${(Math.atan2(b[1],b[0])*180/Math.PI).toFixed(1)}°</td></tr>`}).join('')}</tbody></table>${selected>=0?`<p>Center ${outputs.predictions[selected].box.slice(0,3).map(x=>x.toFixed(2)).join(', ')} m<br>Dimensions ${outputs.predictions[selected].box.slice(3,6).map(x=>x.toFixed(2)).join(' × ')} m · yaw ${outputs.predictions[selected].box[6].toFixed(2)} rad</p>`:''}`:'<p class="muted">Prediction artifact unavailable for this frame.</p>';el.querySelectorAll('[data-det]').forEach(r=>r.onclick=()=>{selected=+r.dataset.det;renderBoxes();draw();updateSealedInspection()})}
function initCanvas(){let c=$('#cloud');if(!c)return;let drag=false,last;c.onpointerdown=e=>{drag=true;last=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};c.onpointerup=c.onpointercancel=()=>drag=false;c.onpointermove=e=>{if(!drag)return;angle+=(e.clientX-last[0])*.008;tilt=Math.max(.1,Math.min(1.55,tilt+(e.clientY-last[1])*.008));last=[e.clientX,e.clientY];draw()};c.onwheel=e=>{e.preventDefault();scale=Math.max(.5,Math.min(12,scale*(e.deltaY>0?.9:1.1)));draw()};function setView(overhead){tilt=overhead?1.55:.68;$('#persp').setAttribute('aria-pressed',String(!overhead));$('#topview').setAttribute('aria-pressed',String(overhead));draw()}
c.onkeydown=e=>{switch(e.key){case 'ArrowLeft':angle-=.12;break;case 'ArrowRight':angle+=.12;break;case 'ArrowUp':tilt=Math.max(.1,tilt-.1);break;case 'ArrowDown':tilt=Math.min(1.55,tilt+.1);break;case '+':case '=':scale=Math.min(12,scale*1.1);break;case '-':scale=Math.max(.5,scale*.9);break;default:return}e.preventDefault();draw()};
$('#persp').onclick=()=>setView(false);$('#topview').onclick=()=>setView(true);$('#reset').onclick=()=>{angle=.7;scale=3.5;setView(false)};$('#size').oninput=e=>{pointSize=+e.target.value;draw()};for(let [id,fn] of [['gt',v=>showGT=v],['pred',v=>showPred=v],['roi',v=>showROI=v],['radar',v=>showRadar=v]]){$('#'+id).checked=({gt:showGT,pred:showPred,roi:showROI,radar:showRadar})[id];$('#'+id).onchange=e=>{fn(e.target.checked);draw();updateSealedInspection()}}$('#colour').value=colour;$('#colour').onchange=e=>{colour=e.target.value;draw()};draw()}
function corners(b){let [x,y,z,l,w,h,a]=b,c=Math.cos(a),s=Math.sin(a);return [[1,1,1],[-1,1,1],[-1,-1,1],[1,-1,1],[1,1,-1],[-1,1,-1],[-1,-1,-1],[1,-1,-1]].map(([u,v,t])=>[x+u*l/2*c-v*w/2*s,y+u*l/2*s+v*w/2*c,z+t*h/2])}
function draw() {
  const status = $('#scene-status');
  if (status) status.hidden = points.length > 0;
  for (const [canvas, overhead] of [[$('#cloud'), false], [$('#bev'), true]]) {
    if (!canvas || !canvas.clientWidth || !canvas.clientHeight) continue;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = w * pixelRatio;
    canvas.height = h * pixelRatio;
    const ctx = canvas.getContext('2d');
    if (!ctx) continue;
    ctx.scale(pixelRatio, pixelRatio);

    const background = ctx.createRadialGradient(w * .5, h * .6, 0, w * .5, h * .6, Math.max(w,h) * .68);
    background.addColorStop(0, '#1e2939');
    background.addColorStop(1, '#0d111a');
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, w, h);

    const pitch = overhead ? Math.PI / 2 : tilt;
    const zoom = overhead ? Math.min(w,h) / 110 : scale;
    const heading = overhead ? Math.PI / 2 : angle;
    const cos = Math.cos(heading), sin = Math.sin(heading);
    const pitchSin = Math.sin(pitch), pitchCos = Math.cos(pitch);
    function project(x, y, z) {
      return [w / 2 + (x * cos - y * sin) * zoom,
        h * .62 - ((x * sin + y * cos) * pitchSin + z * pitchCos) * zoom];
    }
    function line(a, b) {
      const p = project(...a), q = project(...b);
      ctx.moveTo(...p);
      ctx.lineTo(...q);
    }

    ctx.beginPath();
    for (let m = -80; m <= 80; m += 10) {
      line([-80,m,-2.5], [80,m,-2.5]);
      line([m,-80,-2.5], [m,80,-2.5]);
    }
    ctx.strokeStyle = '#43526985';
    ctx.lineWidth = 1;
    ctx.stroke();
    const origin = [0,0,-2.5];
    for (const [tip, colour, label] of [[[12,0,-2.5],'#c5f479','+X'], [[0,12,-2.5],'#61d9f1','+Y'], [[0,0,7],'#bc9dff','+Z']]) {
      if (overhead && label === '+Z') continue;
      ctx.beginPath();
      line(origin, tip);
      ctx.strokeStyle = colour;
      ctx.stroke();
      const [x,y] = project(...tip);
      ctx.fillStyle = colour;
      ctx.font = '11px monospace';
      ctx.fillText(label, x + 4, y - 4);
    }

    for (let i=0; i<points.length; i+=4) {
      const [x,y] = project(points[i], points[i+1], points[i+2]);
      if (x<0 || x>=w || y<0 || y>=h) continue;
      const level = colour==='height' ? (points[i+2]+3)/6 : points[i+3]/255;
      const light = Math.round(43 + 37 * Math.max(0, Math.min(1, level)));
      ctx.fillStyle = `hsl(${183 + Math.round(30 * (1-light/80))} 76% ${light}%)`;
      ctx.fillRect(x,y,pointSize,pointSize);
    }
    if (showRadar) {
      ctx.fillStyle = '#da72e8';
      for (let i=0; i<radar.length; i+=4) {
        const [x,y] = project(radar[i],radar[i+1],radar[i+2]);
        ctx.fillRect(x,y,2,2);
      }
    }

    const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
    function boxes(boxes, color, highlight = false) {
      ctx.strokeStyle = color;
      for (const [i, box] of boxes.entries()) {
        ctx.lineWidth = highlight && i===selected ? 3 : 1.35;
        ctx.beginPath();
        for (const [a,b] of edges) line(box[a],box[b]);
        ctx.stroke();
      }
    }
    if (showGT) boxes(meta?.yaw_corners || [], '#6be4a4');
    if (showROI && outputs) boxes(outputs.proposals.map(d=>corners(d.box)), '#e7ad55');
    if (showPred && outputs) boxes(outputs.predictions.map(d=>corners(d.box)), '#51d9ed', true);
  }
}

window.addEventListener('resize', draw);
function ablation(){layout('<div class="note">Model input policy is independent of display toggles. See Sensor Service Monitor for frame-specific artifact status.</div>', 'Compare approved source and target modality policies.')}
function domain(){let drives=data.manifest.drives;layout(`<div class="grid columns">${card('Eligible frames by CMHT drive',Object.entries(drives).map(([k,v])=>`<div class="row"><span>${k}</span><strong>${v.eligible.toLocaleString()}</strong></div><div class="bar"><i style="width:${v.eligible/3377*100}%"></i></div>`).join(''))}${card('Vehicle annotation audit',row('Source Vehicle labels','519')+row('Source in-region Vehicles','504')+row('Target Vehicle labels','18,162')+row('Target in-region Vehicles','6,648')+row('Target frames with empty eligible GT','4,335'))}</div><div class="grid split" style="margin-top:14px">${card('Sensor and environment shift','<p>DSERT uses Livox LiDAR and five modalities across six weather categories. CMHT uses a 32-channel Velodyne, RGB and narrower-field thermal cameras; event is absent.</p><p>Dusk is clear and the night drives are rainy, so lighting and weather are confounded.</p>')}${card('Interpretation limits','<p>The sealed region is ±35° and 70 m in native LiDAR coordinates. Released annotation completeness and equivalent support remain unverified. These descriptive differences do not identify the cause of transfer loss.</p>')}</div>`,'Compare verified population and annotation audits, not inferred causal effects.');}
function adaptation(){layout(`<div class="grid split">${card('A3 · Selective fine-tuning',`<div class="eyebrow">PROPOSED CONFIGURATION</div><div class="stat"><div class="value">73,728</div><small>expected trainable parameters · ${(73728/121712405*100).toFixed(3)}%</small></div><p>Update the three approved weight matrices; freeze the remaining detector parameters.</p>`)}${card('A4 · LoRA adaptation',`<div class="eyebrow">PROPOSED CONFIGURATION</div><div class="stat"><div class="value">3,072</div><small>expected trainable parameters · ${(3072/121712405*100).toFixed(4)}%</small></div><p>Rank 4, alpha 4 factors on the same three matrices. Original pretrained weights remain frozen.</p>`)}</div><div class="grid columns" style="margin-top:14px">${card('Matched training recipe',row('Optimizer','AdamW')+row('Learning rate','0.0001 · constant')+row('Optimizer updates','256')+row('Gradient accumulation','4 × batch one')+row('Precision','FP32')+row('Fold','Leave one drive out'))}${card('Training progress',pending('No verified training logs or adapted checkpoints are connected.'))}</div>`,'Proposed methods and expected counts are not training results.');}
function results(){
  layout(`<div class="note">These are individual-frame smoke checks. Counts describe model outputs and do not measure accuracy or average precision.</div><div id="run-summary" role="status">Loading run records…</div><div class="grid split" style="margin-top:14px">${card('Frozen evaluation',pending('Dataset-wide AP and degradation records are not available in this handoff.'))}${card('Adaptation',pending('Verified held-out adaptation results are not available in this handoff.'))}</div>`, 'Review recorded source and target smoke runs.');
  fetch('/api/run-summaries').then(response=>{
    if(!response.ok) throw new Error('Run records unavailable');
    return response.json();
  }).then(records=>{
    const host=$('#run-summary');
    if(!host)return;
    const labels={S5:'All five sensors',SE:'Event suppressed',SER:'Event and radar suppressed'};
    const table=(rows)=>`<div class="table-scroll"><table class="table"><thead><tr><th>Run</th><th>Detections</th><th>Proposals</th><th>Forward time</th><th>Peak allocated</th></tr></thead><tbody>${rows.map(([label,r])=>`<tr><td><strong>${label}</strong></td><td>${r.count}</td><td>${r.proposal_count}</td><td>${r.elapsed_seconds.toFixed(3)} s</td><td>${(r.peak_allocated_bytes/1048576).toFixed(0)} MiB</td></tr>`).join('')}</tbody></table></div>`;
    host.innerHTML=`<div class="grid split">${card('Source · frame 67',table(Object.entries(records.source).map(([mode,r])=>[mode+' · '+labels[mode],r]))+'<p>Same DSERT-RoLL frame across S5, SE and SER. Recorded in FP32 on an RTX 3080.</p>')}${card('CMHT · four smoke runs',table(Object.entries(records.target).map(([drive,r])=>[drive.replaceAll('_',' '),r]))+'<p>One sampled frame per drive. Event was suppressed for all drives and radar for the three night drives.</p>')}</div>`;
  }).catch(()=>{const host=$('#run-summary');if(host)host.textContent='Run records could not be loaded.'});
}
function failure(){layout(card('Paired qualitative cases',pending('The predefined qualitative selection and paired verified predictions are not yet connected. No cases have been selected by this interface.')),'Compare the same original frame across models when the approved case set exists.');}
function demo(){layout(`<div class="grid columns">${card('Recorded results',`<p>Verified CMHT geometry samples and genuine sensor imagery are available for inspection. Saved prediction overlays are not yet connected.</p><button id="open-studio">Open Perception Studio →</button>`)}${card('Live inference',`<span class="badge warn">DISABLED</span><p>GPU inference requires separate approval, a verified checkpoint and fold, the approved modality policy, and an exclusive execution gate. This interface does not launch the detector.</p>` )}</div><div style="margin-top:14px">${card('Presentation comparison',pending('Paired baseline and adapted outputs are not yet connected.'))}</div>`,'Recorded artifacts and live inference are separate execution modes.');$('#open-studio').onclick=()=>{page=2;render()}}
function system(){let c=data.contract;layout(`<div class="grid split">${card('Scientific identity',row('Scoring contract','Approved · v'+c.version)+row('Pinned detector revision',`<span class="mono">${c.evaluation.detector_commit}</span>`)+row('Checkpoint SHA-256',`<span class="mono">${c.checkpoint_sha256}</span>`)+row('Source manifest SHA-256',`<span class="mono">${c.source.manifest_sha256}</span>`))}${card('Evaluation policy',row('Vehicle IoU','0.50')+row('Region','±35° / 70 m · inclusive')+row('Primary orientation','Released yaw')+row('Bootstrap','1,000 paired draws')+row('Aggregate','Equal-drive mean')+row('Difficulty','Level 1 output'))}</div><div class="note">${c.scope}</div>${card('Local artifact availability',row('CMHT sample root',data.sample_root_available?'Available':'Not configured')+row('Detector inference','Disabled')+row('Backend','Python standard library · localhost only')+row('Geometry convention','Native LiDAR: +x forward, +y left, +z up'))}`,'Pinned contract, artifact identity and reproducibility constraints.');}

function sensorMonitor(){layout(`${controls()}<div class="note">Service capabilities describe the application adapter; sensor file presence, approved model policy, verification and display visibility are separate. No live sensor health is measured.</div><div id="monitor">Loading…</div>`,'Inspect the versioned application-facing sensor contract for the selected recorded frame.');setControls();async function update(){try{let r=await fetch(`/api/frame?drive=${encodeURIComponent(drive)}&frame=${encodeURIComponent(frame)}`);if(!r.ok)throw Error();let m=await r.json();$('#monitor').innerHTML=card('Sensor service contract · v'+m.sensor_services.version,`<table class="table monitor-table"><thead><tr><th>Sensor</th><th>Release support</th><th>Local file</th><th>Model policy</th><th>Verification</th><th>Capabilities</th><th>Coordinate / format</th></tr></thead><tbody>${m.sensor_services.services.map(s=>`<tr><td><strong>${s.base.sensor.toUpperCase()}</strong></td><td>${s.base.physical_support.replaceAll('_',' ')}</td><td>${s.base.local_file}</td><td>${s.base.model_input_policy}</td><td>${s.base.verification.replaceAll('_',' ')}</td><td>${Object.entries(s.capabilities).filter(([k,v])=>v).map(([k])=>k.replaceAll('_',' ')).join(', ')||'None recorded'}</td><td>${s.optional.coordinate_frame||'Not recorded'} / ${s.optional.format||'Unavailable'}</td></tr>`).join('')}</tbody></table><p>Timestamp and calibration references: not exposed by this adapter. A missing value is not a fabricated zero. “Not recorded” verification is distinct from a failed hash.</p>`)}catch(e){$('#monitor').textContent='Sensor service metadata unavailable.'}};$('#drive').onchange=e=>{drive=e.target.value;frame='';sensorMonitor()};$('#frame').onchange=e=>{frame=e.target.value;update()};$('#prev').onclick=()=>{let fs=data.drives[drive];frame=fs[Math.max(0,fs.indexOf(frame)-1)];$('#frame').value=frame;update()};$('#next').onclick=()=>{let fs=data.drives[drive];frame=fs[Math.min(fs.length-1,fs.indexOf(frame)+1)];$('#frame').value=frame;update()};update()}
function pipeline(){layout('<div class="note">Conceptual architecture. Links indicate data flow and carry no measured weights.</div>', 'Inspect where approved sensor suppression acts in the detector.')}
function comparison(){mountSourceComparison(app,()=>{page=2;render()})}
function coverageChart(){
  const panel=document.createElement('section');
  panel.className='card';
  panel.innerHTML='<h2>Sealed frame coverage</h2><p>Catalogued frame IDs by source weather or target drive. Select a bar to browse its scenes.</p>';
  $('.content').append(panel);
  fetch('/api/sealed-catalog').then(response=>response.json()).then(entries=>{
    if(!panel.isConnected)return;
    const select=document.createElement('select');
    select.setAttribute('aria-label','Source coverage grouping');
    select.append(new Option('Source weather','weather'),new Option('Source sequences','sequence'));
    panel.append(select);
    const plot=document.createElement('div');panel.append(plot);
    function chart(){
    plot.replaceChildren();
    const groups=d3.groups(entries,e=>e.dataset==='source'&&select.value==='weather'?e.sequence.split('/')[0]:e.sequence);
    for(const drive of Object.keys(data.manifest?.drives||{}))if(!groups.some(g=>g[0]===drive))groups.push([drive,[]]);
    const scale=d3.scaleLinear().domain([0,d3.max(groups,g=>g[1].length)]).range([0,550]);
    const svg=d3.select(plot).append('svg').attr('viewBox','0 0 980 '+(groups.length*32)).attr('aria-label','Catalogued frames by weather or drive');
    const rows=svg.selectAll('g').data(groups).join('g').attr('transform',(_,i)=>'translate(0,'+(i*32)+')')
      .attr('role','button').attr('tabindex',0).attr('aria-label',([name,frames])=>name+', '+frames.length+' frames');
    function open(event,[,frames]){if(event.type==='keydown'&&!['Enter',' '].includes(event.key))return;event.preventDefault();if(!frames.length)return;bulkSelection=frames[0];page=1;render()}
    rows.on('click',open).on('keydown',open).style('cursor','pointer');
    rows.append('rect').attr('width',820).attr('height',28).attr('fill','transparent');
    rows.append('text').attr('x',4).attr('y',18).text(([name])=>name.replaceAll('_',' '));
    rows.append('rect').attr('x',290).attr('y',4).attr('height',20).attr('fill','#0f766e').attr('width',g=>Math.max(2,scale(g[1].length)));
    rows.append('text').attr('x',g=>298+scale(g[1].length)).attr('y',18).text(([name,frames])=>frames.length+(data.manifest?.drives?.[name]?' / '+data.manifest.drives[name].eligible+' eligible':''));
    }
    select.onchange=chart;chart();
  }).catch(()=>{panel.append('Coverage records unavailable')});
}
let runChoice = 'S5', kaggle67=null;
// Explicit, memory-only display. Never send the rows to the server or browser storage.
function readScene67(text){
  const d=JSON.parse(text), r=d.run;
  const triple=a=>Array.isArray(a)&&a.length===3;
  if(d.dataset!=='DSERT-RoLL'||d.frame!==67||r.frame!==67||r.detections!==3||
     !triple(r.class_ids)||!r.class_ids.every(n=>n===1)||!triple(d.boxes)||
     !d.boxes.every(b=>Array.isArray(b)&&b.length===7&&b.every(Number.isFinite)&&
       b.slice(0,3).every(x=>Math.abs(x)<1000)&&b.slice(3,6).every(x=>x>.01&&x<100))||
     !triple(d.scores)||!d.scores.every(n=>Number.isFinite(n)&&n>=0&&n<=1)||
     !/^[a-f0-9]{64}$/.test(d.sha256)||r.precision!=='fp32'||r.gpu!=='Tesla T4'||
     ![r.forward_seconds,r.peak_allocated_bytes,r.peak_reserved_bytes].every(v=>Number.isFinite(v)&&v>0))
    throw Error('Invalid frame 67 record');
  return d;
}
window.addEventListener('pagehide',()=>{if(kaggle67){kaggle67=null;runChoice='S5';if($('#studio'))app.replaceChildren()}});
window.addEventListener('pageshow',e=>{if(e.persisted&&!app.childElementCount)render()});
function openSensors(){
  explore(true);
  const back=document.createElement('button');
  back.textContent='← Run studio';
  back.onclick=studioHome;
  $('.intro').lastElementChild.replaceWith(back);
}

const studioIcons={
  play:'M7 4l13 8-13 8z', pause:'M8 5v14M16 5v14',
  full:'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5',
  layers:'M2 8l10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',
  box:'M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5M12 12v10',
  time:'M21 13a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 8v5l3 2M9 1h6',
  chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3',
  arrow:'M5 19L19 5M6 5h13v13', right:'M4 12h16m-6-6 6 6-6 6'
};
const si=id=>`<svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="${studioIcons[id]}"/></svg>`;

async function studioHome(){
  controller?.abort(); bulkRequest?.abort();
  layout('<div id="studio">Reading recorded runs…</div>','');
  const root=$('#studio');
  $('.intro').innerHTML=`<h1>Perception Studio</h1><div class="st-actions"><button id="sensors">${si('layers')} Sensor viewer</button><button id="present">${si('full')} Present</button></div>`;
  $('#sensors').onclick=()=>{bulkSelection=null;openSensors()};
  const shell=$('.layout'), present=$('#present');
  function presentation(on){
    shell.classList.toggle('presenting',on);
    present.innerHTML=si('full')+(on?'Exit presentation':'Present');
    window.scrollTo(0,0);
  }
  present.onclick=()=>presentation(!shell.classList.contains('presenting'));
  shell.onkeydown=e=>{if(e.key==='Escape')presentation(false)};
  let records;
  try{
    const res=await fetch('/api/run-summaries');
    if(!res.ok)throw Error();
    records=await res.json();
  }catch{
    root.textContent='Run summaries unavailable. Start the updated interface server and reload.';
    return;
  }
  if(!root.isConnected)return;
  const runs={...records.source,...records.target};
  const names={S5:'All sensors',SE:'Event off',SER:'Event + radar off'};
  const title=k=>names[k]||k.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());
  const max=Math.max(...Object.values(runs).map(r=>r.count));
  const group=(label,items)=>`<div class="run-group">${label}</div>`+Object.entries(items).map(([k,r],i)=>`
    <button data-run="${k}" aria-pressed="false"><b>${names[k]?k:'D0'+(i+1)}</b><span>${title(k)}<i style="--amount:${100*r.count/max}%"></i></span><strong>${r.count}</strong></button>`).join('');
  root.innerHTML=`<div class="st-grid">
    <section class="st-stage">
      <div class="st-scene">
        <canvas id="traffic" role="img"></canvas>
        <div id="st-caption" aria-live="polite"></div>
        <div class="st-views"><button class="st-skip" id="run-prev" aria-label="Previous run">${si("right")}</button><button class="st-skip" id="run-next" aria-label="Next run">${si("right")}</button><button id="oblique" aria-pressed="true">3D</button><button id="aerial" aria-pressed="false">Top</button></div>
        <div class="st-tools"><button id="motion"></button><button id="bounds" aria-pressed="true">${si('box')} Boxes</button><span>Illustrative positions &amp; motion</span></div>
      </div>
      <div id="st-stats"></div><div id="det67" hidden></div>
    </section>
    <section class="st-runs"><div class="st-head"><h2>Run library</h2><span>${Object.keys(runs).length} runs</span></div>
      <button data-run="K67" id="k67" aria-pressed="false"><b>3D</b><span>Kaggle · frame 67</span><strong>↗</strong></button>
      ${group('DSERT-RoLL  /  Source',records.source)}${group('CMHT  /  Target',records.target)}
    </section>
  </div>
  <dialog id="load67"><h2>Frame 67 · private geometry</h2>
  <p>From the <a href="https://www.kaggle.com/code/playera/dsert-roll-single-frame-inference/edit" target="_blank" rel="noopener noreferrer">private notebook</a>, expand “Session-only geometry for Perception Studio” and paste the displayed row below. This tab clears the values on reload.</p>
  <textarea autocomplete="off" spellcheck="false" aria-label="Frame 67 geometry" placeholder="Paste the Kaggle scene here"></textarea><p role="alert"></p>
  <div class="st-actions"><button id="cancel67">Cancel</button><button id="show67">Show detections</button></div></dialog>
  <section class="st-record"><div class="st-head"><h2>Run details</h2><span id="st-check"></span></div><div id="st-details"></div>
  <details><summary>Runtime &amp; artifact identity</summary><div id="st-runtime"></div></details></section>
  <div class="st-links"><span>Single-frame detections do not establish accuracy or vehicle motion.</span>
  <a href="https://www.kaggle.com/code/playera/dsert-roll-single-frame-inference/output" target="_blank" rel="noopener noreferrer">Private frame 67 on Kaggle ${si('arrow')}</a>
  <button id="all-results">Experiment results ${si('right')}</button></div>`;
  $('#all-results').onclick=()=>{page=6;render();window.scrollTo(0,0)};
  const traffic=trafficScene($('#traffic'));
  const modal=$('#load67'), input=modal.querySelector('textarea');
  modal.onclose=()=>{input.value='';modal.querySelector('[role=alert]').textContent=''};
  $('#cancel67').onclick=()=>modal.close();
  $('#show67').onclick=()=>{
    try{kaggle67=readScene67(input.value)}catch{
      modal.querySelector('[role=alert]').textContent='Expected the full three-vehicle frame 67 record from Kaggle.';return;
    }
    input.value='';modal.close();choose('K67');
  };
  function choose(k){
    const real=k==='K67';
    if(real&&!kaggle67){modal.showModal();input.focus();return}
    $('#det67').hidden=!real;
    $('#det67').replaceChildren();
    $('#k67 strong').textContent=kaggle67?'3':'↗';
    $('.st-runs .st-head span').textContent=kaggle67?'8 runs':'7 runs';
    $('.st-tools span').textContent=real?'Fixed boxes · 5 m grid':'Illustrative positions & motion';
    if(real){
      const d=kaggle67;
      runs.K67={count:3,frame:67,gpu:d.run.gpu,dtype:'FP32',elapsed_seconds:d.run.forward_seconds,
        peak_allocated_bytes:d.run.peak_allocated_bytes,finite_outputs:true};
      names.K67='Kaggle';
    }
    runChoice=k;
    const r=runs[k], source=!!names[k], count=r.classes?.Vehicle??r.count;
    const event=real||k==='S5', radar=source?k!=='SER':k.startsWith('dusk');
    root.querySelectorAll('[data-run]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.run===k));
    $('#st-caption').innerHTML=`<div>${source?'DSERT-RoLL':'CMHT'} &nbsp;/&nbsp; FRAME ${r.frame??67} &nbsp;/&nbsp; ${real?'Kaggle':source?k:title(k)}</div><strong>${count}</strong> vehicle detections`;
    const metric=(icon,label,val,unit='')=>`<div><span>${si(icon)}${label}</span><strong>${val} <small>${unit}</small></strong></div>`;
    $('#st-stats').innerHTML=(real?metric('box','Best score',(100*Math.max(...kaggle67.scores)).toFixed(1),'%'):metric('layers','Proposals',r.proposal_count))+metric('time','Forward time',(r.elapsed_seconds*1000).toFixed(1),'ms')+metric('chip','Peak allocated',Math.round(r.peak_allocated_bytes/1048576),'MiB');
    $('#st-check').textContent=r.finite_outputs ? (r.finite_proposals ? '✓ Finite outputs & proposals' : '✓ Finite outputs') : 'Check numerical validity';
    const sensor=(name,on)=>`<span class="st-sensor ${on?'on':''}">${name}${on?'':' off'}</span>`;
    $('#st-details').innerHTML=`<div><small>Selected run</small><b>${source?k+' · ':''}${title(k)}</b></div><div><small>Model inputs</small><div class="st-inputs">${sensor('RGB',true)+sensor('Thermal',true)+sensor('LiDAR',true)+sensor('Radar',radar)+sensor('Event',event)}</div></div><div><small>Recorded hardware</small><b>${r.gpu.replace('NVIDIA GeForce ','')} · ${r.dtype}</b></div>`;
    $('#st-runtime').innerHTML=!r.software?'Restart the local server for software versions and artifact identity.':`PyTorch ${r.software.torch} · CUDA ${r.software.cuda} · cuDNN ${r.software.cudnn} · Peak reserved ${Math.round(r.peak_reserved_bytes/1048576)} MiB<br>Output SHA-256 <code>${r.artifact_sha256}</code>`;
    if(real){
      const d=kaggle67;
      $('#st-check').textContent='Tab memory only · camera orbit';
      $('#st-runtime').textContent='Peak reserved '+Math.round(d.run.peak_reserved_bytes/1048576)+' MiB · Kaggle prediction SHA-256 '+d.sha256;
      $('#det67').innerHTML='<div class="det-actions"><button data-focus="-1">All boxes</button>'+d.scores.map((v,i)=>'<button data-focus="'+i+'">0'+(i+1)+' · '+(v*100).toFixed(1)+'%</button>').join('')+'<button id="mesh67" aria-pressed="true">Cars</button><button id="clear67">Clear</button></div><div id="coords67"></div>';
      const focus=i=>{
        $('#det67').querySelectorAll('[data-focus]').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.focus===i));
        const b=d.boxes[i],fmt=values=>values.map(v=>v.toFixed(2)).join(' / ');
        $('#coords67').textContent=b?'XYZ (m) '+fmt(b.slice(0,3))+' · L/W/H (m) '+fmt(b.slice(3,6))+' · Yaw '+b[6].toFixed(3)+' rad':'Select a detection to isolate overlapping boxes. Car bodies are schematic.';
        traffic(count,d,i);
      };
      $('#det67').querySelectorAll('[data-focus]').forEach(b=>b.onclick=()=>focus(+b.dataset.focus));
      $('#clear67').onclick=()=>{kaggle67=null;delete runs.K67;choose('S5')};
      focus(-1);
    }else traffic(count);
  }
  root.querySelectorAll('[data-run]').forEach(b=>b.onclick=()=>choose(b.dataset.run));
  const keys=Object.keys(runs).filter(k=>k!=="K67");
  const advance=delta=>{
    const available=kaggle67?['K67',...keys]:keys;
    choose(available[(available.indexOf(runChoice)+delta+available.length)%available.length]);
  };
  $('#run-prev').onclick=()=>advance(-1);
  $('#run-next').onclick=()=>advance(1);
  choose(runChoice);
  const nav=$('.nav'), active=nav.querySelector('.active');
  if(nav.scrollWidth>nav.clientWidth)nav.scrollLeft=active.offsetLeft-nav.clientWidth/2+active.offsetWidth/2;
}

// Convert a normalized car mesh into a center-based LiDAR box. The mesh nose points
// along local -x, hence the half-turn before applying the detector's +x heading.
function boxPoint67([x,y,z,l,w,h,yaw],[u,v,t=0]){
  const a=-u*l/5.14,b=-v*w/2.38,c=Math.cos(yaw),s=Math.sin(yaw);
  return [x+c*a-s*b,y+s*a+c*b,z+h*(t/1.87-.5)];
}
function corners67(box){
  return [-2.57,2.57].flatMap(u=>[-1.19,1.19].flatMap(v=>[0,1.87].map(t=>boxPoint67(box,[u,v,t]))));
}
function trafficScene(canvas){
  const ctx=canvas.getContext('2d');
  let running=!matchMedia('(prefers-reduced-motion: reduce)').matches;
  let mesh=true, measured=null, only=-1, aerial=false, boxes=true, count=0, t=0, last=0, raf=0;
  const motion=$('#motion');
  function request(){if(!raf)raf=requestAnimationFrame(paint)}
  function toggle(){
    motion.innerHTML=si(running?'pause':'play')+(running?'Pause':measured?'Orbit':'Play');motion.disabled=!!measured&&aerial;
    last=0; request();
  }
  motion.onclick=()=>{running=!running;toggle()};
  $('#bounds').onclick=e=>{boxes=!boxes;if(measured&&!boxes&&!mesh){mesh=true;$("#mesh67").setAttribute("aria-pressed",true)}e.currentTarget.setAttribute('aria-pressed',boxes);request()};
  for(const id of ['oblique','aerial'])$('#'+id).onclick=()=>{
    aerial=id==='aerial';
    $('#oblique').setAttribute('aria-pressed',!aerial);
    $('#aerial').setAttribute('aria-pressed',aerial);toggle();
  };
  const observer=new ResizeObserver(request);
  observer.observe(canvas);
  toggle();
  function paint(now){
    raf=0;
    if(!canvas.isConnected){observer.disconnect();return}
    if(running&&!(measured&&aerial))request();
    if(last && now-last<32 && running)return;
    if(last&&running)t+=Math.min(now-last,80)/1000;
    last=now;
    const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(devicePixelRatio,2);
    if(!w||!h)return;
    if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
      canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
    }
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.clearRect(0,0,w,h);
    const cols=count<=3?1:Math.ceil(Math.sqrt(count*.92)), lanes=Math.ceil(count/cols);
    const az=aerial?0:measured ? .65+.32*Math.sin(t*.52):Math.asin(.51);
    const sin=Math.sin(az),cos=Math.cos(az),pitch=aerial?1:measured ? .69:.57,up=Math.sqrt(1-pitch*pitch);
    const cars=measured?measured.boxes.map((box,i)=>({x:box[0],y:box[1],box,i})).filter(o=>only<0||o.i===only):Array.from({length:count},(_,i)=>{
      const lane=i%lanes, col=Math.floor(i/lanes);
      const y=(lane-(lanes-1)/2)*3.9;
      const x=(col-(cols-1)/2)*6.65+(cols===1?[1.45,-1.65,1.3][lane]:lane%2*.65)+.26*Math.sin(t*1.1+i*3);
      return {x,y,i};
    });
    const X=(x,y)=>x*cos+y*sin, Y=(x,y)=>(x*sin-y*cos)*pitch*(measured?1:-1);
    if(!cars.length)return;
    const extents=measured?cars.flatMap(o=>corners67(o.box).map(([x,y,z])=>[X(x,y),Y(x,y)-z*up])):cars.flatMap(({x,y})=>[-1,1].flatMap(a=>[-1,1].map(b=>[X(x+a*2.62,y+b*1.22),Y(x+a*2.62,y+b*1.22)])));
    const xs=extents.map(p=>p[0]),ys=extents.map(p=>p[1]);
    const mid=a=>(Math.max(...a)+Math.min(...a))/2;
    const scale=Math.min((w-46)/(Math.max(...xs)-Math.min(...xs)+.65),(h-117)/(Math.max(...ys)-Math.min(...ys)+(measured?0:2*up)+.45));
    const ox=w/2-mid(xs)*scale,oy=h/2+(w<490?31:16)-(mid(ys)-(measured?0:up))*scale;
    let dx=0,dy=0,activeBox=null;
    const project=([x,y,z=0])=>[ox+X(x+dx,y+dy)*scale,oy+(Y(x+dx,y+dy)-z*up)*scale];
    const proj=p=>project(activeBox?boxPoint67(activeBox,p):p);
    function path(pts,fill,stroke,width=1){
      ctx.beginPath();
      for(const p of pts)ctx.lineTo(...proj(p));
      if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill()}
      if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke()}
    }
    const line=(a,b,c,width)=>path([a,b],null,c,width);
    const rect=(x,y,l,b,c,z=0)=>path([[x,y,z],[x+l,y,z],[x+l,y+b,z],[x,y+b,z]],c);
    const edge=lanes*1.95,range=Math.ceil((w+h)/scale);
    if(measured){
      const plane=Math.min(...cars.map(o=>o.box[2]-o.box[5]/2));
      const grid=5*Math.ceil((Math.max(...cars.flatMap(o=>[Math.abs(o.x),Math.abs(o.y)]))+range)/5);
      for(let v=-grid;v<=grid;v+=5){
        line([v,-grid,plane],[v,grid,plane],'#82bfff36');
        line([-grid,v,plane],[grid,v,plane],'#82bfff36');
      }
    }else{
    rect(-range,-edge,range*2,edge*2,'#1e385f66');
    for(let x=-range;x<range;x+=2)line([x+t*4%2,-range],[x+t*4%2,range],'#74c2ff15');
    for(let y=-range;y<=range;y+=2)line([-range,y],[range,y],'#74c2ff15');
    for(let j=0;j<=lanes;j++){
      const y=j*3.9-edge;
      if(j===0||j===lanes){
        line([-range,y],[range,y],'#65baff88',1.4);
        line([-range,y*1.045],[range,y*1.045],'#56c6fe44',2);
      }else for(let x=-range;x<range;x+=4)line([x+t*8%4,y],[x+1.9+t*8%4,y],'#b9defd66',1.6);
    }
    // Deterministic roadside light trails.
    for(let i=0;i<190;i++){
      const x=((i*37.77+t*8)%(2*range))-range,y=(edge+.32+(i*11.23)%7)*(i%2?1:-1);
      line([x,y],[x+.09+(i%8)*.085,y],i%4?'#47cfff65':'#9779ff99',1.4);
    }
    }
    for(const {x,y,i,box} of cars.sort((a,b)=>Y(a.x,a.y)-Y(b.x,b.y))){
      activeBox=box;dx=box?0:x;dy=box?0:y;
      const accent=['#54fbe0','#78cdff','#c2abff'][i%3];
      const body=['#c1eeff','#95b7ff','#dbd6ff'][i%3];
      const rim=(l,b,z)=>[[-l,-b,z],[l,-b,z],[l,b,z],[-l,b,z],[-l,-b,z]];
      if(boxes){
        path(rim(2.57,1.19,0),accent+'12',accent+'99');
        for(const [a,b] of rim(2.57,1.19,0).slice(0,4))line([a,b,0],[a,b,1.87],accent+'ab');
      }
      if(measured&&!mesh)continue;
      ctx.shadowColor='#020711';ctx.shadowBlur=12;
      rect(-2.22,-.98,4.5,1.96,'#020915ca');ctx.shadowBlur=0;
      // Body sections run nose to tail, with curved shoulders and a glass canopy.
      const profile=[[-2.3,.73,.64],[-2.07,.94,.84],[-1.06,.97,.97],[-.38,.78,1.48],[.64,.76,1.5],[1.48,.94,1.01],[2.15,.91,.94],[2.26,.78,.75]];
      const roof=(j,s)=>[profile[j][0],profile[j][1]*s,profile[j][2]];
      const belt=(j,s)=>[profile[j][0],(j===0||j===7?.76:.97)*s,.83];
      for(const s of [-1,1]){
        path([[-2.3,.76*s,.28],[-2.3,.76*s,.64],belt(1,s),belt(6,s),[2.26,.78*s,.75],[2.2,.78*s,.24]],'#5476a1','#9dc6ed',.7);
        for(const a of [-1.46,1.45]){
          const wheel=(r,c)=>path(Array.from({length:18},(_,n)=>[a+r*Math.cos(n*.349),s*.99,.38+r*Math.sin(n*.349)]),c);
          wheel(.42,'#050c1d');wheel(.254,'#839dbb');wheel(.16,'#17273e');
        }
        for(let j=1;j<6;j++)path([belt(j,s),roof(j,s),roof(j+1,s),belt(j+1,s)],j>=2&&j<=4?'#102945':body,body,.7);
        line([-.89,s*.99,.44],[.89,s*.99,.44],body,1);
      }
      path([[-2.3,-.73,.64],[-2.3,.73,.64],[-2.3,.73,.25],[-2.3,-.73,.25]],'#476587');
      for(let j=0;j<7;j++){
        const fill=['#e4f5ff',body,'#163455',body,'#213b59',body,'#8fb7dc'][j];
        path([roof(j,-1),roof(j,1),roof(j+1,1),roof(j+1,-1)],fill,'#c2e4fc',.65);
      }
      rect(-.24,-.61,.78,1.22,'#254464',1.515);
      for(const s of [-1,1]){
        line([-2.27,.68*s,.69],[-2.14,.33*s,.78],'#ffffff',2.3);
        line([2.23,.74*s,.84],[2.23,.26*s,.84],'#ff748e',2);
        line([-1.88,.62*s,.88],[-1.14,.51*s,.97],'#f1ffff',1);
        if(measured)continue;
        const beam=ctx.createLinearGradient(...proj([-2.2,0]),...proj([-4,0]));
        beam.addColorStop(0,'#8ceeff60');beam.addColorStop(1,'#82ecff00');
        path([[-2.3,s*.47,.62],[-2.3,s*.74,.62],[-4,s*1.14,0],[-4,s*.2,0]],beam);
      }
      if(boxes){
        path(rim(2.57,1.19,1.87),null,accent,1.35);
        if(!measured&&scale>19){
          const [lx,ly]=proj([2.57,-1.19,1.87]);
          ctx.fillStyle=accent;ctx.fillRect(lx-15,ly-8,30,16);
          ctx.font='bold 11px Consolas, monospace';ctx.fillStyle='#08182c';ctx.textAlign='center';
          ctx.fillText(String(i+1).padStart(2,'0'),lx,ly+4);
        }
      }
    }
    // Draw measured edges above all meshes. Only the ID tags can move to avoid collisions.
    if(measured&&boxes){
      const labels=[];
      for(const {box,i} of cars){
        activeBox=box;
        const color=['#54fbe0','#78cdff','#c2abff'][i];
        const rim=z=>[[-2.57,-1.19,z],[2.57,-1.19,z],[2.57,1.19,z],[-2.57,1.19,z],[-2.57,-1.19,z]];
        for(const z of [0,1.87])path(rim(z),null,color,1.4);
        for(const [u,v] of rim(0).slice(0,4))line([u,v,0],[u,v,1.87],color,1.1);
        const [x,y]=rim(1.87).map(proj).sort((a,b)=>a[1]-b[1])[0];
        let lx=Math.max(18,Math.min(w-18,x)),ly=y-14;
        while(labels.some(q=>Math.abs(q.lx-lx)<36&&Math.abs(q.ly-ly)<21))lx+=40;
        labels.push({lx,ly,x,y,color,i});
      }
      for(const {x,y,lx,ly,color,i} of labels){
        ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(lx,ly);ctx.strokeStyle=color;ctx.stroke();
        ctx.fillStyle=color;ctx.fillRect(lx-15,ly-8,30,16);
        ctx.font='bold 11px Consolas, monospace';ctx.fillStyle='#08182c';ctx.textAlign='center';
        ctx.fillText(String(i+1).padStart(2,'0'),lx,ly+4);
      }
    }
  }
  return (n,record=null,focus=-1)=>{
    if(record){
      const button=$('#mesh67');
      mesh=button.getAttribute('aria-pressed')==='true';
      button.onclick=()=>{
        mesh=!mesh;button.setAttribute('aria-pressed',mesh);
        if(!mesh){boxes=true;$('#bounds').setAttribute('aria-pressed',true)}
        last=0;request();
      };
    }
    count=n;measured=record;only=focus;
    canvas.setAttribute('aria-label',record?'Frame 67 · '+(focus<0?'three detected vehicle boxes':'vehicle box '+(focus+1))+' · fixed LiDAR coordinates':n+' vehicle detections. Car positions and motion are illustrative.');
    toggle();
  };
}

function render(){if(!data){layout(card('Backend unavailable',pending('Start the local server and reload this page.')),'The artifact service is not responding.');return}[overview,()=>explore(false),studioHome,ablation,domain,adaptation,results,failure,demo,system,sensorMonitor,pipeline,comparison][page]();if(page===4)coverageChart();if(page===6)smokeResources($('.content'));if(page===5){const panel=document.createElement("section");panel.className="card science-panel";$(".content").prepend(panel);adaptationChart(panel)};if(page===11||page===3){const panel=document.createElement('section');panel.className='card science-panel';$('.intro').after(panel);const heading=document.createElement('h2');heading.textContent=page===11?'Conceptual detector data flow':'Approved modality policy matrix';panel.append(heading);(page===11?fusionDiagram:modalityMatrix)(panel)}}
fetch('/api/overview').then(r=>r.json()).then(d=>{data=d;render()}).catch(()=>render());
