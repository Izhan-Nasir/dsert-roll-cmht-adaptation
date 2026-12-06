/* Scientific views use descriptive positions and recorded metadata only. */
const signalNames = ['LiDAR', 'Radar', 'RGB', 'Thermal', 'Event'];
const modalPolicies = [
  ['S5', 'enabled', 'enabled', 'enabled', 'enabled', 'enabled'],
  ['SE', 'enabled', 'enabled', 'enabled', 'enabled', 'suppressed'],
  ['SER', 'enabled', 'suppressed', 'enabled', 'enabled', 'suppressed'],
  ...['dusk_clear_0', 'night_rain_0', 'night_rain_1', 'night_rain_2'].map((drive, i) =>
    [drive, 'enabled', i === 0 ? 'enabled' : 'suppressed', 'enabled', 'enabled', 'unsupported'])
];

function modalityMatrix(host) {
  const table = d3.select(host).append('table').attr('class', 'table science-matrix');
  table.append('thead').append('tr').selectAll('th').data(['Configuration', ...signalNames])
    .join('th').attr('scope', 'col').text(d => d);
  const detail = d3.select(host).append('p').attr('role', 'status')
    .text('Select a cell to inspect its input policy and display capability.');
  const rows = table.append('tbody').selectAll('tr').data(modalPolicies).join('tr');
  rows.append('th').attr('scope', 'row').text(d => d[0]);
  rows.selectAll('td').data(row => row.slice(1).map((policy, i) => ({model: row[0], policy, sensor: signalNames[i]})))
    .join('td').append('button').attr('class', d => 'policy-' + d.policy)
    .attr('title', d => d.model + ' · ' + d.sensor + ' · ' + d.policy)
    .text(d => ({enabled:'● Enabled', suppressed:'◐ Suppressed', unsupported:'— Unsupported'})[d.policy])
    .on('click', (_, d) => {
      const physical = d.policy === 'unsupported' ? 'absent from the CMHT release' : 'present in the release';
      detail.text(d.model + ' · ' + d.sensor + ' is ' + physical + '. Recorded input policy: ' + d.policy +
        '. Adapter supports ' + ({LiDAR:'points',Radar:'calibrated points',RGB:'images',Thermal:'images',Event:'source voxel bins'})[d.sensor] +
        '. Local availability, digest verification and display visibility depend on the selected scene.');
    });
}

function fusionDiagram(host) {
  const nodes = [
    ['LiDAR', 0, 0, 'Range geometry enters the proposal path. Verified inputs: sealed Livox or converted CMHT point files.'],
    ['Radar', 0, 1, 'Calibrated range input reaches the proposal path before image refinement. SER and CMHT night drives suppress it.'],
    ['RGB', 0, 2, 'Camera slot 0. RGB uses released intrinsics and extrinsics.'],
    ['Thermal', 0, 3, 'Camera slot 1. Thermal uses released intrinsics and extrinsics.'],
    ['Event', 0, 4, 'Camera slot 2 on the source. SE, SER and CMHT suppress event features while preserving the slot.'],
    ['Range preprocessing', 1, 0, 'Verified conversion preserves LiDAR coordinates and transforms radar into Livox coordinates.'],
    ['Camera preprocessing', 1, 3, 'Verified rectified images and source event voxels supply the camera branches.'],
    ['Proposal generation', 2, 0, 'The recorded NPZ stores ROIs and their scores.'],
    ['Camera features', 2, 3, 'Event feature suppression is applied here. Intermediate activations are unavailable.'],
    ['ROI refinement', 3, 1, 'The detector ROI head combines proposals and camera features.'],
    ['Final detections', 4, 1, 'Recorded boxes, scores and labels come from verified NPZ outputs.'],
    ['Sealed evaluation', 4, 3, 'The scoring contract defines the authoritative AP and proposal recall.']
  ];
  const links = [[0,5],[1,5],[2,6],[3,6],[4,6],[5,7],[6,8],[7,9],[8,9],[9,10],[10,11]];
  const svg = d3.select(host).append('svg').attr('viewBox','0 0 960 310').attr('aria-label','Conceptual detector data flow');
  const x = n => 12+n[1]*190, y = n => 14+n[2]*60;
  svg.selectAll('path').data(links).join('path').attr('d', ([a,b]) => {
    const from = nodes[a], to = nodes[b], left=x(from)+168, right=x(to);
    if(from[1]===to[1]) return 'M'+(x(from)+84)+','+(y(from)+38)+'V'+y(to);
    return 'M'+left+','+(y(from)+19)+'C'+(left+12)+','+(y(from)+19)+' '+(right-12)+','+(y(to)+19)+' '+right+','+(y(to)+19);
  }).attr('fill','none').attr('stroke','#758c88').attr('stroke-width',2);
  const detail=d3.select(host).append('p').attr('role','status').text('Select a node to inspect its role.');
  const groups=svg.selectAll('g').data(nodes).join('g').attr('transform',n=>'translate('+x(n)+','+y(n)+')')
    .attr('role','button').attr('tabindex',0).attr('aria-label',n=>n[0]);
  groups.append('rect').attr('width',168).attr('height',38).attr('rx',4).attr('fill','#e0efec').attr('stroke','#79a39c');
  groups.append('text').attr('x',84).attr('y',24).attr('text-anchor','middle').text(n=>n[0]);
  function select(event,n) {
    if(event.type==='keydown'&&!['Enter',' '].includes(event.key))return;
    event.preventDefault();
    groups.select('rect').attr('fill',item=>item===n?'#a7d3ca':'#e0efec');
    detail.text(n[0]+' · '+n[3]);
  }
  groups.on('click',select).on('keydown',select);
}

function spatialPlot(host, annotations, output, selection, onSelect) {
  const items = [
    ...annotations.map(a=>({box:a.box, kind:'Ground truth', label:a.original})),
    ...(output?.proposals||[]).map(a=>({...a, kind:'Proposal', label:'Proposal'})),
    ...(output?.predictions||[]).map((a,i)=>({...a, kind:'Prediction', label:'Prediction '+(i+1), index:i}))
  ];
  host.replaceChildren();
  if(!items.length){host.textContent='No recorded object centers in this frame.';return}
  const wide = 350, high = 210;
  const x = d3.scaleLinear().domain(d3.extent([0,...items.map(d=>d.box[0])])).nice().range([42,wide-16]);
  const y = d3.scaleLinear().domain(d3.extent([-1,1,...items.map(d=>d.box[1])])).nice().range([high-35,12]);
  const svg = d3.select(host).append('svg').attr('viewBox','0 0 '+wide+' '+high).attr('aria-label','Object centers in LiDAR coordinates');
  svg.append('g').attr('transform','translate(0,'+(high-35)+')').call(d3.axisBottom(x).ticks(5));
  svg.append('g').attr('transform','translate(42,0)').call(d3.axisLeft(y).ticks(5));
  svg.append('text').attr('x',wide-66).attr('y',high-2).text('X (m)');
  svg.append('text').attr('x',5).attr('y',12).text('Y (m)');
  const colors={'Ground truth':'#16a34a',Proposal:'#d97706',Prediction:'#0f766e'};
  const marks=svg.selectAll('g.object').data(items).join('g').attr('class','object')
    .attr('transform',d=>'translate('+x(d.box[0])+','+y(d.box[1])+')');
  marks.append('path').attr('d',d=>d3.symbol().type(({ 'Ground truth':d3.symbolCircle, Proposal:d3.symbolTriangle, Prediction:d3.symbolDiamond })[d.kind]).size(d.index!==undefined&&d.index===selection?145:60)())
    .attr('fill',d=>colors[d.kind]).attr('stroke','#fff');
  marks.append('line').attr('x2',d=>9*Math.cos(d.box[6])).attr('y2',d=>-9*Math.sin(d.box[6])).attr('stroke',d=>colors[d.kind]);
  marks.append('title').text(d=>d.label+' · '+Math.hypot(...d.box.slice(0,2)).toFixed(2)+' m · '+(Math.atan2(d.box[1],d.box[0])*180/Math.PI).toFixed(2)+'° azimuth · '+d.box[6].toFixed(3)+' rad yaw');
  marks.filter(d=>d.index!==undefined).attr('tabindex',0).attr('role','button').attr('aria-label',d=>d.label)
    .on('click',(_,d)=>onSelect(d.index)).on('keydown',(e,d)=>{if(e.key==='Enter')onSelect(d.index)});
}

function drawEvent(canvas, data) {
  canvas.width=576;canvas.height=352;
  const context=canvas.getContext('2d'), pixels=context.createImageData(canvas.width,canvas.height);
  for(let n=0;n<data.length;n++){
    const strength=Math.min(1,Math.abs(data[n])/3);
    pixels.data.set(data[n]>=0?[20+40*strength,24+197*strength,28+155*strength,255]:[20+223*strength,24+88*strength,28+32*strength,255],n*4);
  }
  context.putImageData(pixels,0,0);
}
function projectScene(host, image, calibration, annotations, detections, selected, showLabels) {
  host.querySelector('svg')?.remove();
  if(!image.complete||!image.naturalWidth||!calibration)return;
  const [width,height]=calibration.shape||[image.naturalWidth,image.naturalHeight];
  const transform=calibration.lidar_to_camera, k=calibration.intrinsic;
  const svg=d3.select(host).append('svg').attr('viewBox','0 0 '+width+' '+height)
    .attr('aria-label','Calibrated object overlays');
  const edges=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  function project(point) {
    const [x,y,z]=transform.slice(0,3).map(row=>row[0]*point[0]+row[1]*point[1]+row[2]*point[2]+row[3]);
    return z>0.1?[k[0][0]*x/z+k[0][2],k[1][1]*y/z+k[1][2]]:null;
  }
  function box(record,color,label) {
    const projected=corners(record.box).map(project);
    svg.append('path').attr('d',edges.flatMap(([a,b])=>projected[a]&&projected[b]?['M'+projected[a]+'L'+projected[b]]:[]).join(''))
      .attr('stroke',color).attr('stroke-width',2).attr('vector-effect','non-scaling-stroke').attr('fill','none');
    if(showLabels&&label&&projected[0])svg.append('text').attr('x',projected[0][0]).attr('y',projected[0][1]-4)
      .attr('font-size',width/55).attr('fill',color).attr('stroke','#202020').attr('stroke-width',width/1200)
      .attr('paint-order','stroke').text(label);
  }
  annotations.forEach(record=>box(record,'#63dda4'));
  detections.forEach((record,index)=>box(record,index===selected?'#fff':'#4ed5ef',record.score.toFixed(2)));
}
function annotationPlots(host, annotations) {
  const vehicles=annotations.filter(a=>a.mapped==='Vehicle');
  const section=d3.select(host).append('details').attr('class','annotation-plots');
  section.append('summary').text('Selected-frame distributions');
  const metrics=[
    ['Original classes',annotations.map(a=>a.original)],
    ['Vehicle range (m)',vehicles.map(a=>Math.hypot(a.box[0],a.box[1]))],
    ['Vehicle azimuth (°)',vehicles.map(a=>Math.atan2(a.box[1],a.box[0])*180/Math.PI)],
    ['Vehicle length (m)',vehicles.map(a=>a.box[3])],
    ['Vehicle width (m)',vehicles.map(a=>a.box[4])],
    ['Vehicle height (m)',vehicles.map(a=>a.box[5])]
  ];
  for(const [label,values] of metrics){
    section.append('h3').text(label);
    if(!values.length){section.append('p').text('No matching labels in this frame');continue}
    const categorical=typeof values[0]==='string';
    const bins=categorical?d3.rollups(values,a=>a.length,a=>a).map(([name,count])=>({name,count})):
      d3.bin().thresholds(7)(values).map(b=>({name:b.x0.toFixed(1)+'–'+b.x1.toFixed(1),count:b.length}));
    const svg=section.append('svg').attr('viewBox','0 0 320 '+(bins.length*22)).attr('aria-label',label+', selected frame');
    const scale=d3.scaleLinear().domain([0,d3.max(bins,d=>d.count)]).range([0,172]);
    const rows=svg.selectAll('g').data(bins).join('g').attr('transform',(_,i)=>'translate(0,'+(i*22)+')');
    rows.append('text').attr('x',3).attr('y',15).text(d=>d.name);
    rows.append('rect').attr('x',110).attr('y',3).attr('height',15).attr('fill','#0f766e').attr('width',d=>scale(d.count));
    rows.append('text').attr('x',d=>118+scale(d.count)).attr('y',15).text(d=>d.count);
  }
}
function adaptationChart(host) {
  const recipes=[{name:'Original detector',weights:121712405},{name:'A3 trainable',weights:73728},{name:'A4 trainable',weights:3072}];
  const svg=d3.select(host).append('svg').attr('viewBox','0 0 820 180').attr('aria-label','Detector and proposed adaptation parameter counts');
  const x=d3.scaleLog().domain([1000,200000000]).range([155,730]);
  svg.append('g').attr('transform','translate(0,155)').call(d3.axisBottom(x).ticks(5,'~s'));
  const rows=svg.selectAll('g.recipe').data(recipes).join('g').attr('class','recipe').attr('transform',(_,i)=>'translate(0,'+(26+i*48)+')');
  rows.append('text').attr('x',8).attr('y',4).text(d=>d.name);
  rows.append('line').attr('x1',155).attr('x2',d=>x(d.weights)).attr('stroke','#6daaa1').attr('stroke-width',3);
  rows.append('circle').attr('cx',d=>x(d.weights)).attr('r',6).attr('fill','#0f766e');
  rows.append('title').text(d=>d.weights.toLocaleString()+' parameters');
  rows.append('text').attr('x',d=>x(d.weights)+12).attr('y',4).text(d=>d.weights.toLocaleString());
  d3.select(host).append('p').text('Logarithmic count axis. A3 updates three full matrices. A4 freezes them and learns rank-4 factors on the same matrices. Recipe counts are expected, pending trained-checkpoint verification.');
}
async function smokeResources(host) {
  const panel=document.createElement('section');
  panel.className='card science-panel';
  panel.innerHTML='<h2>Recorded source smoke resource measurements</h2><p>Original frame 67. Single recorded forwards.</p>';
  host.append(panel);
  try {
    const response=await fetch('/api/smoke-resources');
    if(!response.ok)throw Error();
    const rows=await response.json();
    if(!rows.length)throw Error();
    const table=d3.select(panel).append('table').attr('class','table');
    table.append('thead').append('tr').selectAll('th').data(['Model','Elapsed (s)','Peak allocated (MiB)','Peak reserved (MiB)']).join('th').text(x=>x);
    table.append('tbody').selectAll('tr').data(rows).join('tr').selectAll('td')
      .data(row=>[row.model,row.elapsed_seconds.toFixed(3),(row.peak_allocated_bytes/1048576).toFixed(1),(row.peak_reserved_bytes/1048576).toFixed(1)])
      .join('td').text(x=>x);
    d3.select(panel).append('a').attr('href','/api/smoke-resources.csv').attr('download','source-smoke-resources.csv').text('Download verified resource CSV');
  }catch{panel.append('Verified smoke resource records unavailable.')}
}
