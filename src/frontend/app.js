
let chartDist = null;
let chartWeapon = null;
let chartScatter = null;
let chartBox = null;
let chartSensitivity = null;
let datasetLoaded = false;
let renderTimeout = null;
let allRows = [];
const paramLabels = {
  avg_damage: 'Dano Médio',
  player_level: 'Nível do Jogador',
  luck: 'Sorte',
  dungeon_time_min: 'Tempo na Dungeon'
};
const weaponDisplay = { sword: 'Espada', axe: 'Machado', bow: 'Arco', staff: 'Cajado', dagger: 'Adaga', mace: 'Maça' };

function switchTab(name){
  document.querySelectorAll('.tabs button').forEach(b=>b.classList.toggle('active', b.dataset.tab===name));
  document.querySelectorAll('.tab-pane').forEach(p=>p.classList.toggle('active', p.id===`tab-${name}`));
}

document.addEventListener('DOMContentLoaded', ()=>{
  document.querySelectorAll('.tabs button').forEach(b=>b.addEventListener('click', ()=>switchTab(b.dataset.tab)));
  document.getElementById('btn-predict').addEventListener('click', prever);
  document.getElementById('btn-load').addEventListener('click', loadDataset);
  document.getElementById('btn-dark-mode').addEventListener('click', toggleDarkMode);
  document.getElementById('btn-sensitivity').addEventListener('click', generateSensitivityChart);
  document.getElementById('table-search').addEventListener('input', filterTable);
  loadDarkModePreference();
});

function colorFromValue(pct){

  if(pct < 50){

    const ratio = pct / 50;
    const r = 255;
    const g = Math.round(165 * ratio);
    const b = 0;
    return `rgb(${r},${g},${b})`;
  } else {

    const ratio = (pct - 50) / 50;
    const r = Math.round(255 * (1 - ratio));
    const g = 255;
    const b = 0;
    return `rgb(${r},${g},${b})`;
  }
}

async function prever(){
  const payload = {features:{
    player_level: parseFloat(document.getElementById('player_level').value),
    avg_damage: parseFloat(document.getElementById('avg_damage').value),
    dungeon_time_min: parseFloat(document.getElementById('dungeon_time_min').value),
    luck: parseFloat(document.getElementById('luck').value),
    weapon_type: document.getElementById('weapon_type').value
  }};
  const resultEl = document.getElementById('result');
  resultEl.innerHTML = '<div style="color:var(--muted)">Chamando API...</div>';
  let predictedValue = null;
  
  try{
    const resp = await fetch('http://127.0.0.1:5000/predict', {
      method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)
    });
    const ct = resp.headers.get('content-type') || '';
    if (ct.includes('application/json')){
      const data = await resp.json();
      if(resp.ok){
        predictedValue = data.predicted_drop_chance_pct;
        const bgColor = colorFromValue(predictedValue);
        resultEl.classList.add('result-animated');
        resultEl.innerHTML = `<div class="result-number pulse" style="color:${bgColor}">${predictedValue.toFixed(1)}</div><div class="result-sub">Chance de loot raro</div><div class="model-breakdown"><pre>${JSON.stringify(data.per_model_predictions,null,2)}</pre></div>`;
      } else {
        resultEl.textContent = 'Erro: ' + JSON.stringify(data);
      }
    } else {
  
      const text = await resp.text();
      const snippet = text.replace(/\s+/g,' ').slice(0,400);
      predictedValue = mockPrediction(payload.features);
      const bgColor = colorFromValue(predictedValue);
      resultEl.classList.add('result-animated');
      resultEl.innerHTML = `<div class="result-number pulse" style="color:${bgColor}">${predictedValue.toFixed(1)}</div><div class="result-sub">Previsão (dados fictícios)</div><div class="model-breakdown"><pre>${JSON.stringify(mockModels(), null, 2)}</pre></div>`;
    }
  }catch(e){
    
    predictedValue = mockPrediction(payload.features);
    const bgColor = colorFromValue(predictedValue);
    resultEl.classList.add('result-animated');
    resultEl.innerHTML = `<div class="result-number pulse" style="color:${bgColor}">${predictedValue.toFixed(1)}</div><div class="result-sub">Previsão (dados fictícios)</div><div class="model-breakdown"><pre>${JSON.stringify(mockModels(), null, 2)}</pre></div>`;
  }
}

function mockPrediction(features){

  const base = features.player_level * 0.3 + features.avg_damage * 0.15 + features.dungeon_time_min * 0.08 + features.luck * 45;
  const weaponMod = {'sword':1.0,'axe':1.05,'bow':0.95,'staff':1.1,'dagger':0.9,'mace':1.02}[features.weapon_type] || 1.0;
  return Math.round(Math.min(100, Math.max(0, base * weaponMod + Math.random()*10)));
}

function mockModels(){
  return { 'rf (mock)': 45.2, 'gbr (mock)': 46.8 };
}

async function loadDataset(){
  const url = 'dataset_synthetic.csv';
  const container = document.getElementById('table-container');
  container.innerHTML = 'Carregando...';
  try{
    const txt = await fetch(url).then(r=>r.text());
    const lines = txt.split(/\r?\n/).filter(l=>l.trim().length);
    if(lines.length<2) { container.innerText = 'CSV vazio ou inválido'; return; }
    const headers = lines[0].split(',').map(s=>s.trim());
    const rows = lines.slice(1).map(l=>{
      const cols = l.split(',');
      const obj = {};
      headers.forEach((h,i)=>{ obj[h]=cols[i]; });
      return obj;
    });


    const maxPreview = 100;
    const table = document.createElement('table');
    const thead = document.createElement('thead');
    const thr = document.createElement('tr');
    headers.forEach(h=>{ const th=document.createElement('th'); th.textContent = h; thr.appendChild(th); });
    thead.appendChild(thr); table.appendChild(thead);
    const tbody = document.createElement('tbody');
    for(let i=0;i<Math.min(maxPreview,rows.length);i++){
      const tr=document.createElement('tr');
      headers.forEach(h=>{ const td=document.createElement('td'); td.textContent = rows[i][h]; tr.appendChild(td); });
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    container.innerHTML = '';
    container.appendChild(table);

  
    const dropVals = rows.map(r=>parseFloat(r.drop_chance_pct)).filter(v=>!isNaN(v));

    const binCount = 10;
    const bins = new Array(binCount).fill(0);
    dropVals.forEach(v=>{
      const clamped = Math.max(0, Math.min(100, v));
      const idx = Math.min(binCount-1, Math.floor(clamped / (100/binCount)));
      bins[idx]++;
    });
    const binLabels = [];
    for(let i=0;i<binCount;i++){ const start=i*(100/binCount); const end=(i+1)*(100/binCount); binLabels.push(`${start.toFixed(0)}-${end.toFixed(0)}`); }

    const weaponCounts = {};
    rows.forEach(r=>{ const w=r.weapon_type; if(!w) return; weaponCounts[w]=(weaponCounts[w]||0)+1; });

   
    const weaponSelect = document.getElementById('weapon-filter');
    weaponSelect.innerHTML = '';
    Object.keys(weaponCounts).sort().forEach(w=>{
      const opt = document.createElement('option'); opt.value = w; opt.textContent = `${weaponDisplay[w] || w} (${weaponCounts[w]})`; opt.selected = true; weaponSelect.appendChild(opt);
    });
    

    if(!datasetLoaded){
      document.getElementById('select-all-weapons').addEventListener('click', (e)=>{
        e.preventDefault(); Array.from(weaponSelect.options).forEach(o=>o.selected=true); scheduleRenderCharts();
      });
      document.getElementById('apply-filters').addEventListener('click', (e)=>{ e.preventDefault(); scheduleRenderCharts(); });
      document.getElementById('color-by-weapon').addEventListener('change', ()=>scheduleRenderCharts());
      datasetLoaded = true;
    }


    scheduleRenderCharts();

    function colorFor(key){

      let h=0; for(let i=0;i<key.length;i++){ h = (h*31 + key.charCodeAt(i)) % 360; }
      return `hsl(${h},70%,50%)`;
    }

    function renderCharts(){
      const selected = Array.from(weaponSelect.selectedOptions).map(o=>o.value);
      const colorByWeapon = document.getElementById('color-by-weapon').checked;

      const filteredRows = rows.filter(r=> selected.includes(r.weapon_type) );

    
      const dropValsF = filteredRows.map(r=>parseFloat(r.drop_chance_pct)).filter(v=>!isNaN(v));
      const binsF = new Array(binCount).fill(0);
      dropValsF.forEach(v=>{ const clamped = Math.max(0, Math.min(100, v)); const idx = Math.min(binCount-1, Math.floor(clamped / (100/binCount))); binsF[idx]++; });
      const elD = document.getElementById('chart-distribution');
      if(elD){
        try{
          const ctxD = elD.getContext('2d');
          if(chartDist) chartDist.destroy();
          chartDist = new Chart(ctxD, { type:'bar', data:{labels:binLabels, datasets:[{label:'Contagem',data:binsF,backgroundColor:'#2b7cff'}]}, options:{responsive:true,maintainAspectRatio:false} });
        }catch(err){ console.error('chartDist error', err); }
      }


      const wCountsF = {};
      filteredRows.forEach(r=>{ const w=r.weapon_type; if(!w) return; wCountsF[w]=(wCountsF[w]||0)+1; });
      const elW = document.getElementById('chart-weapon');
      if(elW){
        try{
          const ctxW = elW.getContext('2d');
          if(chartWeapon) chartWeapon.destroy();
          chartWeapon = new Chart(ctxW, { type:'bar', data:{labels:Object.keys(wCountsF).map(k=>weaponDisplay[k]||k), datasets:[{label:'Contagem', data:Object.values(wCountsF), backgroundColor:'#37b67a'}]}, options:{responsive:true,maintainAspectRatio:false} });
        }catch(err){ console.error('chartWeapon error', err); }
      }

      const elS = document.getElementById('chart-scatter');
      if(elS){
        try{
          const ctxS = elS.getContext('2d');
          if(chartScatter) chartScatter.destroy();
          if(colorByWeapon){
        const byW = {};
        filteredRows.forEach(r=>{ const w=r.weapon_type; const x=parseFloat(r.avg_damage); const y=parseFloat(r.drop_chance_pct); if(isNaN(x)||isNaN(y)) return; (byW[w]=byW[w]||[]).push({x,y}); });
          const datasets = Object.keys(byW).map(w=>({ label: (weaponDisplay[w] || w), data:byW[w], backgroundColor: colorFor(w), pointRadius:4 }));
          chartScatter = new Chart(ctxS, { type:'scatter', data:{datasets}, options:{responsive:true,maintainAspectRatio:false, scales:{ x:{ title:{display:true,text:'Dano médio'} }, y:{ title:{display:true,text:'Chance de drop (%)'} } } } });
      } else {
        const scatterData = filteredRows.map(r=>({x: parseFloat(r.avg_damage), y: parseFloat(r.drop_chance_pct)})).filter(p=>!isNaN(p.x) && !isNaN(p.y));
          chartScatter = new Chart(ctxS, { type:'scatter', data:{datasets:[{label:'Dano médio vs Chance de drop (%)', data:scatterData, backgroundColor:'#ff7a59'}]}, options:{responsive:true,maintainAspectRatio:false, scales:{ x:{ title:{display:true,text:'Dano médio'} }, y:{ title:{display:true,text:'Chance de drop (%)'} } } } });
      }
        }catch(err){ console.error('chartScatter error', err); }
      }

      
      const weaponBucketsF = {};
      filteredRows.forEach(r=>{ const w=r.weapon_type; const v=parseFloat(r.drop_chance_pct); if(!w || isNaN(v)) return; (weaponBucketsF[w]=weaponBucketsF[w]||[]).push(v); });
      const boxLabelsF = Object.keys(weaponBucketsF);
      const boxDataF = boxLabelsF.map(k=>weaponBucketsF[k]);
      const elB = document.getElementById('chart-boxplot');
      if(elB){
        try{
          const ctxB = elB.getContext('2d');
          if(chartBox) chartBox.destroy();
          chartBox = new Chart(ctxB, { type:'boxplot', data:{ labels: boxLabelsF, datasets:[{ label:'Chance de drop por arma', data: boxDataF, backgroundColor:'#8c6cff' }] }, options:{responsive:true,maintainAspectRatio:false, plugins:{legend:{display:false}}} });
        }catch(err){ console.error('chartBox error', err); }
      }
    }

    function scheduleRenderCharts(delay=150){
      if(renderTimeout) clearTimeout(renderTimeout);
      renderTimeout = setTimeout(()=>{ renderCharts(); renderTimeout = null; }, delay);
    }

    
    allRows = rows;
    
    
    renderWeaponStats(rows);
    
  }catch(e){
    container.innerText = 'Erro ao carregar CSV: ' + e;
  }
}

function toggleDarkMode(){
  document.body.classList.toggle('dark-mode');
  localStorage.setItem('darkMode', document.body.classList.contains('dark-mode'));
  const btn = document.getElementById('btn-dark-mode');
  btn.textContent = document.body.classList.contains('dark-mode') ? '☀️ Modo Claro' : '🌙 Modo Escuro';
}

function loadDarkModePreference(){
  const isDark = localStorage.getItem('darkMode') === 'true';
  if(isDark){
    document.body.classList.add('dark-mode');
    document.getElementById('btn-dark-mode').textContent = '☀️ Modo Claro';
  }
}

async function generateSensitivityChart(){
  const param = document.getElementById('sensitivity-param').value;
  const paramRanges = {
    avg_damage: [50, 500, 50],
    player_level: [1, 100, 10],
    luck: [0, 1, 0.1],
    dungeon_time_min: [5, 120, 10]
  };
  const [minVal, maxVal, step] = paramRanges[param];
  
  const baseFeatures = {
    player_level: parseFloat(document.getElementById('player_level').value),
    avg_damage: parseFloat(document.getElementById('avg_damage').value),
    dungeon_time_min: parseFloat(document.getElementById('dungeon_time_min').value),
    luck: parseFloat(document.getElementById('luck').value),
    weapon_type: document.getElementById('weapon_type').value
  };
  
  const points = [];
  for(let val = minVal; val <= maxVal; val += step){
    const features = {...baseFeatures, [param]: val};
    const pred = mockPrediction(features);
    points.push({x: parseFloat(val.toFixed(2)), y: pred});
  }
  
  const elS = document.getElementById('chart-sensitivity');
  if(elS){
    try{
      const ctxS = elS.getContext('2d');
      if(chartSensitivity) chartSensitivity.destroy();
      chartSensitivity = new Chart(ctxS, {
        type: 'line',
        data: {
          datasets: [{
            label: `Previsão vs ${paramLabels[param] || param}`,
            data: points,
            borderColor: '#2b7cff',
            backgroundColor: 'rgba(43,124,255,0.1)',
            borderWidth: 2,
            pointRadius: 4,
            tension: 0.3
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: { title: { display: true, text: (paramLabels[param] || param) } },
            y: { title: { display: true, text: 'Chance de drop (%)' } }
          }
        }
      });
    }catch(err){ console.error('chartSensitivity error', err); }
  }
}

function filterTable(){
  const searchVal = document.getElementById('table-search').value.toLowerCase();
  const rows = document.querySelectorAll('#table-container table tbody tr');
  rows.forEach(row => {
    const text = row.innerText.toLowerCase();
    row.style.display = text.includes(searchVal) ? '' : 'none';
  });
}

function calculateStats(rows, weaponType){
  const dropChances = rows
    .filter(r => r.weapon_type === weaponType)
    .map(r => parseFloat(r.drop_chance_pct))
    .filter(v => !isNaN(v))
    .sort((a, b) => a - b);
  
  if(dropChances.length === 0) return null;
  
  const min = dropChances[0];
  const max = dropChances[dropChances.length - 1];
  const avg = dropChances.reduce((a, b) => a + b, 0) / dropChances.length;
  
  
  const mid = Math.floor(dropChances.length / 2);
  const median = dropChances.length % 2 !== 0 
    ? dropChances[mid] 
    : (dropChances[mid - 1] + dropChances[mid]) / 2;
  
  return { min, max, avg, median, count: dropChances.length };
}

function renderWeaponStats(rows){
  const weaponCounts = {};
  rows.forEach(r => {
    const w = r.weapon_type;
    if(!w) return;
    weaponCounts[w] = (weaponCounts[w] || 0) + 1;
  });
  
  const container = document.getElementById('stats-container');
  const table = document.createElement('table');
  const thead = document.createElement('thead');
  const thr = document.createElement('tr');
  ['Arma', 'Min (%)', 'Max (%)', 'Média (%)', 'Mediana (%)', 'Amostras'].forEach(h => {
    const th = document.createElement('th');
    th.textContent = h;
    thr.appendChild(th);
  });
  thead.appendChild(thr);
  table.appendChild(thead);
  
  const tbody = document.createElement('tbody');
    Object.keys(weaponCounts).sort().forEach(weapon => {
    const stats = calculateStats(rows, weapon);
    if(!stats) return;
    
    const tr = document.createElement('tr');
    const cells = [
      (weaponDisplay[weapon] || weapon),
      stats.min.toFixed(1),
      stats.max.toFixed(1),
      stats.avg.toFixed(1),
      stats.median.toFixed(1),
      stats.count
    ];
    
    cells.forEach((cell, idx) => {
      const td = document.createElement('td');
      if(idx > 0) td.classList.add('stat-cell-value');
      td.textContent = cell;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  
  container.innerHTML = '';
  container.appendChild(table);
}
