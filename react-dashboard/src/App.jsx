import { useEffect, useState } from 'react'
import './App.css'
import BandStackViewer from './BandStackViewer'

const API = 'http://127.0.0.1:8001'
const RUN = 'member4_run_seed_20261214_final'
const steps = [
  ['Input & preprocessing','01','TIFF validation and train-fitted normalization','Dataset'],
  ['Model inference','02','GeoConceptNet spectral-spatial classification','Model'],
  ['Feature analysis','03','Spectral, spatial and fusion representations','Features'],
  ['Concept discovery','04','Clustering, CAV/TCAV and prototypes','Concepts'],
  ['Explainability','05','Grad-CAM, Integrated Gradients, LIME and SHAP','XAI'],
  ['Counterfactuals','06','Targeted changes and prediction comparison','Counterfactual'],
  ['Geographic reliability','07','Calibration, uncertainty and component assessment','Geography'],
  ['Evidence & reporting','08','Run metadata, metrics and reproducibility artifacts','Evidence'],
]
const moduleNotes = {
  'Feature analysis': ['Feature extraction module is implemented in the repository.', 'Live tensor shapes are returned by POST /predict for an uploaded TIFF.', 'Batch feature extraction artifacts are not launched from this dashboard yet.'],
  'Concept discovery': ['Clustering implementations: GMM, HDBSCAN and K-Means.', 'CAV/TCAV and prototype selection modules are present.', 'A live run requires a compatible extracted-feature artifact and matching provenance.'],
  'Explainability': ['Grad-CAM, Integrated Gradients, LIME and SHAP modules are present.', 'Faithfulness, stability and spectral-ablation evaluation modules are present.', 'No live explanation endpoint is currently exposed by the API.'],
  'Counterfactuals': ['Counterfactual generation is not currently exposed as a live API operation.', 'Do not interpret a conceptual UI panel as a generated counterfactual.', 'A valid result must include a modified input, a second prediction and a change-distance measure.'],
  'Geographic reliability': ['Recorded geographic, calibration and uncertainty endpoints are available.', 'Values shown below are loaded from the registered run when present.', 'Current split is spatially separated at sample level, not a source-scene-independent holdout.'],
  'Evidence & reporting': ['Run, metrics and artifact metadata are retrieved from the evidence API.', 'The dashboard does not label unverified provenance as verified.', 'Full test suite previously reported 134 passed and 12 failed; focused API tests: 7 passed.'],
}
function Status({ children, kind = 'muted' }) { return <span className={`status ${kind}`}>{children}</span> }
function App() {
  const [page, setPage] = useState('Workflow')
  const [backend, setBackend] = useState('Checking')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [run, setRun] = useState(null)
  const [metrics, setMetrics] = useState([])
  const [geo, setGeo] = useState([])
  const [calibration, setCalibration] = useState([])
  const [uncertainty, setUncertainty] = useState([])
  const [artifacts, setArtifacts] = useState([])
  const [evidenceGraph, setEvidenceGraph] = useState(null)
  const [file, setFile] = useState(null)
  const [prediction, setPrediction] = useState(null)
  const [predicting, setPredicting] = useState(false)
  const [predictError, setPredictError] = useState('')
  const [explainMethod, setExplainMethod] = useState('integrated_gradients')
  const [explanation, setExplanation] = useState(null)
  const [explaining, setExplaining] = useState(false)
  const [explainError, setExplainError] = useState('')
  const [chatQuestion, setChatQuestion] = useState('')
  const [chatMessages, setChatMessages] = useState([])
  const [cfTarget, setCfTarget] = useState('')
  const [cfSteps, setCfSteps] = useState(50)
  const [cfResult, setCfResult] = useState(null)
  const [cfLoading, setCfLoading] = useState(false)
  const [cfError, setCfError] = useState('')
  useEffect(() => {
    let alive = true
    const load = async () => {
      try {
        const h = await fetch(`${API}/health`)
        if (!h.ok) throw new Error('Health endpoint failed')
        if (alive) setBackend('Online')
        const paths = [['run',`/runs/${RUN}`],['metrics',`/metrics/${RUN}`],['geo',`/geographic/${RUN}`],['cal',`/calibration/${RUN}`],['unc',`/uncertainty/${RUN}`],['ev',`/evidence/${RUN}`]]
        const values = await Promise.all(paths.map(async ([k,p]) => { const r=await fetch(API+p); if(!r.ok) return [k,null]; return [k,await r.json()] }))
        if (!alive) return
        const d=Object.fromEntries(values); setRun(d.run); setMetrics(d.metrics?.metrics||[]); setGeo(d.geo?.results||[]); setCalibration(d.cal?.results||[]); setUncertainty(d.unc?.results||[]); setArtifacts(d.ev?.artifacts||[])
      } catch(e) { if(alive){setBackend('Offline');setError(e.message)} } finally { if(alive)setLoading(false) }
    }
    load(); return ()=>{alive=false}
  },[])
  const metric = name => metrics.find(x=>x.metric_name===name)?.metric_value
  const pct = v => v == null ? '—' : `${(Number(v)*100).toFixed(2)}%`
  const cal = calibration[0], unc = uncertainty[0]
  const done = prediction ? 2 : 0
  const runPrediction = async () => {
    if(!file) return
    setPredicting(true); setPredictError(''); setPrediction(null)
    try { const fd=new FormData(); fd.append('file',file); const r=await fetch(`${API}/predict`,{method:'POST',body:fd}); const data=await r.json(); if(!r.ok) throw new Error(data.detail||'Prediction failed'); setPrediction(data); setPage('Model inference') }
    catch(e){setPredictError(e.message)} finally{setPredicting(false)}
  }
  const runExplanation = async () => {
    if (!file) { setExplainError('Upload a 13-band TIFF in Input & preprocessing first.'); return }
    setExplaining(true); setExplainError(''); setExplanation(null)
    try {
      const fd = new FormData()
      fd.append('file', file)
      fd.append('method', explainMethod)
      const response = await fetch(`${API}/explain`, { method: 'POST', body: fd })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || `Explanation request failed (${response.status})`)
      setExplanation(data)

    } catch (e) { setExplainError(e.message) }
    finally { setExplaining(false) }
  }
  const runCounterfactual = async () => {
    if (!file) { setCfError('Upload a 13-band TIFF in Input & preprocessing first.'); return }
    setCfLoading(true); setCfError(''); setCfResult(null)
    try {
      const fd = new FormData()
      fd.append('file', file)
      if (cfTarget) fd.append('target_class', cfTarget)
      fd.append('steps', String(cfSteps))
      const response = await fetch(`${API}/counterfactual`, { method: 'POST', body: fd })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || `Counterfactual request failed (${response.status})`)
      setCfResult(data)
    } catch (e) { setCfError(e.message) }
    finally { setCfLoading(false) }
  }

  const downloadResearchReport = () => {
    // Self-contained vector PDF: no external package or network request required.
    const W = 595.28, H = 841.89, M = 48
    const esc = value => String(value ?? 'Not available')
      .normalize('NFKD').replace(/[^\x20-\x7E]/g, ' ')
      .replace(/\\/g, '\\\\').replace(/\(/g, '\\(').replace(/\)/g, '\\)')
    const rgb = (r,g,b) => `${r} ${g} ${b}`
    const pages = []
    let ops = [], y = 0, pageNo = 0
    const pushPage = () => {
      if (ops.length) pages.push(ops.join('\n'))
      ops = []; pageNo++; y = 0
      ops.push(`${rgb(.035,.09,.16)} rg 0 0 ${W} ${H} re f`)
      ops.push(`${rgb(.02,.72,.72)} rg ${M} ${H-42} 34 3 re f`)
      ops.push(`BT /F2 8 Tf ${rgb(.65,.78,.88)} rg ${M+44} ${H-43} Td (GEOCONCEPT-XAI  /  RESEARCH REPORT) Tj ET`)
    }
    const text = (value, x=M, top=90, size=10, color=[.13,.2,.29], font='F1') => {
      const safe=esc(value)
      ops.push(`BT /${font} ${size} Tf ${rgb(...color)} rg 1 0 0 1 ${x} ${H-top} Tm (${safe}) Tj ET`)
    }
    const rect = (x,top,w,h,fill=[1,1,1],stroke=null) => {
      const y0=H-top-h
      ops.push(`${rgb(...fill)} rg ${x} ${y0} ${w} ${h} re f`)
      if(stroke) ops.push(`${rgb(...stroke)} RG 0.7 w ${x} ${y0} ${w} ${h} re S`)
    }
    const line = (x1,top,x2,color=[.78,.84,.89]) =>
      ops.push(`${rgb(...color)} RG .6 w ${x1} ${H-top} m ${x2} ${H-top} l S`)
    const wrap = (value,max=88) => {
      const words = String(value ?? 'Not available').replace(/\s+/g, ' ').split(' ')
      const out=[]; let row=''
      for(const word of words){ if((row+' '+word).trim().length>max && row){out.push(row);row=word}else row=(row+' '+word).trim() }
      if(row)out.push(row); return out
    }
    const paragraph = (value, opts={}) => {
      const size=opts.size||9, max=opts.max||94, color=opts.color||[.72,.8,.87], indent=opts.indent||0
      for(const row of wrap(value,max)){ if(y>H-88) newPage(); text(row,M+indent,y,size,color); y+=size+6 }
    }
    const newPage = () => { pushPage(); y=82 }
    const section = title => {
      if(y>H-130)newPage()
      y+=10; text(title.toUpperCase(),M,y,10,[.05,.78,.78],'F2'); y+=19
      line(M,y,W-M,[.13,.3,.4]); y+=17
    }
    const kv = (label,value) => {
      if(y>H-105)newPage()
      text(label,M,y,8,[.53,.67,.78],'F2')
      paragraph(value==null?'Not available':String(value),{size:9,max:62,color:[.9,.94,.97],indent:175})
      y+=3
    }
    const metricCard = (label,value,x,top,w=116) => {
      rect(x,top,w,57,[.075,.15,.23],[.15,.29,.38])
      text(label,x+10,top+18,7,[.55,.72,.82],'F2')
      text(value,x+10,top+42,15,[.35,.91,.88],'F2')
    }
    const sectionTitle = 'GeoConcept-XAI'
    pushPage()
    // Cover
    y=154
    text('RESEARCH & EVALUATION',M,y,9,[.13,.86,.83],'F2'); y+=45
    text('Spectral-Spatial',M,y,28,[.96,.98,1],'F2'); y+=36
    text('Explainable Intelligence',M,y,25,[.96,.98,1],'F2'); y+=56
    paragraph('A consolidated technical report of recorded model evaluation, multispectral explainability outputs, geographic component diagnostics and evidence provenance.',{size:11,max:72,color:[.73,.82,.89]})
    y+=34
    rect(M,y,W-2*M,132,[.07,.15,.23],[.16,.34,.43])
    text('EXPERIMENT IDENTIFICATION',M+18,y+26,8,[.16,.85,.82],'F2')
    text(`Run  ${run?.run_id || RUN}`,M+18,y+52,10,[.95,.97,.99],'F2')
    text(`Dataset  ${run?.dataset_name || 'EuroSAT Multispectral'}`,M+18,y+75,9,[.75,.85,.92])
    text(`Model  ${run?.model_name || 'Recorded baseline model'}`,M+18,y+96,9,[.75,.85,.92])
    text(`Generated  ${new Date().toLocaleString()}`,M+18,y+116,8,[.57,.72,.82])
    y+=174
    text('REPORT CONTENTS',M,y,9,[.12,.84,.82],'F2'); y+=23
    ;['01  Executive summary and study scope','02  Dataset, model and evaluation protocol','03  Classification performance','04  Calibration and predictive uncertainty','05  Geographic component assessment','06  Explainability and counterfactual evidence','07  Registered artifacts and reproducibility','08  Limitations and interpretation'].forEach(t=>{text(t,M,y,9,[.8,.87,.92]);y+=22})
    text('Research prototype | Values are reported only when returned by the project evidence/API.',M,H-48,7,[.48,.62,.72])
    // Executive summary
    newPage(); section('01  Executive summary')
    paragraph('This report consolidates the currently recorded experiment evidence exposed by the GeoConcept-XAI dashboard. It separates stored benchmark metrics from optional single-tile exploratory outputs and does not infer missing results.',{size:10,max:94,color:[.84,.9,.95]})
    y+=8
    const cards=[
      ['Test accuracy',pct(metric('accuracy'))],
      ['Macro F1',pct(metric('macro_f1'))],
      ['Balanced accuracy',pct(metric('balanced_accuracy'))],
      ['ECE',cal?.ece==null?'Not returned':Number(cal.ece).toFixed(4)]
    ]
    cards.forEach((c,i)=>metricCard(c[0],c[1],M+(i%2)*((W-2*M)/2),y+Math.floor(i/2)*72,(W-2*M-12)/2))
    y+=164
    section('Study scope and interpretation')
    paragraph('Dataset: EuroSAT Multispectral (13 Sentinel-2 bands; 10 land-cover classes). The recorded split is spatially separated at sample level. It is not a source-scene-independent split or a contiguous unseen-region holdout.',{max:96})
    paragraph('The classification metrics below describe the registered evaluation run. Geographic component results are diagnostics over connected components in the recorded test-sample grouping; they do not establish transfer to a new geographic region.',{max:96})
    paragraph('Single-tile inference, explanation and counterfactual outputs are included only when generated in the current dashboard session. These exploratory outputs must not be conflated with dataset-level validated XAI experiments.',{max:96})
    // Protocol
    section('02  Dataset, model and evaluation protocol')
    ;[
      ['Experiment run',run?.run_id||RUN],
      ['Model',run?.model_name||'Recorded baseline model'],
      ['Dataset',run?.dataset_name||'EuroSAT Multispectral'],
      ['Split designation',run?.designation||'spatially_separated_sample_level'],
      ['Backend status',backend],
      ['Evaluation sample count', cal?.sample_count ?? unc?.sample_count ?? 'Not returned'],
      ['Registered artifacts',artifacts.length],
      ['Input specification','13-band multispectral TIFF; 64 x 64 pixels; train-fitted per-band normalization']
    ].forEach(([a,b])=>kv(a,b))
    // Metrics
    section('03  Classification performance')
    const metricRows=[
      ['Test accuracy',pct(metric('accuracy'))],
      ['Macro F1-score',pct(metric('macro_f1'))],
      ['Balanced accuracy',pct(metric('balanced_accuracy'))],
      ['Validation macro F1-score',pct(metric('validation_macro_f1'))],
      ['Validation loss', metric('validation_loss') ?? 'Not returned'],
    ]
    metricRows.forEach(([a,b])=>kv(a,b))
    paragraph('These are recorded run-level metrics returned by the evidence API. They are not recomputed during PDF export.',{size:8,color:[.56,.69,.79]})
    // Calibration
    section('04  Calibration and predictive uncertainty')
    ;[
      ['Expected calibration error (ECE)',cal?.ece==null?'Not returned':Number(cal.ece).toFixed(5)],
      ['Brier score',cal?.brier_score==null?'Not returned':Number(cal.brier_score).toFixed(5)],
      ['Mean predictive confidence',pct(unc?.mean_confidence)],
      ['Mean predictive entropy',unc?.mean_predictive_entropy ?? 'Not returned'],
      ['Mean normalized entropy',unc?.mean_normalized_entropy??'Not returned'],
      ['Samples represented',cal?.sample_count ?? unc?.sample_count ?? 'Not returned'],
    ].forEach(([a,b])=>kv(a,b))
    paragraph('ECE and Brier score summarize calibration over the recorded evaluation samples. Entropy describes predictive distribution spread; neither metric alone demonstrates geographic generalization.',{max:96})
    // Geography
    section('05  Geographic component assessment')
    const sufficient=geo.filter(g=>g.status==='sufficient_samples').length
    const insufficient=geo.length-sufficient
    ;[
      ['Connected components',geo.length],
      ['Sufficient-sample components',sufficient],
      ['Insufficient-sample components',insufficient],
      ['Samples represented',geo.reduce((n,g)=>n+(Number(g.sample_count)||0),0)]
    ].forEach(([a,b])=>kv(a,b))
    paragraph('Component records with insufficient sample support are retained for transparency. Their per-component accuracy and macro-F1 should not be interpreted as reliable estimates.',{max:96})
    const showGeo=geo.slice(0,18)
    if(showGeo.length){
      y+=8; text('COMPONENT ID / SAMPLES / ACCURACY / MACRO F1 / STATUS',M,y,7,[.18,.83,.81],'F2'); y+=17
      showGeo.forEach(g=>{
        if(y>H-76)newPage()
        text(String(g.component_id||'component').slice(0,31),M,y,7,[.82,.89,.94])
        text(String(g.sample_count ?? '—'), M+205, y, 7, [.82,.89,.94])
        text(pct(g.accuracy),M+270,y,7,[.82,.89,.94])
        text(pct(g.macro_f1),M+355,y,7,[.82,.89,.94])
        text(String(g.status||'not returned').slice(0,19),M+430,y,6,[.95,.69,.32])
        y+=15
      })
      if(geo.length>showGeo.length)paragraph(`Showing first ${showGeo.length} of ${geo.length} component records. Full records remain available through the API/dashboard.`,{size:7})
    }
    // Explainability and live tile
    section('06  Explainability and counterfactual evidence')
    if(prediction){
      paragraph('CURRENT SESSION TILE INFERENCE',{size:8,color:[.15,.85,.82]})
      ;[['Input file',prediction.filename],['Predicted class',prediction.predicted_class],['Confidence',pct(prediction.confidence)],['Checkpoint epoch',prediction.checkpoint_epoch]].forEach(([a,b])=>kv(a,b))
    } else paragraph('No current-session tile prediction was attached at report generation time.',{size:9})
    if(explanation){
      paragraph('EXPLORATORY SINGLE-TILE EXPLANATION',{size:8,color:[.15,.85,.82]})
      ;[['Method',explanation.method||explainMethod],['Explained class',explanation.predicted_class],['Confidence',pct(explanation.confidence)],['Checkpoint epoch',explanation.checkpoint_epoch],['Attribution type',explanation.attribution_kind||'Attribution map returned']].forEach(([a,b])=>kv(a,b))
      const bands=Object.entries(explanation.band_importance||{}).filter(([,v])=>Number.isFinite(Number(v))).sort((a,b)=>Math.abs(Number(b[1]))-Math.abs(Number(a[1]))).slice(0,5)
      if(bands.length){paragraph('Largest reported band scores (absolute magnitude):',{size:8});bands.forEach(([b,v])=>kv(b,Number(v).toFixed(6)))}
      if(explanation.warning)paragraph(`Caution: ${explanation.warning}`,{size:8,color:[.96,.72,.42]})
      if(explanation.background_limitation)paragraph(explanation.background_limitation,{size:8,color:[.96,.72,.42]})
    } else paragraph('No live explanation result was attached. Grad-CAM, Integrated Gradients, LIME and SHAP results are not fabricated or inferred.',{size:9})
    if(cfResult){
      paragraph('EXPLORATORY INPUT-SPACE COUNTERFACTUAL',{size:8,color:[.15,.85,.82]})
      ;[['Original prediction',cfResult.original_prediction],['Counterfactual prediction',cfResult.counterfactual_prediction],['Target class',cfResult.target_class],['Target achieved',cfResult.target_achieved?'Yes':'No'],['Mean absolute change',cfResult.mean_absolute_change],['RMSE change',cfResult.rmse_change],['Changed fraction',pct(cfResult.changed_fraction)],['Optimization steps',cfResult.steps_run]].forEach(([a,b])=>kv(a,b))
      if(cfResult.warning)paragraph(`Caution: ${cfResult.warning}`,{size:8,color:[.96,.72,.42]})
    } else paragraph('No current-session counterfactual result was attached at report generation time.',{size:9})
    paragraph('Single-tile attributions and input-space counterfactuals are exploratory model-space analyses. They do not by themselves establish causal explanations or physically realizable satellite changes.',{max:96})
    // Evidence
    section('07  Registered artifacts and reproducibility')
    if(artifacts.length){
      artifacts.forEach((a,i)=>{
        paragraph(`${i+1}. ${a.artifact_type||a.name||'Registered artifact'}`,{size:9,color:[.9,.95,.98]})
        paragraph(a.path||a.uri||'Path not returned',{size:8,color:[.58,.73,.83],indent:12,max:100})
      })
    } else paragraph('No registered artifacts were returned by the evidence endpoint.')
    paragraph('Registration in the evidence database is metadata traceability; it does not independently verify the current file bytes or prove that all artifacts were used to produce the reported metrics.',{max:96})
    // Limitations
    section('08  Limitations and responsible interpretation')
    ;[
      'The current split is spatially separated at sample level, not source-scene-independent and not a contiguous unseen-region holdout.',
      'The checkpoint and preprocessing/split metadata provenance mismatch remains unresolved. Do not describe this checkpoint as fully provenance-verified.',
      'Geographic components marked insufficient_samples are not reliable per-component performance estimates.',
      'Single-tile predictions and explanations are exploratory smoke tests, not independent dataset-level evaluation.',
      'LIME superpixel effects are not per-band attribution. SHAP output uses a single zero-normalized reference rather than empirical background samples.',
      'Counterfactual input perturbations are bounded in normalized model-input space and are not guaranteed to correspond to physically realizable Sentinel-2 measurements.',
      'Missing or uncomputed concept clustering, CAV/TCAV, prototype and stability results are not represented as completed experiments.'
    ].forEach((v,i)=>paragraph(`${i+1}. ${v}`,{max:96}))
    y+=12
    rect(M,y,W-2*M,55,[.07,.15,.23],[.15,.34,.43])
    paragraph('OVERALL INTERPRETATION',{size:8,color:[.15,.86,.82],indent:12})
    paragraph('This report is a transparent snapshot of recorded project evidence at generation time. Claims should remain within the scope of the metrics, artifacts and exploratory outputs explicitly listed above.',{size:8,color:[.85,.91,.95],indent:12,max:96})
    // Footer and page numbering
    pages.push(ops.join('\n'))
    const pageStreams=pages.map((stream,i)=>stream+`\n${rgb(.38,.52,.62)} rg BT /F1 7 Tf 48 25 Td (GeoConcept-XAI  |  Confidential academic project report) Tj ET\n${rgb(.38,.52,.62)} rg BT /F1 7 Tf 510 25 Td (${i+1} / ${pages.length}) Tj ET`)
    const objects=[]
    const pageStart=3, font1=3+pageStreams.length*2, font2=font1+1
    objects[1]='<< /Type /Catalog /Pages 2 0 R >>'
    objects[2]=`<< /Type /Pages /Kids [${pageStreams.map((_,i)=>`${pageStart+i*2} 0 R`).join(' ')}] /Count ${pageStreams.length} >>`
    pageStreams.forEach((stream,i)=>{
      const pid=pageStart+i*2,cid=pid+1
      objects[pid]=`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${W} ${H}] /Resources << /Font << /F1 ${font1} 0 R /F2 ${font2} 0 R >> >> /Contents ${cid} 0 R >>`
      objects[cid]=`<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`
    })
    objects[font1]='<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'
    objects[font2]='<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>'
    let pdf='%PDF-1.4\n', offsets=[0]
    for(let i=1;i<objects.length;i++){offsets[i]=pdf.length;pdf+=`${i} 0 obj\n${objects[i]}\nendobj\n`}
    const xref=pdf.length;pdf+=`xref\n0 ${objects.length}\n0000000000 65535 f \n`
    for(let i=1;i<objects.length;i++)pdf+=`${String(offsets[i]).padStart(10,'0')} 00000 n \n`
    pdf+=`trailer\n<< /Size ${objects.length} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF`
    const blob=new Blob([pdf],{type:'application/pdf'}),url=URL.createObjectURL(blob),a=document.createElement('a')
    a.href=url;a.download=`GeoConcept-XAI-Research-Report-${RUN}.pdf`;document.body.appendChild(a);a.click();a.remove()
    setTimeout(()=>URL.revokeObjectURL(url),1500)
  }

  const nav = ['Workflow',...steps.map(s=>s[0])]
  const title = page==='Workflow'?'Research workflow':page
  const activeIndex = steps.findIndex(s=>s[0]===page)
  return <div className="shell">
    <aside className="side"><div className="brand"><div className="logo"><img
  src="/geoconcept-xai-logo.png"
  alt="GeoConcept-XAI"
  className="brand-logo"
/></div><div><b>GeoConcept-XAI</b><small>RESEARCH WORKBENCH</small></div></div>
      <div className="side-label">PROJECT NAVIGATION</div><nav>{nav.map((n,i)=><button key={n} className={page===n?'nav active':'nav'} onClick={()=>setPage(n)}><span className="navnum">{i===0?'⌂':String(i).padStart(2,'0')}</span>{n}</button>)}</nav>
      <div className="side-bottom"><div className="live-dot"/> API {backend}<small>EuroSAT MS · 13 bands · 10 classes</small></div>
    </aside>
    <main className="main"><header className="top"><div><div className="crumb">GEOCONCEPT-XAI <span>/</span> {title.toUpperCase()}</div><h1>{title}</h1><p>Explainable multispectral intelligence · ordered experiment workspace</p></div><div className="topright"><Status kind={backend==='Online'?'good':'warn'}>{backend==='Online'?'API CONNECTED':backend.toUpperCase()}</Status><span className="runid">RUN · {RUN}</span></div></header>
      {error&&<div className="alert">Backend connection issue: {error}. Start FastAPI on port 8000.</div>}
      <section className="progress"><div className="progress-head"><div><b>Experiment pipeline</b><small>Stages are ordered by the research architecture</small></div><span>{prediction?'2 / 8 stages demonstrated':'1 / 8 stages demonstrated'}</span></div><div className="track"><i style={{width:prediction?'25%':'12.5%'}}/></div><div className="steprail">{steps.map((s,i)=><button key={s[0]} onClick={()=>setPage(s[0])} className={page===s[0]?'railstep selected':i<done?'railstep complete':'railstep'}><em>{s[1]}</em><span>{s[0]}</span></button>)}</div></section>
      {page==='Workflow'&&<>
        <section className="hero"><div><div className="eyebrow">SYSTEM OVERVIEW</div><h2>From satellite tile to trustworthy evidence.</h2><p>A single ordered workflow for multispectral input, GeoConceptNet inference, concept analysis, explanations and geographic reliability.</p><button className="primary" onClick={()=>setPage('Input & preprocessing')}>Start at input <b>→</b></button></div><div className="hero-art"><div className="orbit o1"/><div className="orbit o2"/><div className="sat">◈</div><span>13-BAND<br/>SENTINEL-2</span></div></section>
        <div className="section-title"><div><h2>Research stages</h2><p>Open any stage to inspect implementation and available evidence.</p></div><Status kind="warn">PARTIAL END-TO-END INTEGRATION</Status></div>
        <div className="stagegrid">{steps.map((s,i)=><button key={s[0]} className="stage" onClick={()=>setPage(s[0])}><div className="stage-top"><span>{s[1]}</span><Status kind={i===1&&prediction?'good':i===0?'info':'muted'}>{i===1&&prediction?'SMOKE TEST OK':i===0?'READY':'MODULE / EVIDENCE'}</Status></div><h3>{s[0]}</h3><p>{s[2]}</p><div className="stage-foot">OPEN STAGE <b>↗</b></div></button>)}</div>
      </>}
      {page==='Input & preprocessing'&&<><div className="section-title"><div><h2>01 · Input & preprocessing</h2><p>Upload one EuroSAT multispectral TIFF (64 × 64 × 13).</p></div><Status kind="good">UPLOAD ENABLED</Status></div><div className="panel upload"><div className="uploadicon">⇧</div><h3>Select multispectral TIFF</h3><p>TIFF only · maximum 20 MB · expected 13 channels</p><input type="file" accept=".tif,.tiff,image/tiff" onChange={e=>{setFile(e.target.files?.[0]||null);setPrediction(null);setPredictError('')}}/>{file&&<div className="filetag">Selected: {file.name} · {(file.size/1024/1024).toFixed(2)} MB</div>}<button className="primary" disabled={!file||predicting} onClick={runPrediction}>{predicting?'Running inference…':'Validate & run GeoConceptNet →'}</button>{predictError&&<div className="alert">{predictError}</div>}</div><div className="info-grid"><div className="panel"><h3>Preprocessing contract</h3><p>13 ordered Sentinel-2 bands · channel-first model input · train-fitted per-band z-score statistics.</p></div><div className="panel"><h3>Dataset split</h3><p>18,796 train · 4,103 validation · 4,101 test. Sample-level spatial separation; not unseen-region holdout.</p></div></div></>}
      {page==='Model inference'&&<><div className="section-title"><div><h2>02 · GeoConceptNet inference</h2><p>Prediction and confidence from the live /predict endpoint.</p></div><Status kind={prediction?'good':'warn'}>{prediction?'SMOKE TEST RESULT':'AWAITING INPUT'}</Status></div>{prediction?<><div className="predictionhero"><div><small>PREDICTED LAND-COVER CLASS</small><h2>{prediction.predicted_class}</h2><p>{prediction.filename} · checkpoint epoch {prediction.checkpoint_epoch}</p></div><div className="confidence"><strong>{pct(prediction.confidence)}</strong><span>confidence</span></div></div><div className="panel"><h3>Class probability distribution</h3>{Object.entries(prediction.probabilities||{}).sort((a,b)=>b[1]-a[1]).map(([k,v])=><div className="probrow" key={k}><span>{k}</span><div><i style={{width:`${v*100}%`}}/></div><b>{pct(v)}</b></div>)}</div><div className="panel"><h3>Internal feature tensor shapes</h3><div className="tensorgrid">{Object.entries(prediction.feature_shapes||{}).map(([k,v])=><div key={k}><span>{k.replaceAll('_',' ')}</span><b>{v.join(' × ')}</b></div>)}</div></div><div className="alert">{prediction.warning||'Single-image inference result; not an independently validated research result.'}</div></>:<div className="panel empty"><h3>No current prediction</h3><p>Upload a TIFF in stage 01 to run the saved GeoConceptNet checkpoint.</p><button className="secondary" onClick={()=>setPage('Input & preprocessing')}>Go to input stage →</button></div>}</>}
      {page==='Feature analysis'&&<ModulePage page={page} prediction={prediction} file={file}/>}
      {page==='Concept discovery'&&<ConceptDiscoveryPage file={file} />}
      {page==='Explainability'&&<ExplainabilityPage file={file} method={explainMethod} setMethod={setExplainMethod} result={explanation} loading={explaining} error={explainError} onRun={runExplanation} />}
       {page==='Counterfactuals'&&<CounterfactualPage file={file} target={cfTarget} setTarget={setCfTarget} steps={cfSteps} setSteps={setCfSteps} result={cfResult} loading={cfLoading} error={cfError} onRun={runCounterfactual} />}
      {page==='Geographic reliability'&&<><div className="section-title"><div><h2>07 · Geographic reliability</h2><p>Recorded run-level calibration, uncertainty and component results.</p></div><Status kind="info">RECORDED RESULTS</Status></div><div className="kpis"><Kpi label="Components" value={geo.length}/><Kpi label="ECE" value={cal?.ece?.toFixed?.(4) ?? '—'}/><Kpi label="Brier score" value={cal?.brier_score?.toFixed?.(4) ?? '—'}/><Kpi label="Mean confidence" value={pct(unc?.mean_confidence)}/></div><div className="panel"><h3>Geographic assessment summary</h3><p>These results summarize connected components in the recorded test-sample grouping. They are a component-level diagnostic, not proof of performance in a new geographic region.</p><div className="kpis"><Kpi label="Sufficient-sample components" value={geo.filter(g=>g.status==='sufficient_samples').length}/><Kpi label="Insufficient-sample components" value={geo.filter(g=>g.status!=='sufficient_samples').length}/><Kpi label="Samples represented" value={geo.reduce((n,g)=>n+(Number(g.sample_count)||0),0)}/><Kpi label="Minimum-support rule" value="See run protocol"/></div><p className="muted">Components marked insufficient_samples are retained for transparency, but their per-component accuracy and macro-F1 should not be interpreted as reliable estimates. A dash means the API did not return a metric.</p></div><div className="panel"><h3>Geographic component assessment</h3>{geo.length?geo.map((g,i)=><div className="tableline" key={g.component_id||i}><b>{g.component_id}</b><span>{g.sample_count} samples</span><span>Accuracy: {pct(g.accuracy)}</span><span>Macro-F1: {pct(g.macro_f1)}</span><Status kind={g.status==='sufficient_samples'?'good':'warn'}>{g.status}</Status></div>):<p className="muted">No geographic component results returned for this run.</p>}</div><div className="info-grid"><div className="panel"><h3>Calibration</h3><p>{cal?`ECE ${cal.ece?.toFixed?.(4)} · Brier ${cal.brier_score?.toFixed?.(4)} · ${cal.sample_count} samples`:'No recorded calibration result.'}</p><p className="muted">ECE and Brier score summarize confidence calibration over the recorded evaluation samples; they do not establish geographic transfer.</p></div><div className="panel"><h3>Predictive uncertainty</h3><p>{unc?`Mean entropy ${unc.mean_predictive_entropy?.toFixed?.(4)} · normalized ${unc.mean_normalized_entropy?.toFixed?.(4)}`:'No recorded uncertainty result.'}</p><p className="muted">Entropy summarizes predictive distribution spread. It is not a substitute for ground-truth accuracy.</p></div></div><div className="alert">Evaluation limitation: the available split is spatially separated at sample level, not source-scene-independent or a contiguous unseen-region holdout. Present this tab as geographic component diagnostics plus calibration/uncertainty summaries—not as proof of generalization to unseen regions.</div></>}
      {page==='Evidence & reporting'&&<><div className="section-title"><div><h2>08 · Evidence & reporting</h2><p>Generate a PDF report from recorded run metrics, geographic reliability, calibration, uncertainty and registered artifacts.</p></div><Status kind="info">PDF REPORT READY</Status></div><div className="panel" style={{display:'flex',gap:16,alignItems:'center',justifyContent:'space-between',flexWrap:'wrap'}}><div><h3>Research report generator</h3><p className="muted">Creates a multi-page PDF using the data currently loaded from the evidence API. Unavailable explanations are clearly marked, never fabricated.</p><small className="muted">Includes provenance, test metrics, calibration, geographic components, XAI status, artifacts and limitations.</small></div><button className="primary" onClick={downloadResearchReport} disabled={backend!=='Online'}>Download research report (PDF) ↓</button></div><div className="kpis"><Kpi label="Registered artifacts" value={artifacts.length}/><Kpi label="Test accuracy" value={pct(metric('accuracy'))}/><Kpi label="Macro F1" value={pct(metric('macro_f1'))}/><Kpi label="Balanced accuracy" value={pct(metric('balanced_accuracy'))}/></div><div className="panel"><h3>Run provenance</h3><div className="tensorgrid">{[['Run ID',run?.run_id||RUN],['Model',run?.model_name||'GeoConceptNet'],['Dataset',run?.dataset_name||'EuroSAT Multispectral'],['Split',run?.designation||'Not returned'],['Artifacts',artifacts.length],['Backend',backend]].map(([k,v])=><div key={k}><span>{k}</span><b>{String(v)}</b></div>)}</div></div><div className="panel"><h3>Registered artifacts</h3>{artifacts.length?artifacts.map((a,i)=><div className="tableline" key={i}><b>{a.artifact_type||a.name||`Artifact ${i+1}`}</b><span>{a.path||a.uri||'Path not returned'}</span><Status kind="info">REGISTERED</Status></div>):<p className="muted">No artifacts returned by the evidence endpoint.</p>}</div><div className="alert">Known reproducibility caveats: split/normalization metadata hash mismatch and four tests referencing a developer-specific checkpoint path. Full test suite previously: 134 passed, 12 failed. Focused API tests: 7 passed.</div></>}
      <footer>GeoConcept-XAI · Research prototype · Results are shown only when returned by the backend.</footer>
    </main>
  </div>
}

function ExplainabilityPage({file,method,setMethod,result,loading,error,onRun}) {
  const [chatMessages, setChatMessages] = useState([]);
  const [chatQuestion, setChatQuestion] = useState('');
  const findArray = (obj, keys) => {
    for (const key of keys) if (Array.isArray(obj?.[key])) return obj[key]
    return null
  }
  const values = findArray(result, ['attributions','attribution_map','attribution','heatmap','saliency','values'])
  const flat = values ? values.flat(Infinity).map(Number).filter(Number.isFinite) : []
  const maxAbs = flat.length ? Math.max(...flat.map(Math.abs), 1e-9) : 1

  // Build a spatial 64x64 map. If the API returns band x height x width,
  // aggregate the bands rather than accidentally plotting the first 256 values.
  const spatial = (() => {
    if (!values || flat.length < 4096) return []
    if (flat.length === 4096) return flat
    if (flat.length % 4096 === 0) {
      const channels = flat.length / 4096
      return Array.from({length:4096}, (_,i) => {
        let sum = 0
        for (let c=0; c<channels; c++) sum += Number(flat[c*4096+i] || 0)
        return sum / channels
      })
    }
    return []
  })()

  const gridSize = 16
  const compactMap = (() => {
    if (spatial.length !== 4096) return []
    const out = []
    for (let gy=0; gy<gridSize; gy++) for (let gx=0; gx<gridSize; gx++) {
      let sum=0, count=0
      for (let y=gy*4; y<(gy+1)*4; y++) for (let x=gx*4; x<(gx+1)*4; x++) {
        sum += spatial[y*64+x]; count++
      }
      out.push(sum/count)
    }
    return out
  })()

  const regionRows = (() => {
    if (spatial.length !== 4096) return []
    const regions = [
      {name:'upper-left',x0:0,y0:0},
      {name:'upper-right',x0:32,y0:0},
      {name:'lower-left',x0:0,y0:32},
      {name:'lower-right',x0:32,y0:32}
    ]
    return regions.map(r => {
      let magnitude=0, signed=0, positive=0, negative=0, n=0
      for(let y=r.y0;y<r.y0+32;y++) for(let x=r.x0;x<r.x0+32;x++) {
        const v=spatial[y*64+x]
        magnitude += Math.abs(v); signed += v
        if(v>0) positive += v
        if(v<0) negative += Math.abs(v)
        n++
      }
      return {...r, magnitude:magnitude/n, signed:signed/n, positive:positive/n, negative:negative/n}
    }).sort((a,b)=>b.magnitude-a.magnitude)
  })()

  const bandDescriptions = {
    B01:'Coastal aerosol', B02:'Blue', B03:'Green', B04:'Red',
    B05:'Vegetation red-edge', B06:'Vegetation red-edge', B07:'Vegetation red-edge',
    B08:'Near-infrared', B8A:'Narrow near-infrared', B09:'Water vapour',
    B10:'Cirrus', B11:'Short-wave infrared', B12:'Short-wave infrared'
  }
  const bandRows = Object.entries(result?.band_importance || {})
    .map(([band,value]) => ({band,value:Number(value)}))
    .filter(x=>Number.isFinite(x.value))
    .sort((a,b)=>Math.abs(b.value)-Math.abs(a.value))
  const topBands = bandRows.slice(0,3)
  const actualMethod = result?.method || method
  const methodNames = {integrated_gradients:'Integrated Gradients',gradcam:'Grad-CAM',lime:'LIME',shap:'SHAP'}
  const methodName = methodNames[actualMethod] || String(actualMethod).replaceAll('_',' ')
  const requestedName = methodNames[method] || method
  const confidence = Number(result?.confidence)
  const confidenceText = Number.isFinite(confidence) ? `${(confidence*100).toFixed(2)}%` : 'Not returned'
  const strongestRegion = regionRows[0]
  const confidenceLevel = Number.isFinite(confidence) ? (confidence >= .9 ? 'high' : confidence >= .65 ? 'moderate' : 'low') : 'unreported'
  const methodMismatch = Boolean(result && result.method && result.method !== method)
  const predictionName = result?.predicted_class || result?.prediction || 'the returned class'
  const filename = result?.filename || file?.name || 'the selected satellite tile'

  return <>
    <div className="section-title">
      <div><h2>05 · Explainability</h2><p>See which image regions and spectral measurements influenced the model's prediction.</p></div>
      <Status kind={result?'good':'warn'}>{result?'EXPLANATION GENERATED':'READY'}</Status>
    </div>
    <div className="panel">
      <h3>Generate an explanation</h3>
      <p>{file ? `Selected image: ${file.name}` : 'First select a 13-band TIFF in Input & preprocessing.'}</p>
      <div className="tensorgrid">
        <div><span>Explanation method</span>
          <select value={method} onChange={e=>setMethod(e.target.value)}>
            <option value="integrated_gradients">Integrated Gradients</option>
            <option value="gradcam">Grad-CAM</option>
            <option value="lime">LIME (superpixel perturbation)</option>
            <option value="shap">SHAP (zero-reference baseline)</option>
          </select>
        </div>
        <div><span>Available methods</span><b>All four explanation methods</b>
          <small style={{display:'block',color:'#9bb0c5',marginTop:5,lineHeight:1.6}}>
            <strong>Integrated Gradients</strong> — input attribution relative to a baseline.<br/>
            <strong>Grad-CAM</strong> — spatial activation importance from model feature maps.<br/>
            <strong>LIME</strong> — local superpixel perturbation effects.<br/>
            <strong>SHAP</strong> — feature contribution estimates; this implementation uses a zero-valued normalized reference, not an empirical background dataset.
          </small>
        </div>
      </div>
      <button className="primary" disabled={!file||loading} onClick={onRun}>{loading?'Analysing image…':'Generate explanation'}</button>
      {error&&<div className="alert">{error}</div>}
      {methodMismatch&&<div className="alert">You requested {requestedName}, but the API returned {methodName}. The report below is labelled with the method that actually produced the result. Check the backend method routing before treating this as a {requestedName} explanation.</div>}
    </div>

    {result&&<>
      <div className="kpis">
        <Kpi label="Model prediction" value={predictionName}/>
        <Kpi label="Model confidence" value={confidenceText}/>
        <Kpi label="Method actually returned" value={methodName}/>
        <Kpi label="Checkpoint epoch" value={result.checkpoint_epoch ?? 'Not returned'}/>
      </div>

      <div className="panel">
        <h3>Where did the model focus?</h3>
        <p style={{color:'#a9bfd4',fontSize:13,lineHeight:1.6}}>The tile is shown from above: top of the grid is the top of the image, and bottom is the bottom. Each square summarises a 4 × 4 pixel area. Red means a positive contribution to the selected class score; blue means a negative contribution. Darker squares have weaker attribution.</p>
        {compactMap.length ? <>
          <div style={{width:'min(100%,360px)',height:'auto',aspectRatio:'1 / 1',display:'grid',gridTemplateColumns:'repeat(16,minmax(0,1fr))',gridTemplateRows:'repeat(16,minmax(0,1fr))',gap:2,background:'#091321',padding:8,borderRadius:10,overflow:'hidden',boxSizing:'border-box'}}>
            {compactMap.map((v,i)=>{const strength=Math.min(1,Math.abs(v)/maxAbs);return <span key={i} title={`Row ${Math.floor(i/16)+1}, column ${(i%16)+1}: ${v.toExponential(3)}`} style={{minWidth:0,minHeight:0,background:v>=0?`rgba(255,92,76,${0.08+0.84*strength})`:`rgba(65,155,255,${0.08+0.84*strength})`,border:'1px solid rgba(255,255,255,.08)',borderRadius:2}}/>})}
          </div>
          <div style={{display:'flex',gap:18,flexWrap:'wrap',marginTop:12,fontSize:12,color:'#b8c9d9'}}>
            <span>🟥 Positive: supports this class score</span><span>🟦 Negative: opposes this class score</span><span>⬛ Dark: weak influence</span>
          </div>
        </> : <p>No 64 × 64 spatial attribution map was returned. The API response may contain a different attribution shape; inspect Technical details below.</p>}
        {strongestRegion&&<div style={{marginTop:14,padding:12,borderRadius:8,background:'#0a1726',border:'1px solid #263d55'}}>
          <b style={{color:'#7edbd4'}}>Strongest average attribution region: {strongestRegion.name}</b>
          <p style={{margin:'6px 0 0',fontSize:13,color:'#c5d6e5'}}>This quadrant has the largest mean absolute attribution across its pixels. It indicates where the explanation signal is strongest on average; it does not mean every pixel in that quadrant supports the prediction.</p>
        </div>}
      </div>

      <div className="panel">
        <h3>Plain-language explanation</h3>
        <p style={{fontSize:14,lineHeight:1.65,color:'#c5d6e5'}}>This report explains one prediction for <b>{filename}</b>. It describes how the model responded to the image; it is not a ground-truth assessment of the land cover.</p>

        <div style={{display:'grid',gridTemplateColumns:'repeat(auto-fit,minmax(220px,1fr))',gap:12,marginTop:14}}>
          <section style={{padding:14,borderRadius:10,background:'#0a1726',border:'1px solid #263d55'}}>
            <b style={{color:'#7edbd4'}}>1. What did the model decide?</b>
            <p style={{fontSize:14,lineHeight:1.65,color:'#d5e2ee',marginBottom:0}}>The model's highest-scoring class was <b>{predictionName}</b>. Its reported confidence was <b>{confidenceText}</b>, which is a model score and should not be read as a guarantee that the prediction is correct.</p>
          </section>
          <section style={{padding:14,borderRadius:10,background:'#0a1726',border:'1px solid #263d55'}}>
            <b style={{color:'#7edbd4'}}>2. What influenced the decision?</b>
            <p style={{fontSize:14,lineHeight:1.65,color:'#d5e2ee',marginBottom:0}}>{strongestRegion ? `The strongest average attribution signal was in the ${strongestRegion.name} quadrant of the tile.` : 'A spatial region summary could not be calculated from the returned attribution data.'} Red areas support the class score and blue areas work against it. These colours describe model sensitivity, not objects or land-cover boundaries.</p>
          </section>
          <section style={{padding:14,borderRadius:10,background:'#0a1726',border:'1px solid #263d55'}}>
            <b style={{color:'#7edbd4'}}>3. Which spectral measurements mattered?</b>
            {topBands.length ? <p style={{fontSize:14,lineHeight:1.65,color:'#d5e2ee',marginBottom:0}}>The largest band-attribution magnitudes were {topBands.map(x=>`${x.band} (${bandDescriptions[x.band] || 'spectral band'})`).join(', ')}. This means these input channels had the strongest attribution values for this explanation, not that they independently determine the class.</p> : <p style={{fontSize:14,lineHeight:1.65,color:'#d5e2ee',marginBottom:0}}>The API did not return per-band importance values, so this report cannot rank the spectral channels for this image.</p>}
          </section>
          <section style={{padding:14,borderRadius:10,background:'#0a1726',border:'1px solid #263d55'}}>
            <b style={{color:'#7edbd4'}}>4. How should I interpret this?</b>
            <p style={{fontSize:14,lineHeight:1.65,color:'#d5e2ee',marginBottom:0}}>The {methodName} method measures which input changes are associated with changes in the model's score for this prediction. It helps inspect the model's behaviour, but does not prove why a real-world feature exists or whether the predicted class is true.</p>
          </section>
        </div>

        {topBands.length>0&&<>
          <h4 style={{marginTop:20}}>Spectral band contribution (largest absolute values)</h4>
          {topBands.map(x=><div key={x.band} style={{display:'grid',gridTemplateColumns:'54px minmax(0,1fr) 90px',gap:12,alignItems:'center',margin:'10px 0'}}>
            <b>{x.band}</b>
            <div style={{height:10,background:'#1b2a3d',borderRadius:8,overflow:'hidden'}}><div style={{width:`${Math.max(2,(Math.abs(x.value)/(Math.abs(topBands[0]?.value)||1))*100)}%`,height:'100%',background:'linear-gradient(90deg,#27c5bd,#68b9ff)',borderRadius:8}}/></div>
            <span style={{fontSize:12,color:'#a9bfd4',textAlign:'right'}}>{x.value.toExponential(2)}</span>
          </div>)}
        </>}
      </div>

      <div className="alert">Research limitation: this is an exploratory single-image explanation. The checkpoint's dataset provenance is unresolved, so do not present this output as validated scientific evidence or a causal explanation.</div>
      <details className="panel"><summary>Technical details (for reviewers)</summary><pre style={{whiteSpace:'pre-wrap',overflowWrap:'anywhere',fontSize:11}}>{JSON.stringify(result,null,2)}</pre></details>
      <ResearchAssistant result={result} messages={chatMessages} setMessages={setChatMessages} question={chatQuestion} setQuestion={setChatQuestion}/>
    </>}
  </>
}



function CounterfactualPage({file,target,setTarget,steps,setSteps,result,loading,error,onRun}) {
  const classes = ['AnnualCrop','Forest','HerbaceousVegetation','Highway','Industrial','Pasture','PermanentCrop','Residential','River','SeaLake']
  const pct = v => Number.isFinite(Number(v)) ? `${(Number(v)*100).toFixed(2)}%` : '—'
  const bands = Object.entries(result?.band_change || {}).sort((a,b)=>b[1]-a[1])
  const heat = Array.isArray(result?.change_map) ? result.change_map.flat(Infinity).map(Number) : []
  const maxHeat = Math.max(...heat.filter(Number.isFinite), 1e-9)
  return <>
    <div className="section-title"><div><h2>06 · Counterfactual experiment</h2><p>Optimize a bounded 13-band input perturbation and test whether the model changes to a requested land-cover class.</p></div><Status kind={result?.target_achieved?'good':result?'warn':'info'}>{result?(result.target_achieved?'TARGET REACHED':'TARGET NOT REACHED'):'READY TO RUN'}</Status></div>
    <div className="panel">
      <h3>Configure counterfactual</h3>
      <p>{file ? `Input tile: ${file.name}` : 'First upload a 13-band TIFF in Input & preprocessing.'}</p>
      <div className="tensorgrid">
        <div><span>Desired land-cover class</span><select value={target} onChange={e=>setTarget(e.target.value)}><option value="">Automatic: next most likely class</option>{classes.map(c=><option key={c} value={c}>{c}</option>)}</select></div>
        <div><span>Optimization steps (20–100)</span><select value={steps} onChange={e=>setSteps(Number(e.target.value))}>{[20,30,50,75,100].map(n=><option key={n} value={n}>{n}</option>)}</select></div>
      </div>
      <p style={{fontSize:12,color:'#9bb0c5',lineHeight:1.6}}>The optimizer changes normalized input values within ±1 training standard deviation per band and minimizes target-class loss plus an input-distance penalty. This is a model-space counterfactual, not a physically validated satellite observation.</p>
      <button className="primary" disabled={!file||loading} onClick={onRun}>{loading?'Optimizing counterfactual…':'Generate counterfactual'}</button>
      {error&&<div className="alert">{error}</div>}
    </div>
    {result&&<>
      <div className="kpis">
        <Kpi label="Original prediction" value={result.original_prediction}/>
        <Kpi label="Counterfactual prediction" value={result.counterfactual_prediction}/>
        <Kpi label="Original confidence" value={pct(result.original_confidence)}/>
        <Kpi label="New confidence" value={pct(result.counterfactual_confidence)}/>
      </div>
      <div className="panel">
        <h3>Prediction change and perturbation cost</h3>
        <div className="tensorgrid">
          <div><span>Requested target</span><b>{result.target_class}</b></div>
          <div><span>Target achieved</span><b>{result.target_achieved?'Yes':'No'}</b></div>
          <div><span>Mean absolute change (normalized)</span><b>{Number(result.mean_absolute_change).toFixed(5)}</b></div>
          <div><span>RMSE change (normalized)</span><b>{Number(result.rmse_change).toFixed(5)}</b></div>
          <div><span>Changed input fraction</span><b>{pct(result.changed_fraction)}</b></div>
          <div><span>Optimization steps</span><b>{result.steps_run}</b></div>
        </div>
      </div>
      <div className="panel">
        <h3>Per-band perturbation magnitude</h3>
        {bands.map(([band,value])=><div key={band} style={{display:'grid',gridTemplateColumns:'54px minmax(0,1fr) 85px',gap:12,alignItems:'center',margin:'10px 0'}}><b>{band}</b><div style={{height:9,background:'#1b2a3d',borderRadius:8,overflow:'hidden'}}><div style={{height:'100%',width:`${Math.max(1,Number(value)/(bands[0]?.[1]||1)*100)}%`,background:'linear-gradient(90deg,#27c5bd,#68b9ff)'}}/></div><span style={{fontSize:12,textAlign:'right'}}>{Number(value).toFixed(4)}</span></div>)}
      </div>
      {heat.length===4096&&<div className="panel"><h3>Spatial distribution of input changes</h3><p style={{color:'#9bb0c5',fontSize:12}}>Each square summarizes mean absolute spectral change in a 4 × 4 pixel block.</p><div style={{width:'min(100%,360px)',aspectRatio:'1',display:'grid',gridTemplateColumns:'repeat(16,minmax(0,1fr))',gap:2,background:'#091321',padding:8,borderRadius:10}}>{Array.from({length:256},(_,i)=>{let v=0;for(let y=Math.floor(i/16)*4;y<Math.floor(i/16)*4+4;y++)for(let x=(i%16)*4;x<(i%16)*4+4;x++)v+=heat[y*64+x]||0;v/=16;return <span key={i} title={`Mean change ${v.toFixed(5)}`} style={{background:`rgba(39,197,189,${.08+.88*Math.min(1,v/maxHeat)})`,borderRadius:2}}/>})}</div></div>}
      <div className="alert">{result.warning}</div>
      <details className="panel"><summary>Technical result (JSON)</summary><pre style={{whiteSpace:'pre-wrap',overflowWrap:'anywhere',fontSize:11}}>{JSON.stringify(result,null,2)}</pre></details>
    </>}
  </>
}

function ResearchAssistant({result,messages,setMessages,question,setQuestion}) {
  const answerQuestion = () => {
    const q = question.trim()
    if (!q) return
    const r = result || {}
    const lower = q.toLowerCase()
    const prediction = r.predicted_class || r.prediction || 'not reported'
    const method = r.method || 'not reported'
    const methodKey = String(method).toLowerCase().replaceAll('-', '_').replaceAll(' ', '_')
    const confidenceValue = Number(r.confidence)
    const confidence = Number.isFinite(confidenceValue)
      ? `${(confidenceValue * 100).toFixed(2)}%`
      : 'not returned by the API'
    const filename = r.filename || 'the uploaded satellite tile'
    const bandEntries = Object.entries(r.band_importance || {})
      .map(([name,value]) => [name, Number(value)])
      .filter(([,value]) => Number.isFinite(value))
      .sort((a,b) => Math.abs(b[1]) - Math.abs(a[1]))
    const nonzeroBands = bandEntries.filter(([,value]) => Math.abs(value) > 1e-12)
    const bandSummary = nonzeroBands.length
      ? nonzeroBands.slice(0,5).map(([name,value]) => `${name} (${value.toExponential(3)})`).join(', ')
      : 'no non-zero per-band importance values were returned'
    const methodHelp = {
      integrated_gradients: 'Integrated Gradients attributes the prediction to input channels by accumulating gradients along a path from a baseline input to the observed tile.',
      gradcam: 'Grad-CAM uses gradients and feature-map activations to produce a coarse spatial localisation of regions associated with the selected class.',
      lime: 'LIME perturbs superpixels and measures how those local perturbations affect the model output. Its mask represents superpixel effects, not continuous pixel-level attribution or per-band importance.',
      shap: 'SHAP estimates feature contributions relative to a reference. In this project the reference is a zero-valued normalized input, not a representative empirical background dataset.'
    }
    const howToRead = methodHelp[methodKey] || `The API reports ${method} as the explanation method. Inspect the technical response for the returned attribution fields.`
    let answer = ''

    if (/(why|reason|because|predict|decision|class)/.test(lower)) {
      const bandText = nonzeroBands.length
        ? ` The largest returned per-band attribution magnitudes are ${bandSummary}.`
        : ''
      answer = `For ${filename}, the model returned ${prediction} with a reported confidence of ${confidence}. The explanation method was ${method}. ${howToRead}${bandText} These values describe how this model responded to this tile; they do not establish ground truth or prove a causal reason for the land-cover class.`
    } else if (/(confidence|certain|probab|score)/.test(lower)) {
      answer = `The reported confidence for ${prediction} is ${confidence}. This is the model's output score for this single tile, not a guarantee that the prediction is correct and not a dataset-wide accuracy measurement.`
    } else if (/(band|spectral|wavelength|sentinel)/.test(lower)) {
      answer = nonzeroBands.length
        ? `The largest returned per-band attribution magnitudes for this ${method} result are: ${bandSummary}. Band names follow the Sentinel-2 channel order. These are method-specific attribution values; they should not be interpreted as independent causal effects.`
        : `The API did not return usable non-zero per-band importance values for this ${method} result. ${methodKey === 'lime' ? 'LIME explains local superpixel perturbations and does not provide per-band importance in this implementation.' : 'I cannot rank the spectral bands without those values.'}`
    } else if (/(lime|shap|grad.?cam|integrated.?gradient|method|explain)/.test(lower)) {
      answer = `The method that actually produced this result is ${method}. ${howToRead} The four methods available in the dashboard are Integrated Gradients, Grad-CAM, LIME and SHAP.`
    } else if (/(heatmap|spatial|region|red|blue|focus|pixel|superpixel)/.test(lower)) {
      answer = method === 'lime'
        ? 'This LIME map represents superpixel perturbation effects. It should be read as regions used by the local surrogate explanation, not as a continuous pixel attribution map, land-cover segmentation, or object boundary.'
        : 'The spatial attribution map summarises where the selected explanation method assigns stronger or weaker influence for this prediction. Red/blue signs should be interpreted according to the returned attribution values; the map is not a land-cover segmentation and does not identify real-world objects.'
    } else if (/(limitation|reliable|valid|ground.?truth|accurate|research|provenance)/.test(lower)) {
      answer = `This is an exploratory explanation for one tile (${filename}). The checkpoint's dataset provenance is unresolved, so this result must not be presented as validated scientific evidence. Confidence is not the same as accuracy, and attribution is not causal proof.`
    } else if (/(image|file|tile|name)/.test(lower)) {
      answer = `The current explanation is for ${filename}. The API returned class ${prediction}, confidence ${confidence}, using ${method}.`
    } else {
      answer = `I can answer from the current API result for ${filename}: predicted class ${prediction}, confidence ${confidence}, method ${method}. Try asking about the prediction, confidence, spectral bands, heatmap, explanation method, or research limitations. I will not invent values that the API did not return.`
    }

    setMessages(previous => [...previous, {q, a: answer}])
    setQuestion('')
  }

  return <section className="panel">
    <h3>Researcher assistant</h3>
    <p>Ask about the current tile's prediction and explanation. Replies use the actual API result and clearly identify unavailable evidence; this is a local evidence-grounded assistant, not a general-purpose LLM.</p>
    <div style={{display:'flex',gap:8,flexWrap:'wrap'}}>
      <input value={question} onChange={e=>setQuestion(e.target.value)} onKeyDown={e=>{if(e.key==='Enter')answerQuestion()}} placeholder="Ask about prediction, confidence, bands, heatmap or method…" style={{flex:'1 1 260px',minWidth:0}}/>
      <button className="primary" onClick={answerQuestion} disabled={!question.trim()}>Ask</button>
    </div>
    {messages.map((m,i)=><div key={i} style={{marginTop:12,padding:12,background:'#0a1726',borderRadius:8}}>
      <b>You asked: {m.q}</b>
      <p style={{marginBottom:0,lineHeight:1.6,whiteSpace:'pre-wrap'}}>{m.a}</p>
    </div>)}
  </section>
}
function Kpi({label,value}){return <div className="kpi"><span>{label}</span><b>{value ?? '—'}</b></div>}
function ConceptDiscoveryPage({file}) {
  const [result,setResult] = useState(null)
  const [loading,setLoading] = useState(false)
  const [error,setError] = useState('')
  const run = async () => {
    if (!file) { setError('Upload a 13-band TIFF in Input & preprocessing first.'); return }
    setLoading(true); setError(''); setResult(null)
    try {
      const fd = new FormData(); fd.append('file',file)
      const response = await fetch(`${API}/concept-discovery/tile-fingerprint`,{method:'POST',body:fd})
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || `Fingerprint request failed (${response.status})`)
      setResult(data)
    } catch(e) { setError(e.message) } finally { setLoading(false) }
  }
  const bandRows = Object.entries(result?.spectral?.bands || {}).map(([band,v])=>({band,...v})).sort((a,b)=>b.std-a.std)
  const featureRows = Object.entries(result?.learned_features || {})
  const pct = v => `${(Number(v)*100).toFixed(2)}%`
  return <>
    <div className="section-title"><div><h2>04 · Concept discovery & fingerprinting</h2><p>Generate an inspectable single-tile GeoConceptNet representation from real model activations.</p></div><Status kind={result?'good':'warn'}>{result?'TILE FINGERPRINT GENERATED':'AWAITING TILE'}</Status></div>
    <div className="fp-hero"><div className="fp-hero-copy"><span className="eyebrow">CONCEPT INTELLIGENCE LAYER</span><h2>From spectral measurements to learned signatures.</h2><p>Run the loaded GeoConceptNet model on one uploaded EuroSAT tile. The dashboard reports its measured spectral profile, learned activation summaries and class association. This is an exploratory tile fingerprint—not a discovered cluster or dataset-level concept.</p><div className="fp-pills"><span>13 Sentinel-2 bands</span><span>Real model activations</span><span>Class probabilities</span><span>Traceable input tile</span></div></div><div className="fp-emblem"><div className="fp-orbit fp-orbit-a"/><div className="fp-orbit fp-orbit-b"/><div className="fp-core">GX</div><small>TILE<br/>SIGNATURE</small></div></div>
    <div className="panel"><h3>Generate tile fingerprint</h3><p>{file?`Selected input: ${file.name}`:'Select a 13-band TIFF in Input & preprocessing.'}</p><button className="primary" disabled={!file||loading} onClick={run}>{loading?'Extracting model signature…':'Extract spectral–spatial fingerprint'}</button>{error&&<div className="alert">{error}</div>}</div>
    <BandStackViewer file={file} />
    {result&&<>
      <div className="panel" style={{display:'grid',gridTemplateColumns:'minmax(220px,360px) minmax(0,1fr)',gap:20,alignItems:'center'}}>
        <div><h3>Selected satellite tile · RGB preview</h3>{result.preview_data_uri ? <img src={result.preview_data_uri} alt={`True-colour Sentinel-2 preview of ${result.filename}`} style={{display:'block',width:'100%',maxWidth:360,aspectRatio:'1 / 1',objectFit:'contain',imageRendering:'pixelated',background:'#07111d',border:'1px solid #29425b',borderRadius:10}}/> : <div className="alert">RGB preview was not returned by the backend. Restart the updated API.</div>}<small style={{display:'block',marginTop:8,color:'#9bb0c5'}}>{result.preview_description || 'Sentinel-2 B04 red · B03 green · B02 blue'}</small></div>
        <div><h3>Tile identity</h3><p><b>{result.filename}</b></p><p>The displayed image is a visualisation of the uploaded 13-band TIFF. Spectral measurements and model inference use the full 13-band input, not this RGB rendering.</p></div>
      </div>
      <div className="kpis"><Kpi label="Predicted class" value={result.predicted_class}/><Kpi label="Model confidence" value={pct(result.confidence)}/><Kpi label="Learned feature groups" value={featureRows.length}/><Kpi label="Input bands" value="13"/></div>
      <div className="fp-section-head"><div><span className="eyebrow">MEASURED SIGNATURE</span><h3>Six fingerprint dimensions</h3><p>Each field is populated only when supported by the returned model output.</p></div><Status kind="info">SINGLE-TILE EXPLORATORY</Status></div>
      <div className="fp-grid">
        <article className="fp-card"><div className="fp-card-top"><span>01</span><small>SPECTRAL</small></div><h3>Spectral identity</h3><p>Per-band mean and variability measured from the uploaded TIFF.</p><div className="fp-card-foot"><span>AVAILABLE BANDS</span><b>{bandRows.length} / 13</b></div></article>
        <article className="fp-card"><div className="fp-card-top"><span>02</span><small>SPATIAL</small></div><h3>Spatial identity</h3><p>Summary statistics of the actual spatial feature tensors returned by GeoConceptNet.</p><div className="fp-card-foot"><span>FEATURE TENSORS</span><b>{featureRows.length}</b></div></article>
        <article className="fp-card"><div className="fp-card-top"><span>03</span><small>SEMANTIC</small></div><h3>Semantic identity</h3><p>Predicted land-cover class and full model probability distribution.</p><div className="fp-card-foot"><span>TOP CLASS</span><b>{result.predicted_class}</b></div></article>
        <article className="fp-card"><div className="fp-card-top"><span>04</span><small>CAV / TCAV</small></div><h3>Concept direction</h3><p>Not computed for a single tile. Requires discovered concept and control sets plus directional sensitivity evaluation.</p><div className="fp-card-foot"><span>STATUS</span><b>NOT COMPUTED</b></div></article>
        <article className="fp-card"><div className="fp-card-top"><span>05</span><small>GEOGRAPHIC</small></div><h3>Geographic identity</h3><p>Not inferred from this tile. Requires verified geographic metadata and multi-sample spatial grouping.</p><div className="fp-card-foot"><span>STATUS</span><b>NOT COMPUTED</b></div></article>
        <article className="fp-card"><div className="fp-card-top"><span>06</span><small>TRUST</small></div><h3>Reliability & provenance</h3><p>Input file, checkpoint epoch and explicit experiment limitation are retained with the result.</p><div className="fp-card-foot"><span>CHECKPOINT EPOCH</span><b>{result.checkpoint_epoch ?? 'Not reported'}</b></div></article>
      </div>
      <div className="fp-lower-grid">
        <section className="fp-panel"><div className="fp-panel-head"><div><span className="eyebrow">SPECTRAL SIGNATURE</span><h3>13-band response profile</h3></div><span className="fp-index">A</span></div>
          {bandRows.map(b=><div key={b.band} style={{display:'grid',gridTemplateColumns:'48px 1fr 100px',gap:10,alignItems:'center',margin:'9px 0'}}><b>{b.band}</b><div style={{height:8,background:'#1b2a3d',borderRadius:8,overflow:'hidden'}}><div style={{height:'100%',width:`${Math.max(2,Math.min(100,Math.abs(b.mean)/(Math.max(...bandRows.map(x=>Math.abs(x.mean)),1e-9))*100))}%`,background:'linear-gradient(90deg,#27c5bd,#68b9ff)'}}/></div><small>μ {Number(b.mean).toFixed(3)} · σ {Number(b.std).toFixed(3)}</small></div>)}
        </section>
        <section className="fp-panel"><div className="fp-panel-head"><div><span className="eyebrow">LEARNED REPRESENTATION</span><h3>Activation tensor summaries</h3></div><span className="fp-index">B</span></div>
          {featureRows.map(([name,v])=><div className="readiness" key={name}><b>{name.replaceAll('_',' ')}</b><p>Shape: {v.shape.join(' × ')} · mean {v.mean.toFixed(4)} · std {v.std.toFixed(4)} · range [{v.min.toFixed(3)}, {v.max.toFixed(3)}]</p></div>)}
        </section>
      </div>
      <div className="panel"><h3>Class probability distribution</h3>{Object.entries(result.probabilities||{}).sort((a,b)=>b[1]-a[1]).map(([name,value])=><div className="probrow" key={name}><span>{name}</span><div><i style={{width:`${value*100}%`}}/></div><b>{pct(value)}</b></div>)}</div>
      <div className="alert">Research limitation: this is a single-tile activation fingerprint. It does not create clusters, prototypes, CAV/TCAV scores or geographic stability results. The current checkpoint/data provenance mismatch remains unresolved; treat this as an exploratory model demonstration, not validated concept-discovery evidence.</div>
      <details className="panel"><summary>Technical fingerprint JSON</summary><pre style={{whiteSpace:'pre-wrap',overflowWrap:'anywhere',fontSize:11}}>{JSON.stringify(result,null,2)}</pre></details>
    </>}
  </>
}

function ModulePage({page,prediction,file}){
  const notes=moduleNotes[page]||[];
  if(page==='Feature analysis'){
    const shapes=prediction?.feature_shapes||{};
    const groups=[
      {title:'01 · Spectral pathway',sub:'Band-wise processing and spectral token encoding.',keys:['spectral_features','spectral_embeddings','band_attention']},
      {title:'02 · Spatial pathway',sub:'Spatial feature extraction and attention.',keys:['spatial_features','spatial_attention','spatial_tokens']},
      {title:'03 · Cross-modal fusion',sub:'Alignment, gated fusion and bidirectional cross-attention.',keys:['aligned_spatial_tokens','fusion_gate','fusion_attention_spectral_queries_spatial','fusion_attention_spatial_queries_spectral','fused_tokens']},
    ];
    const labels={spectral_features:'Spectral feature maps',spectral_embeddings:'Spectral embeddings',band_attention:'Band attention',spatial_features:'Spatial feature maps',spatial_attention:'Spatial attention',spatial_tokens:'Spatial tokens',aligned_spatial_tokens:'Aligned spatial tokens',fusion_gate:'Fusion gate',fusion_attention_spectral_queries_spatial:'Spectral → spatial attention',fusion_attention_spatial_queries_spectral:'Spatial → spectral attention',fused_tokens:'Fused representation'};
    return <>
      <div className="section-title"><div><h2>03 · Spectral–spatial feature analysis</h2><p>Internal representations captured during the latest GeoConceptNet inference.</p></div><Status kind={prediction?'good':'warn'}>{prediction?'LIVE INFERENCE OUTPUT':'RUN INFERENCE FIRST'}</Status></div>
      {!prediction?<div className="panel empty"><h3>No inference features available</h3><p>Upload a multispectral TIFF and run GeoConceptNet to inspect the actual tensor dimensions.</p></div>:<>
        <div className="feature-summary"><div><span>INPUT</span><b>13 spectral bands</b></div><div><span>ENCODING</span><b>256 spatial tokens</b></div><div><span>EMBEDDING</span><b>64 dimensions</b></div><div><span>FUSION</span><b>Bidirectional attention</b></div></div>
        <div className="feature-groups">{groups.map(g=>{const entries=g.keys.filter(k=>shapes[k]);return <section className="feature-group" key={g.title}><div className="feature-group-head"><div><h3>{g.title}</h3><p>{g.sub}</p></div><span>{entries.length} tensors</span></div><div className="feature-cards">{entries.map(k=><div className="feature-card" key={k}><span>{labels[k]||k.replaceAll('_',' ')}</span><b>{Array.isArray(shapes[k])?shapes[k].join(' × '):String(shapes[k])}</b></div>)}</div></section>})}</div>
        <p className="feature-footnote">Dimensions are from the latest uploaded tile and the loaded checkpoint. These are tensor-shape diagnostics, not rendered activation maps or a dataset-wide feature analysis.</p>
      </>}
    </>
  }
  if(page==='Concept discovery'){
    const methods=[
      {name:'Gaussian Mixture Model',tag:'GMM',desc:'Soft probabilistic assignments describe how strongly each patch belongs to each discovered concept.',out:'Membership probabilities'},
      {name:'HDBSCAN',tag:'HDBSCAN',desc:'Density-based grouping identifies recurring patterns while retaining noise and low-density samples.',out:'Cluster labels · noise · persistence'},
      {name:'K-Means',tag:'K-MEANS',desc:'Centroid-based reference partition used to compare concept structure and stability.',out:'Assignments · centroids'},
    ];
    const fingerprint=[
      ['01','Spectral identity','13-band response profile, per-band statistics and distinctive spectral ranges.','SPECTRAL'],
      ['02','Spatial identity','Spatial activation patterns, texture-related descriptors and spatial attention summaries.','SPATIAL'],
      ['03','Semantic identity','Class association, representative prototypes and concept-to-class distribution.','SEMANTIC'],
      ['04','Concept direction','CAV vector, control-set definition and TCAV directional sensitivity by target class.','CAV / TCAV'],
      ['05','Geographic identity','Geographic spread, regional prevalence and consistency across spatial groups.','GEOGRAPHIC'],
      ['06','Reliability & provenance','Cluster stability, assignment confidence, sample support and source/checkpoint hashes.','TRUST'],
    ];
    return <>
      <div className="section-title"><div><h2>04 · Concept discovery & fingerprinting</h2><p>Turn learned spectral–spatial representations into inspectable, traceable concepts.</p></div><Status kind="warn">BATCH DISCOVERY NOT YET RUN</Status></div>
      <div className="fp-hero"><div className="fp-hero-copy"><span className="eyebrow">CONCEPT INTELLIGENCE LAYER</span><h2>Every concept gets a measurable identity.</h2><p>GeoConcept-XAI discovers recurring patterns in GeoConceptNet embeddings, then builds a multi-view fingerprint that links spectral behaviour, spatial structure, semantic meaning, concept sensitivity and geographic reliability.</p><div className="fp-pills"><span>13 spectral bands</span><span>256 learned tokens</span><span>64-D embeddings</span><span>Auditable evidence</span></div></div><div className="fp-emblem"><div className="fp-orbit fp-orbit-a"></div><div className="fp-orbit fp-orbit-b"></div><div className="fp-core">⌘</div><small>CONCEPT<br/>FINGERPRINT</small></div></div>
      <div className="fp-flow"><div><small>01 · REPRESENT</small><b>GeoConceptNet</b><span>Spectral · spatial · fused features</span></div><i>→</i><div><small>02 · DISCOVER</small><b>Cluster concepts</b><span>GMM · HDBSCAN · K-Means</span></div><i>→</i><div><small>03 · CHARACTERISE</small><b>Fingerprint</b><span>Six complementary signatures</span></div><i>→</i><div><small>04 · VALIDATE</small><b>Trust evidence</b><span>Stability · geography · provenance</span></div></div>
      <div className="fp-section-head"><div><span className="eyebrow">THE CORE CONTRIBUTION</span><h3>Six dimensions of a concept fingerprint</h3><p>A consistent schema makes each discovered concept comparable and reviewable.</p></div><Status kind="warn">AWAITING RUN ARTIFACTS</Status></div>
      <div className="fp-grid">{fingerprint.map(([n,title,desc,tag])=><article className="fp-card" key={n}><div className="fp-card-top"><span>{n}</span><small>{tag}</small></div><h3>{title}</h3><p>{desc}</p><div className="fp-card-foot"><span>FINGERPRINT FIELD</span><b>Populated after validated discovery</b></div></article>)}</div>
      <div className="fp-section-head"><div><span className="eyebrow">DISCOVERY ENGINE</span><h3>Clustering methods</h3><p>Compare concept partitions rather than relying on a single clustering assumption.</p></div><Status kind="good">IMPLEMENTED IN REPOSITORY</Status></div>
      <div className="concept-methods">{methods.map(m=><article className="concept-method" key={m.tag}><div className="method-top"><span>{m.tag}</span><Status kind="good">IMPLEMENTED</Status></div><h3>{m.name}</h3><p>{m.desc}</p><div className="method-output"><small>OUTPUT ARTIFACT</small><b>{m.out}</b></div></article>)}</div>
      <div className="fp-lower-grid"><section className="fp-panel"><div className="fp-panel-head"><div><span className="eyebrow">CONCEPT EVIDENCE</span><h3>Prototype & semantic interpretation</h3></div><span className="fp-index">A</span></div><p>For each cluster, the pipeline selects representative training patches, ranks prototypes, computes concept–class associations and summarises source-pixel spectra. These form the interpretable evidence behind the fingerprint.</p><ul><li>Representative patch retrieval</li><li>Concept-to-class association</li><li>Per-band spectral summary</li><li>Source tile and sample traceability</li></ul></section><section className="fp-panel"><div className="fp-panel-head"><div><span className="eyebrow">CONCEPT SENSITIVITY</span><h3>CAV / TCAV analysis</h3></div><span className="fp-index">B</span></div><p>Concept Activation Vectors describe a learned concept direction. TCAV evaluates whether movement along that direction positively or negatively influences a target class score.</p><ul><li>Concept and control sample sets</li><li>Component holdout evaluation</li><li>Directional derivative scores</li><li>Random-control comparisons</li></ul></section></div>
      <div className="fp-readiness"><div><div><span className="eyebrow">LIVE RUN STATUS</span><h3>What is needed to generate real fingerprints?</h3></div><Status kind="warn">NOT GENERATED YET</Status></div><div className="fp-checks"><div><b>Single-tile inference</b><Status kind="good">CONNECTED</Status><span>Live prediction and intermediate tensor shapes are available.</span></div><div><b>Batch feature extraction</b><Status kind="warn">NEXT STEP</Status><span>Extract a consistent feature matrix for the selected dataset split.</span></div><div><b>Artifact provenance</b><Status kind="warn">VALIDATION REQUIRED</Status><span>Checkpoint, split manifest, split metadata and normalization hashes must match.</span></div><div><b>Fingerprint generation</b><Status kind="muted">PENDING</Status><span>Cluster assignments, prototypes, CAV/TCAV and geographic evidence populate this view after a valid run.</span></div></div></div>
      <div className="alert">No illustrative cluster labels, spectral curves, prototype images or TCAV scores are presented as experimental findings. This screen defines the fingerprint structure; values will appear only when generated by the validated backend pipeline.</div>
    </>
  }
  return <><div className="section-title"><div><h2>{steps.find(s=>s[0]===page)?.[1]} · {page}</h2><p>Implementation status and evidence availability.</p></div><Status kind="warn">NOT LIVE-WIRED</Status></div><div className="panel"><h3>Module overview</h3>{notes.map((n,i)=><div className="readiness" key={i}><p>{n}</p></div>)}</div><div className="alert">No simulated research output is displayed. Results appear here when the corresponding backend operation is connected.</div></>
}
export default App
