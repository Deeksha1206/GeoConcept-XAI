
import { useEffect, useState } from 'react'
import './App.css'

const API_BASE = 'http://127.0.0.1:8000'
const RUN_ID = 'member4_run_seed_20261214_final'

function App() {
  const [backendStatus, setBackendStatus] = useState('Checking...')
  const [run, setRun] = useState(null)
  const [metrics, setMetrics] = useState([])
  const [geographicResults, setGeographicResults] = useState([])
  const [calibration, setCalibration] = useState([])
  const [uncertainty, setUncertainty] = useState([])
  const [artifacts, setArtifacts] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    const load = async () => {
      try {
        const healthResponse = await fetch(`${API_BASE}/health`)
        if (!healthResponse.ok) throw new Error('Backend unavailable')
        const health = await healthResponse.json()
        setBackendStatus(health.status)

        const endpoints = [
          ['run', `/runs/${RUN_ID}`],
          ['metrics', `/metrics/${RUN_ID}`],
          ['geographic', `/geographic/${RUN_ID}`],
          ['calibration', `/calibration/${RUN_ID}`],
          ['uncertainty', `/uncertainty/${RUN_ID}`],
          ['evidence', `/evidence/${RUN_ID}`],
        ]

        const responses = await Promise.all(endpoints.map(async ([name, path]) => {
          const response = await fetch(`${API_BASE}${path}`)
          if (response.status === 404) return [name, null]
          if (!response.ok) throw new Error(`${name} unavailable`)
          return [name, await response.json()]
        }))

        const data = Object.fromEntries(responses)
        setRun(data.run)
        setMetrics(data.metrics?.metrics ?? [])
        setGeographicResults(data.geographic?.results ?? [])
        setCalibration(data.calibration?.results ?? [])
        setUncertainty(data.uncertainty?.results ?? [])
        setArtifacts(data.evidence?.artifacts ?? [])
      } catch (loadError) {
        setBackendStatus('Offline')
        setError(loadError.message)
      } finally {
        setLoading(false)
      }
    }
    load()
  }, [])

  const getMetric = (name) => {
    const metric = metrics.find((item) => item.metric_name === name)
    return metric ? metric.metric_value : null
  }

  const formatPercent = (value) => value === null || value === undefined
    ? 'N/A'
    : `${(value * 100).toFixed(2)}%`

  const accuracy = getMetric('accuracy')
  const balancedAccuracy = getMetric('balanced_accuracy')
  const macroF1 = getMetric('macro_f1')
  const calibrationResult = calibration[0]
  const uncertaintyResult = uncertainty[0]
  const sufficientComponents = geographicResults.filter((item) => item.status === 'sufficient_samples').length
  const insufficientComponents = geographicResults.filter((item) => item.status === 'insufficient_samples').length
  const sufficientShare = geographicResults.length > 0
    ? (sufficientComponents / geographicResults.length) * 100
    : 0

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">GX</div>
          <div><strong>GeoConcept-XAI</strong><span>Geospatial Intelligence</span></div>
        </div>
        <nav className="nav-list" aria-label="Dashboard navigation">
          <button className="nav-item active" type="button"><span className="nav-icon">01</span><span>Overview</span></button>
          <button className="nav-item" type="button"><span className="nav-icon">02</span><span>Geography</span></button>
          <button className="nav-item" type="button"><span className="nav-icon">03</span><span>Calibration</span></button>
          <button className="nav-item" type="button"><span className="nav-icon">04</span><span>Evidence</span></button>
        </nav>
        <div className="sidebar-project">
          <span>Active experiment</span>
          <strong>{RUN_ID}</strong>
          <div className="project-progress"><span /></div>
          <small>Evaluation complete</small>
        </div>
      </aside>

      <div className="dashboard-main">
        <header className="topbar">
          <div><p className="eyebrow">Member 4 Analytics</p><h1>GeoConcept-XAI</h1><span>Geographic Reliability &amp; Explainable AI</span></div>
          <div className="header-actions">
            <div className="run-chip"><span>Run</span><strong>{RUN_ID}</strong></div>
            <span className={`status ${backendStatus === 'healthy' ? 'online' : ''}`}><i /> Backend: {backendStatus}</span>
          </div>
        </header>

        <main>
          {loading && <div className="state-banner loading-state">Loading evaluation data...</div>}
          {error && <div className="state-banner error-state">Unable to load data: {error}</div>}
          {!loading && !error && !run && <div className="state-banner empty-state">Run {RUN_ID} is not registered.</div>}

          <section className="metrics-grid">
            <article className="metric-card metric-blue">
              <div className="metric-heading"><span className="metric-icon">A</span><span>Test Accuracy</span></div>
              <p className="metric-value">{formatPercent(accuracy)}</p>
              <div className="metric-footer"><span>{run?.model_name ?? 'Model unavailable'}</span><span className="trend">Test</span></div>
            </article>
            <article className="metric-card metric-cyan">
              <div className="metric-heading"><span className="metric-icon">F</span><span>Macro-F1</span></div>
              <p className="metric-value">{formatPercent(macroF1)}</p>
              <div className="metric-footer"><span>Macro average</span><span className="trend">Test</span></div>
            </article>
            <article className="metric-card metric-violet">
              <div className="metric-heading"><span className="metric-icon">B</span><span>Balanced Accuracy</span></div>
              <p className="metric-value">{formatPercent(balancedAccuracy)}</p>
              <div className="metric-footer"><span>Class-balanced</span><span className="trend">Test</span></div>
            </article>
            <article className="metric-card metric-amber">
              <div className="metric-heading"><span className="metric-icon">E</span><span>Expected Calibration Error</span></div>
              <p className="metric-value">{calibrationResult ? calibrationResult.ece.toFixed(4) : 'N/A'}</p>
              <div className="metric-footer"><span>Lower is better</span><span className="trend">ECE</span></div>
            </article>
          </section>

          <section className="analytics-grid">
            <article className="panel geographic-panel">
              <div className="panel-heading">
                <div><p className="section-kicker">Spatial analysis</p><h2>Geographic Reliability</h2></div>
                <span className="sample-rule">Minimum 10 samples</span>
              </div>
              <div className="component-summary">
                <div className="component-ring" style={{ '--share': `${sufficientShare * 3.6}deg` }}>
                  <div><strong>{geographicResults.length}</strong><span>Components</span></div>
                </div>
                <div className="component-stat-list">
                  <div><span className="legend-dot sufficient" /><p>Sufficient sample</p><strong>{sufficientComponents}</strong></div>
                  <div><span className="legend-dot insufficient" /><p>Insufficient sample</p><strong>{insufficientComponents}</strong></div>
                  <div><span className="legend-dot muted" /><p>Not reported</p><strong>{geographicResults.filter((item) => item.accuracy === null).length}</strong></div>
                </div>
              </div>

              <div className="table-wrap">
                <div className="region-header"><span>Component</span><span>Samples</span><span>Accuracy</span><span>Macro-F1</span><span>Status</span></div>
                <div className="result-list">
                  {geographicResults.length === 0
                    ? <div className="placeholder">No regional evaluation results.</div>
                    : geographicResults.map((region) => (
                        <div className="region-row" key={region.component_id}>
                          <strong title={region.component_id}>{region.component_id.slice(0, 14)}...</strong>
                          <span>{region.sample_count}</span>
                          <span>{region.accuracy === null ? 'N/A' : formatPercent(region.accuracy)}</span>
                          <span>{region.macro_f1 === null ? 'N/A' : formatPercent(region.macro_f1)}</span>
                          <span className={`status-pill ${region.status === 'sufficient_samples' ? 'sufficient' : 'insufficient'}`}>{region.status.replace('_', ' ')}</span>
                        </div>
                      ))}
                </div>
              </div>
            </article>

            <div className="right-stack">
              <article className="panel compact-panel">
                <div className="panel-heading"><div><p className="section-kicker">Uncertainty</p><h2>Predictive Confidence</h2></div></div>
                {uncertaintyResult ? (
                  <div className="uncertainty-content">
                    <div className="confidence-gauge" style={{ '--confidence': `${uncertaintyResult.mean_confidence * 360}deg` }}>
                      <div><strong>{formatPercent(uncertaintyResult.mean_confidence)}</strong><span>Mean confidence</span></div>
                    </div>
                    <div className="compact-metrics">
                      <div><span>Median confidence</span><strong>{formatPercent(uncertaintyResult.median_confidence)}</strong></div>
                      <div><span>Predictive entropy</span><strong>{uncertaintyResult.mean_predictive_entropy.toFixed(4)}</strong></div>
                      <div><span>Normalized entropy</span><strong>{uncertaintyResult.mean_normalized_entropy.toFixed(4)}</strong></div>
                    </div>
                  </div>
                ) : <div className="placeholder">No predictive uncertainty results.</div>}
              </article>

              <article className="panel compact-panel">
                <div className="panel-heading"><div><p className="section-kicker">Calibration</p><h2>Model Reliability</h2></div></div>
                {calibrationResult ? (
                  <div className="calibration-content">
                    <div className="calibration-score"><span>ECE</span><strong>{calibrationResult.ece.toFixed(4)}</strong></div>
                    <div className="calibration-score"><span>Brier</span><strong>{calibrationResult.brier_score.toFixed(4)}</strong></div>
                    <div className="bin-visual" aria-label="Calibration bins">
                      {calibrationResult.calibration_bins?.slice(-8).map((bin) => (
                        <div key={bin.bin_index}><span style={{ height: `${Math.max(8, bin.accuracy * 100)}%` }} /><small>{bin.bin_index}</small></div>
                      ))}
                    </div>
                    <div className="bin-meta"><span>{calibrationResult.num_bins} bins</span><span>{calibrationResult.sample_count} test samples</span></div>
                  </div>
                ) : <div className="placeholder">No calibration results.</div>}
              </article>
            </div>
          </section>

          <section className="evidence-panel panel">
            <div className="panel-heading">
              <div><p className="section-kicker">Provenance</p><h2>Evidence &amp; Experiment Context</h2></div>
              <span className="verified-tag">Verified run</span>
            </div>
            {run ? (
              <div className="evidence-grid">
                <div><span>Run ID</span><strong>{run.run_id}</strong></div>
                <div><span>Dataset</span><strong>{run.dataset_name} {run.dataset_version}</strong></div>
                <div><span>Spatial split</span><strong>{run.designation}</strong></div>
                <div><span>Model</span><strong>{run.model_name}</strong></div>
                <div><span>Artifacts</span><strong>{artifacts.length} registered</strong></div>
                <div><span>Test samples</span><strong>{calibrationResult?.sample_count ?? 'N/A'}</strong></div>
                <p className="limitation">This split is sample-level spatial separation, not source-scene-independent or a contiguous unseen-region holdout.</p>
              </div>
            ) : <div className="placeholder">No evidence run registered.</div>}
          </section>
        </main>

        <footer>GeoConcept-XAI <span>Geographic Reliability &amp; Explainable AI</span></footer>
      </div>
    </div>
  )
}

export default App
