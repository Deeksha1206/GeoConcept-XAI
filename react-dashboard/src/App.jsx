import { useEffect, useMemo, useState } from 'react'
import './App.css'

const DEFAULT_API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
const DEFAULT_BASELINE_RUN = 'member4_run_seed_20261214_final'

async function requestJson(url, signal) {
  const response = await fetch(url, { signal })
  if (response.status === 404) return null
  if (!response.ok) throw new Error(`Request failed (${response.status}): ${url}`)
  return response.json()
}

function formatNumber(value, digits = 4) {
  return value === null || value === undefined || !Number.isFinite(Number(value))
    ? 'N/A'
    : Number(value).toFixed(digits)
}

function formatPercent(value) {
  return value === null || value === undefined || !Number.isFinite(Number(value))
    ? 'N/A'
    : `${(Number(value) * 100).toFixed(2)}%`
}

function MetricCard({ label, value, detail }) {
  return (
    <article className="metric-card">
      <span className="metric-label">{label}</span>
      <strong className="metric-value">{value}</strong>
      {detail && <small>{detail}</small>}
    </article>
  )
}

function App() {
  const [apiDraft, setApiDraft] = useState(
    () => localStorage.getItem('geoconcept-api-base') || DEFAULT_API_BASE,
  )
  const [apiBase, setApiBase] = useState(
    () => (localStorage.getItem('geoconcept-api-base') || DEFAULT_API_BASE).replace(/\/+$/, ''),
  )
  const [backendStatus, setBackendStatus] = useState('Checking')
  const [runs, setRuns] = useState([])
  const [modelId, setModelId] = useState('')
  const [runId, setRunId] = useState('')
  const [run, setRun] = useState(null)
  const [loadedRunId, setLoadedRunId] = useState('')
  const [report, setReport] = useState(null)
  const [metrics, setMetrics] = useState([])
  const [geography, setGeography] = useState([])
  const [calibration, setCalibration] = useState(null)
  const [uncertainty, setUncertainty] = useState(null)
  const [artifacts, setArtifacts] = useState([])
  const [listLoading, setListLoading] = useState(true)
  const [detailsLoading, setDetailsLoading] = useState(false)
  const [error, setError] = useState('')

  const models = useMemo(() => {
    const unique = new Map()
    for (const item of runs) {
      if (item.model_id) unique.set(item.model_id, item.model_name || item.model_id)
    }
    return [...unique.entries()].map(([id, name]) => ({ id, name }))
  }, [runs])
  const modelRuns = useMemo(
    () => runs.filter((item) => item.model_id === modelId),
    [runs, modelId],
  )

  useEffect(() => {
    const controller = new AbortController()
    let active = true
    Promise.all([
      requestJson(`${apiBase}/health`, controller.signal),
      requestJson(`${apiBase}/runs`, controller.signal),
    ]).then(([health, runResponse]) => {
      if (!active) return
      if (!health || !runResponse) throw new Error('API health or run list is unavailable')
      const nextRuns = runResponse.runs || []
      setBackendStatus(health.status || 'Unknown')
      setRuns(nextRuns)
      const preferredRun = nextRuns.find((item) => item.run_id === DEFAULT_BASELINE_RUN) || nextRuns[0]
      setModelId(preferredRun?.model_id || '')
      setRunId(preferredRun?.run_id || '')
      setDetailsLoading(Boolean(preferredRun))
      setError('')
    }).catch((loadError) => {
      if (active && loadError.name !== 'AbortError') {
        setBackendStatus('Offline')
        setRuns([])
        setDetailsLoading(false)
        setError(loadError.message)
      }
    }).finally(() => {
      if (active) setListLoading(false)
    })
    return () => {
      active = false
      controller.abort()
    }
  }, [apiBase])

  useEffect(() => {
    if (!runId) return undefined
    const controller = new AbortController()
    let active = true
    Promise.all([
      requestJson(`${apiBase}/runs/${encodeURIComponent(runId)}`, controller.signal),
      requestJson(`${apiBase}/reports/${encodeURIComponent(runId)}`, controller.signal),
      requestJson(`${apiBase}/metrics/${encodeURIComponent(runId)}`, controller.signal),
      requestJson(`${apiBase}/geographic/${encodeURIComponent(runId)}`, controller.signal),
      requestJson(`${apiBase}/calibration/${encodeURIComponent(runId)}`, controller.signal),
      requestJson(`${apiBase}/uncertainty/${encodeURIComponent(runId)}`, controller.signal),
      requestJson(`${apiBase}/evidence/${encodeURIComponent(runId)}`, controller.signal),
    ]).then(([nextRun, nextReport, nextMetrics, nextGeography, nextCalibration, nextUncertainty, nextEvidence]) => {
      if (!active) return
      setRun(nextRun)
      setLoadedRunId(runId)
      setReport(nextReport)
      setMetrics(nextMetrics?.metrics || [])
      setGeography(nextGeography?.results || [])
      setCalibration(nextReport?.calibration || nextCalibration?.results?.[0] || null)
      setUncertainty(nextReport?.uncertainty || nextUncertainty?.results?.[0] || null)
      setArtifacts(nextEvidence?.artifacts || [])
    }).catch((loadError) => {
      if (active && loadError.name !== 'AbortError') {
        setError(loadError.message)
        setRun(null)
      }
    }).finally(() => {
      if (active) setDetailsLoading(false)
    })
    return () => {
      active = false
      controller.abort()
    }
  }, [apiBase, runId])

  const loading = listLoading || detailsLoading
  const activeRun = loadedRunId === runId ? run : null
  const activeReport = loadedRunId === runId ? report : null
  const activeMetrics = loadedRunId === runId ? metrics : []
  const activeGeography = loadedRunId === runId ? geography : []
  const activeCalibration = loadedRunId === runId ? calibration : null
  const activeUncertainty = loadedRunId === runId ? uncertainty : null
  const activeArtifacts = loadedRunId === runId ? artifacts : []
  const reportMetrics = activeReport?.overall_metrics
  const metric = (name) => {
    const fromReport = reportMetrics?.[name]
    if (fromReport !== undefined) return fromReport
    return activeMetrics.find((item) => item.metric_name === name)?.metric_value
  }
  const componentResults = activeReport?.geographic_reliability?.components || activeGeography
  const provenance = activeReport?.provenance
  const sufficientComponents = componentResults.filter((item) => item.status === 'sufficient_samples').length
  const insufficientComponents = componentResults.filter((item) => item.status === 'insufficient_samples').length
  const selectedRun = runs.find((item) => item.run_id === runId)
  const plotUrl = (name) => (
    activeReport?.artifacts?.[name]
      ? `${apiBase}/reports/${encodeURIComponent(runId)}/visualizations/${encodeURIComponent(name)}`
      : ''
  )
  const applyApiBase = (event) => {
    event.preventDefault()
    const nextBase = apiDraft.trim().replace(/\/+$/, '')
    if (!nextBase) {
      setError('Enter an API base URL.')
      return
    }
    localStorage.setItem('geoconcept-api-base', nextBase)
    setListLoading(true)
    setDetailsLoading(true)
    setError('')
    setApiBase(nextBase)
  }
  const selectModel = (nextModelId) => {
    const availableRuns = runs.filter((item) => item.model_id === nextModelId)
    const nextRun = availableRuns.find((item) => item.run_id === DEFAULT_BASELINE_RUN) || availableRuns[0]
    setModelId(nextModelId)
    setRunId(nextRun?.run_id || '')
    setDetailsLoading(Boolean(nextRun))
    setError('')
  }
  const selectRun = (nextRunId) => {
    setRunId(nextRunId)
    setDetailsLoading(Boolean(nextRunId))
    setError('')
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">GX</div>
          <div><strong>GeoConcept-XAI</strong><span>Evaluation dashboard</span></div>
        </div>
        <div className="sidebar-project">
          <span>Selected model</span>
          <strong>{activeRun?.model_name || selectedRun?.model_name || 'Choose a run'}</strong>
          <span>Run</span>
          <strong>{runId || 'No run selected'}</strong>
          <span className={`status ${backendStatus === 'healthy' ? 'online' : ''}`}>
            <i /> API: {backendStatus}
          </span>
        </div>
      </aside>

      <div className="dashboard-main">
        <header className="topbar">
          <div>
            <p className="eyebrow">Model evaluation</p>
            <h1>Geographic reliability &amp; uncertainty</h1>
            <span>Model-specific results, calibration, and provenance</span>
          </div>
          <form className="api-control" onSubmit={applyApiBase}>
            <label htmlFor="api-base">API base URL</label>
            <div>
              <input id="api-base" value={apiDraft} onChange={(event) => setApiDraft(event.target.value)} />
              <button type="submit">Connect</button>
            </div>
          </form>
        </header>

        <main>
          <section className="selection-panel panel" aria-label="Model and run selection">
            <label>
              <span>Model</span>
              <select value={modelId} onChange={(event) => selectModel(event.target.value)}>
                {models.length === 0 && <option value="">No registered models</option>}
                {models.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
              </select>
            </label>
            <label>
              <span>Run</span>
              <select value={runId} onChange={(event) => selectRun(event.target.value)}>
                {modelRuns.length === 0 && <option value="">No runs for selected model</option>}
                {modelRuns.map((item) => (
                  <option key={item.run_id} value={item.run_id}>
                    {item.run_id} · {item.status}
                  </option>
                ))}
              </select>
            </label>
            <span className={`run-status ${activeRun?.status || selectedRun?.status || ''}`}>
              {activeRun?.status || selectedRun?.status || 'No run'}
            </span>
          </section>

          {loading && <div className="state-banner">Loading selected run...</div>}
          {error && <div className="state-banner error-state" role="alert">{error}</div>}
          {!loading && !error && !activeRun && (
            <div className="state-banner empty-state">No evaluation run is available for this selection.</div>
          )}

          {activeRun && (
            <>
              {provenance?.mismatches?.length > 0 && (
                <div className="state-banner warning-state">
                  GeoConceptNet provenance mismatch: results are not a verified held-out estimate.
                  The current test set may overlap the checkpoint's training data.
                  <ul>{provenance.mismatches.map((item) => <li key={item}>{item}</li>)}</ul>
                </div>
              )}

              <section className="metrics-grid" aria-label="Overall metrics">
                <MetricCard label="Test accuracy" value={formatPercent(metric('accuracy'))} />
                <MetricCard label="Macro-F1" value={formatPercent(metric('macro_f1'))} />
                <MetricCard label="Balanced accuracy" value={formatPercent(metric('balanced_accuracy'))} />
                <MetricCard label="Samples" value={formatNumber(metric('sample_count'), 0)} />
              </section>

              <section className="panel">
                <div className="panel-heading">
                  <div><p className="section-kicker">Separate result section</p><h2>Geographic component reliability</h2></div>
                  <span className="sample-rule">Minimum {activeReport?.geographic_reliability?.minimum_component_samples || 10} samples</span>
                </div>
                <div className="component-summary">
                  <span>{activeReport?.geographic_reliability?.component_count ?? componentResults.length} components</span>
                  <span>{sufficientComponents} sufficient</span>
                  <span>{insufficientComponents} insufficient</span>
                </div>
                <div className="table-wrap">
                  <table>
                    <thead><tr>
                      <th>Component</th><th>Samples</th><th>Represented classes</th>
                      <th>Accuracy</th><th>Macro-F1</th><th>Mean MSP</th>
                      <th>Entropy</th><th>Error</th><th>ECE / Brier</th><th>Status</th>
                    </tr></thead>
                    <tbody>
                      {componentResults.map((item) => (
                        <tr key={item.component_id}>
                          <td title={item.component_id}>{item.component_id}</td>
                          <td>{item.component_sample_count ?? item.sample_count}</td>
                          <td title={JSON.stringify(item.class_support || {})}>
                            {(item.represented_classes || [])
                              .map((name) => `${name} (${item.class_support?.[name] || 0})`)
                              .join(', ') || 'N/A'}
                          </td>
                          <td>{formatPercent(item.accuracy)}</td>
                          <td>{formatPercent(item.macro_f1)}</td>
                          <td>{formatPercent(item.mean_confidence)}</td>
                          <td>{formatNumber(item.mean_predictive_entropy)}</td>
                          <td>{formatPercent(item.error_rate)}</td>
                          <td>{item.calibration
                            ? `${formatNumber(item.calibration.ece)} / ${formatNumber(item.calibration.brier_score)}`
                            : 'N/A'}</td>
                          <td><span className={`status-pill ${item.status}`}>{item.status.replaceAll('_', ' ')}</span></td>
                        </tr>
                      ))}
                      {componentResults.length === 0 && (
                        <tr><td colSpan="10" className="placeholder">No component results available.</td></tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="analytics-grid">
                <article className="panel">
                  <div className="panel-heading"><div><p className="section-kicker">Probability quality</p><h2>Calibration</h2></div></div>
                  {activeCalibration ? (
                    <>
                      <p className="calibration-method">{activeCalibration.method || 'Calibration measured on raw model probabilities; no calibrator was fitted.'}</p>
                      <div className="summary-values">
                        <MetricCard label="ECE" value={formatNumber(activeCalibration.ece)} detail={`${activeCalibration.num_bins || '—'} equal-width bins`} />
                        <MetricCard label="Multiclass Brier" value={formatNumber(activeCalibration.brier_score)} detail={`${activeCalibration.sample_count || '—'} test samples`} />
                      </div>
                      <div className="plot-grid">
                        {plotUrl('reliability_diagram') && <img src={plotUrl('reliability_diagram')} alt="Reliability diagram" />}
                        {plotUrl('confidence_calibration_plot') && <img src={plotUrl('confidence_calibration_plot')} alt="Maximum-softmax score distribution for correct and incorrect predictions" />}
                        {plotUrl('per_class_calibration_plot') && <img src={plotUrl('per_class_calibration_plot')} alt="Per-class reliability plot" />}
                      </div>
                      <div className="table-wrap">
                        <table>
                          <thead><tr><th>Max-softmax score bin</th><th>Samples</th><th>Mean score</th><th>Accuracy</th></tr></thead>
                          <tbody>{(activeCalibration.confidence_correctness_bins || []).map((item) => (
                            <tr key={item.bin_index}>
                              <td>{formatPercent(item.lower_bound)}–{formatPercent(item.upper_bound)}</td>
                              <td>{item.sample_count}</td>
                              <td>{formatPercent(item.mean_maximum_softmax_probability)}</td>
                              <td>{formatPercent(item.accuracy)}</td>
                            </tr>
                          ))}</tbody>
                        </table>
                      </div>
                      <div className="table-wrap">
                        <table><thead><tr><th>Class</th><th>Support</th><th>ECE</th><th>One-vs-rest Brier</th></tr></thead>
                          <tbody>{(activeCalibration.per_class || []).map((item) => (
                            <tr key={item.class_name}>
                              <td>{item.class_name}</td><td>{item.support}</td>
                              <td>{formatNumber(item.calibration?.ece)}</td>
                              <td>{formatNumber(item.calibration?.brier_score)}</td>
                            </tr>
                          ))}</tbody>
                        </table>
                      </div>
                    </>
                  ) : <div className="placeholder">Calibration results are unavailable.</div>}
                </article>

                <article className="panel">
                  <div className="panel-heading"><div><p className="section-kicker">Prediction uncertainty</p><h2>Uncertainty analysis</h2></div></div>
                  {activeUncertainty ? (
                    <>
                      <p className="calibration-method">{activeUncertainty.maximum_softmax_probability_label || 'Maximum softmax probability is an uncalibrated score, not calibrated confidence.'}</p>
                      <div className="uncertainty-grid">
                        <MetricCard label="Mean maximum softmax probability" value={formatPercent(activeUncertainty.maximum_softmax_probability?.mean)} />
                        <MetricCard label="Mean entropy" value={formatNumber(activeUncertainty.predictive_entropy?.mean)} />
                        <MetricCard label="Mean normalized entropy" value={formatNumber(activeUncertainty.normalized_entropy?.mean)} />
                        <MetricCard label="Correct / incorrect" value={`${activeUncertainty.correct_predictions?.sample_count ?? '—'} / ${activeUncertainty.incorrect_predictions?.sample_count ?? '—'}`} />
                      </div>
                      <div className="table-wrap">
                        <table><thead><tr><th>Outcome</th><th>Mean max-softmax</th><th>Mean entropy</th><th>Mean normalized entropy</th></tr></thead>
                          <tbody>{['correct_predictions', 'incorrect_predictions'].map((key) => (
                            <tr key={key}>
                              <td>{key.replaceAll('_', ' ')}</td>
                              <td>{formatPercent(activeUncertainty[key]?.maximum_softmax_probability?.mean)}</td>
                              <td>{formatNumber(activeUncertainty[key]?.predictive_entropy?.mean)}</td>
                              <td>{formatNumber(activeUncertainty[key]?.normalized_entropy?.mean)}</td>
                            </tr>
                          ))}</tbody>
                        </table>
                      </div>
                      <div className="table-wrap">
                        <table><thead><tr><th>Class</th><th>Support</th><th>Accuracy</th><th>Mean max-softmax</th><th>Entropy</th><th>Normalized entropy</th></tr></thead>
                          <tbody>{(activeUncertainty.classwise || []).map((item) => (
                            <tr key={item.class_name}>
                              <td>{item.class_name}</td><td>{item.support}</td>
                              <td>{formatPercent(item.accuracy)}</td>
                              <td>{formatPercent(item.mean_maximum_softmax_probability)}</td>
                              <td>{formatNumber(item.mean_predictive_entropy)}</td>
                              <td>{formatNumber(item.mean_normalized_entropy)}</td>
                            </tr>
                          ))}</tbody>
                        </table>
                      </div>
                    </>
                  ) : <div className="placeholder">Uncertainty results are unavailable.</div>}
                </article>
              </section>

              <section className="panel">
                <div className="panel-heading"><div><p className="section-kicker">Evaluation context</p><h2>Provenance and limitations</h2></div></div>
                <div className="provenance-grid">
                  <div><span>Run / experiment</span><strong>{activeRun.run_id} / {activeRun.experiment_name}</strong></div>
                  <div><span>Model</span><strong>{activeRun.model_name} ({activeRun.model_id})</strong></div>
                  <div><span>Dataset / split</span><strong>{activeRun.dataset_id} / {activeRun.split_id}</strong></div>
                  <div><span>Dataset source</span><strong>{activeRun.dataset_name} {activeRun.dataset_version}</strong></div>
                  <div><span>Manifest SHA-256</span><strong>{provenance?.split?.current_manifest_sha256 || activeRun.manifest_sha256 || 'N/A'}</strong></div>
                  <div><span>Checkpoint SHA-256</span><strong>{provenance?.checkpoint_sha256 || 'N/A'}</strong></div>
                  <div><span>Normalization SHA-256</span><strong>{provenance?.normalization?.current_sha256 || 'N/A'}</strong></div>
                  <div><span>Artifacts</span><strong>{activeArtifacts.length} registered</strong></div>
                </div>
                <p className="limitation">
                  Spatially separated sample-level split using the 1,280 m proximity-connected component protocol.
                  It is not source-scene-independent and not a contiguous unseen-region holdout.
                  {provenance?.interpretation ? ` ${provenance.interpretation}` : ''}
                </p>
                {provenance?.release_reported_test_metrics && (
                  <p className="limitation">
                    Release-reported metrics are provenance only and are not substituted for this run's evaluated metrics.
                  </p>
                )}
              </section>
            </>
          )}
        </main>
        <footer>GeoConcept-XAI <span>Results are model- and run-scoped</span></footer>
      </div>
    </div>
  )
}

export default App
