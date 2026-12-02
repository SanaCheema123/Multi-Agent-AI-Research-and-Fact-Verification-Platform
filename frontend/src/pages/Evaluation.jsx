import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { AlertCircle, BarChart3, CircleHelp, Info } from 'lucide-react'
import { confusionMatrix, evaluationData } from '../data/mockData'
import { DemoBanner, PageHeading, SectionHeader, StatCard } from '../components/UI'

const matrixColors = [
  ['#123c42', '#263449', '#263449'],
  ['#263449', '#123c42', '#263449'],
  ['#263449', '#263449', '#123c42'],
]

export default function Evaluation() {
  const [dataset, setDataset] = useState('Sample benchmark A')
  const [metric, setMetric] = useState('Accuracy')
  const selectedData = dataset === 'Sample benchmark A'
    ? evaluationData
    : evaluationData.map((item) => ({
      ...item,
      accuracy: Math.max(0, item.accuracy - 5),
      f1: Math.max(0, item.f1 - 4),
      precision: Math.max(0, item.precision - 3),
      recall: Math.max(0, item.recall - 6),
    }))
  const matrixValues = dataset === 'Sample benchmark A'
    ? confusionMatrix
    : [
      { actual: 'Supported', values: [22, 3, 5] },
      { actual: 'Refuted', values: [4, 18, 8] },
      { actual: 'Not enough info', values: [6, 5, 17] },
    ]
  const key = metric === 'Macro-F1' ? 'f1' : metric.toLowerCase()

  return <>
    <DemoBanner>Illustrative UI data — not live evaluation results.</DemoBanner>
    <PageHeading eyebrow="MODEL EVALUATION" title="Evaluation overview" subtitle="Explore an illustrative benchmark dashboard. These values are fabricated for this frontend demo." action={<span className="sample-pill"><BarChart3 size={14} /> DEMO METRICS</span>} />
    <div className="evaluation-warning"><AlertCircle size={17} /><span><b>Illustrative UI data — not live evaluation results.</b><small>None of the metrics shown on this page are measured project results.</small></span></div>
    <div className="stats-grid evaluation-stats">
      <StatCard label="Accuracy" value="82.0%" icon="Target" footnote="Illustrative sample" />
      <StatCard label="Macro-F1" value="0.80" icon="Gauge" tone="blue" footnote="Illustrative sample" />
      <StatCard label="Precision" value="84.0%" icon="Crosshair" tone="violet" footnote="Illustrative sample" />
      <StatCard label="Recall" value="77.0%" icon="ScanLine" tone="green" footnote="Illustrative sample" />
    </div>
    <div className="dashboard-grid evaluation-grid">
      <section className="panel eval-chart-panel">
        <SectionHeader title="Performance comparison" description="Fabricated model comparison · percentage scale" action={<div className="toolbar-select"><BarChart3 size={14} /><select value={metric} onChange={(event) => setMetric(event.target.value)} aria-label="Select evaluation metric"><option>Accuracy</option><option>Macro-F1</option><option>Precision</option><option>Recall</option></select></div>} />
        <div className="chart-legend"><span><i className="legend-dot teal-dot" /> {metric}</span></div>
        <div className="chart-box tall"><ResponsiveContainer width="100%" height="100%"><BarChart data={selectedData} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}><CartesianGrid stroke="#263449" strokeDasharray="3 5" vertical={false} /><XAxis dataKey="name" tick={{ fill: '#8795aa', fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis domain={[0, 100]} tick={{ fill: '#718198', fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip formatter={(value) => [`${value}%`, metric]} contentStyle={{ background: '#111c2d', border: '1px solid #334155', borderRadius: 10, color: '#f1f5f9' }} /><Bar dataKey={key} name={metric} radius={[6, 6, 0, 0]} maxBarSize={46}>{selectedData.map((entry, index) => <Cell key={entry.name} fill={index === selectedData.length - 1 ? '#14b8a6' : '#3b516d'} />)}</Bar></BarChart></ResponsiveContainer></div>
        <div className="chart-note"><span><Info size={13} /> Sample comparison only</span><span>{dataset}</span></div>
      </section>
      <section className="panel matrix-panel">
        <SectionHeader title="Confusion matrix" description="Illustrative sample counts" action={<select value={dataset} onChange={(event) => setDataset(event.target.value)} aria-label="Select sample dataset"><option>Sample benchmark A</option><option>Sample benchmark B</option></select>} />
        <div className="matrix-axis-label">PREDICTED LABEL</div>
        <div className="matrix-wrap"><div className="matrix-y-label">ACTUAL</div><div className="matrix-table-wrap"><div className="matrix-col-labels"><span>Supported</span><span>Refuted</span><span>Not enough info</span></div><div className="matrix-table">{matrixValues.map((row, rowIndex) => <div className="matrix-row" key={row.actual}><span className="matrix-row-label">{row.actual}</span>{row.values.map((value, colIndex) => <span key={colIndex} className="matrix-cell" style={{ background: matrixColors[rowIndex][colIndex] }}>{value}</span>)}</div>)}</div></div></div>
        <div className="matrix-key"><span><i className="legend-dot teal-dot" /> Diagonal: illustrative correct</span><span>Sample n = 88</span></div>
      </section>
    </div>
    <section className="panel eval-summary">
      <SectionHeader title="Evaluation summary" description="Sample interpretation for dashboard demonstration" />
      <div className="summary-columns"><div><span className="summary-icon teal"><CircleHelp size={16} /></span><b>Dataset comparison</b><p>Profile D is shown with the highest sample accuracy in this mock dataset. No real benchmark was executed.</p></div><div><span className="summary-icon blue"><Info size={16} /></span><b>Metric interpretation</b><p>Macro-F1, precision, recall, and accuracy are displayed as interface examples only.</p></div><div><span className="summary-icon amber"><AlertCircle size={16} /></span><b>Use with care</b><p>Do not cite or report these values as experimental outcomes from the FYP system.</p></div></div>
      <div className="evaluation-footer"><span>Illustrative model: Profile D · demo record</span><span>Dataset selector: {dataset}</span><button className="text-button" onClick={() => { setMetric('Accuracy'); setDataset('Sample benchmark A') }}><BarChart3 size={14} /> Reset view</button></div>
    </section>
  </>
}
