import { useState } from 'react'
import { ArrowRight, BookOpen, Check, CircleHelp, Clock3, FlaskConical, Layers, List, Sparkles } from 'lucide-react'
import { DemoBanner, FieldLabel, PageHeading } from '../components/UI'
import { Icon } from '../components/TopNavigation'

const examples = [
  'Does vitamin D supplementation reduce fracture risk in older adults?',
  'How is sleep duration associated with cognitive performance?',
  'Do indoor air filtration systems improve respiratory outcomes?',
]

export default function NewResearch({ onStart, globalSearch }) {
  const [question, setQuestion] = useState('')
  const [mode, setMode] = useState('Evidence review')
  const [sourceScope, setSourceScope] = useState('All sample sources')
  const [depth, setDepth] = useState('Balanced')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [submitted, setSubmitted] = useState(false)
  const [checked, setChecked] = useState(false)

  const submit = (event) => {
    event.preventDefault()
    setChecked(true)
    if (question.trim().length < 18) {
      setError('Add a research question with at least 18 characters.')
      return
    }
    setError('')
    setLoading(true)
    window.setTimeout(() => {
      setLoading(false)
      setSubmitted(true)
      onStart({ question: question.trim(), mode, sourceScope, depth })
    }, 1100)
  }

  return <>
    <DemoBanner>Frontend demo · sample execution only · no backend is connected</DemoBanner>
    <PageHeading eyebrow="RESEARCH WORKSPACE" title="Start a research demo" subtitle="Explore how a question could move through a multi-agent research workflow." />
    <div className="new-research-layout">
      <form className="panel research-form" onSubmit={submit} noValidate>
        <div className="form-section-title"><span className="form-section-icon"><Sparkles size={18} /></span><div><h2>Research question</h2><p>Write one clear question to create a simulated run.</p></div></div>
        <FieldLabel hint={`${question.length}/500`}>Your question</FieldLabel>
        <textarea className={`question-input ${checked && error ? 'field-error' : ''}`} value={question} maxLength={500} onChange={(event) => { setQuestion(event.target.value); setError(''); setSubmitted(false) }} placeholder="e.g. Does vitamin D supplementation reduce fracture risk in older adults?" aria-describedby="question-help question-error" />
        <div className="input-help" id="question-help"><span><CircleHelp size={14} /> Keep the scope specific and evidence-focused.</span><span>18–500 characters</span></div>
        {checked && error && <div className="field-error-text" id="question-error" role="alert"><Icon name="CircleAlert" size={15} />{error}</div>}
        <div className="examples-label">Try an example</div><div className="example-chips">{examples.filter((item) => item.toLowerCase().includes(globalSearch.toLowerCase()) || !globalSearch).map((item) => <button type="button" key={item} className="example-chip" onClick={() => { setQuestion(item); setError(''); setSubmitted(false) }}>{item}<ArrowRight size={13} /></button>)}</div>
        <div className="form-divider" />
        <div className="form-section-title compact"><span className="form-section-icon blue"><Layers size={17} /></span><div><h2>Demo configuration</h2><p>These selections are local UI state and do not change a real run.</p></div></div>
        <div className="configuration-grid"><div className="field-group"><FieldLabel>Research mode</FieldLabel><select value={mode} onChange={(event) => setMode(event.target.value)}><option>Evidence review</option><option>Claim verification</option><option>Exploratory analysis</option></select></div><div className="field-group"><FieldLabel>Sample source scope</FieldLabel><select value={sourceScope} onChange={(event) => setSourceScope(event.target.value)}><option>All sample sources</option><option>Clinical studies</option><option>Review articles</option><option>Recent sample sources</option></select></div><div className="field-group"><FieldLabel>Workflow depth</FieldLabel><select value={depth} onChange={(event) => setDepth(event.target.value)}><option>Balanced</option><option>Quick overview</option><option>Detailed review</option></select></div><div className="configuration-note"><List size={16} /><span><b>Illustrative controls</b><small>Settings are shown for demonstration; no retrieval takes place.</small></span></div></div>
        <div className="form-actions"><span className="privacy-note"><Icon name="LockKeyhole" size={14} /> Stays in this browser session</span><button className="button button-primary button-submit" type="submit" disabled={loading}>{loading ? <><span className="spinner" /> Preparing demo…</> : submitted ? <><Check size={16} /> Demo started</> : <><FlaskConical size={16} /> Start sample research <ArrowRight size={15} /></>}</button></div>
      </form>
      <aside className="research-aside">
        <section className="panel demo-steps"><div className="aside-card-heading"><span className="aside-icon teal"><Sparkles size={17} /></span><div><span className="sample-pill">SIMULATED</span><h3>What happens next</h3></div></div><p>Your submission creates a local demonstration run. No research services or AI models are called.</p><div className="mini-steps">{['Question added to demo state', 'Illustrative stages become available', 'Sample report preview is ready'].map((text, index) => <div key={text} className="mini-step"><span>{index + 1}</span><b>{text}</b>{index === 0 && <Check size={14} className="check-muted" />}</div>)}</div><div className="aside-footnote"><Clock3 size={14} /> A short UI animation will play before the demo view opens.</div></section>
        <section className="panel research-tip"><div className="tip-top"><BookOpen size={17} /><span>QUESTION DESIGN TIP</span></div><h3>Be precise about the population and outcome.</h3><p>Focused questions make evidence scope easier to inspect. This tip is static demonstration content.</p><button type="button" className="text-button" onClick={() => setQuestion(examples[0])}>Use the sample question <ArrowRight size={14} /></button></section>
        <div className="standalone-note"><span className="status-dot" />Standalone frontend prototype <small>Not connected to the research backend</small></div>
      </aside>
    </div>
  </>
}
