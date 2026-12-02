import { useCallback, useState } from 'react'
import { Check, X } from 'lucide-react'
import TopNavigation from './components/TopNavigation'
import { Icon } from './components/TopNavigation'
import { navItems } from './data/mockData'
import Overview from './pages/Overview'
import NewResearch from './pages/NewResearch'
import Workflow from './pages/Workflow'
import Evidence from './pages/Evidence'
import Verification from './pages/Verification'
import Contradictions from './pages/Contradictions'
import Evaluation from './pages/Evaluation'
import Reports from './pages/Reports'
import Settings from './pages/Settings'

const DEFAULT_PREFERENCES = { theme: 'Dark', density: 'Comfortable', notifications: true, showHints: true }
function loadPreferences() {
  try { return { ...DEFAULT_PREFERENCES, ...JSON.parse(localStorage.getItem('research-intelligence-demo-settings') || '{}') } }
  catch { return DEFAULT_PREFERENCES }
}

export default function App() {
  const [page, setPage] = useState('overview')
  const [search, setSearch] = useState('')
  const [demoRun, setDemoRun] = useState(null)
  const [workflowStep, setWorkflowStep] = useState(0)
  const [preferences, setPreferences] = useState(loadPreferences)
  const [toast, setToast] = useState('')
  const navigate = useCallback((next) => { setPage(next); setSearch(''); window.scrollTo({ top: 0, behavior: 'smooth' }) }, [])
  const setPreferencesStable = useCallback((next) => setPreferences(next), [])

  const startDemo = (run) => {
    setDemoRun({ ...run, id: `DEMO-${Date.now().toString().slice(-5)}` })
    setWorkflowStep(0)
    setToast('Sample run created in frontend state. No research service was called.')
    window.setTimeout(() => setToast(''), 4200)
    navigate('workflow')
  }

  const pages = {
    overview: <Overview onNavigate={navigate} globalSearch={search} />,
    'new-research': <NewResearch onStart={startDemo} globalSearch={search} />,
    workflow: <Workflow demoRun={demoRun} step={workflowStep} setStep={setWorkflowStep} onNavigate={navigate} />,
    evidence: <Evidence globalSearch={search} />,
    verification: <Verification globalSearch={search} />,
    contradictions: <Contradictions />,
    evaluation: <Evaluation />,
    reports: <Reports globalSearch={search} />,
    settings: <Settings onPreferencesChange={setPreferencesStable} />,
  }

  return <div className={`app-shell ${preferences.density === 'Compact' ? 'density-compact' : ''}`} data-theme={preferences.theme.toLowerCase()} data-show-hints={preferences.showHints}>
    <TopNavigation page={page} onNavigate={navigate} search={search} onSearch={setSearch} notifications={preferences.notifications} />
    <main className="main-content"><div className="content-wrap"><div className="page-transition" key={page}>{pages[page] || pages.overview}</div><footer className="app-footer"><span><span className="footer-brand-mark"><Icon name="Orbit" size={14} /></span> Research Intelligence <i>·</i> Standalone FYP frontend prototype</span><span><span className="footer-dot" /> Demo content only <i>·</i> Not connected to backend</span><span>UI v1.0.0</span></footer></div></main>
    {toast && <div className="toast" role="status"><span><Check size={15} /></span>{toast}<button aria-label="Dismiss notification" onClick={() => setToast('')}><X size={15} /></button></div>}
  </div>
}
