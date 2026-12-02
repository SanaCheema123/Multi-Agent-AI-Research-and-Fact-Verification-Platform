import { useEffect, useState } from 'react'
import { Bell, Check, Contrast, RotateCcw, SlidersHorizontal, Sparkles } from 'lucide-react'
import { DemoBanner, PageHeading } from '../components/UI'
import { Icon } from '../components/TopNavigation'

const DEFAULTS = { theme: 'Dark', density: 'Comfortable', notifications: true, showHints: true }
function readPreferences() {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem('research-intelligence-demo-settings') || '{}') } }
  catch { return DEFAULTS }
}

export default function Settings({ onPreferencesChange }) {
  const [prefs, setPrefs] = useState(readPreferences)
  const [saved, setSaved] = useState(false)
  useEffect(() => { localStorage.setItem('research-intelligence-demo-settings', JSON.stringify(prefs)); onPreferencesChange?.(prefs) }, [prefs, onPreferencesChange])
  const update = (key, value) => { setPrefs((current) => ({ ...current, [key]: value })); setSaved(true); window.setTimeout(() => setSaved(false), 1600) }
  const reset = () => { localStorage.removeItem('research-intelligence-demo-settings'); setPrefs(DEFAULTS); setSaved(true) }
  return <>
    <DemoBanner>Frontend-only preferences · saved in this browser only</DemoBanner>
    <PageHeading eyebrow="WORKSPACE PREFERENCES" title="Settings" subtitle="Customize the prototype display. These preferences do not affect backend configuration." action={saved && <span className="saved-indicator"><Check size={14} /> Saved locally</span>} />
    <div className="settings-layout"><div className="settings-main"><section className="panel settings-section"><div className="settings-section-heading"><span className="settings-icon"><Contrast size={18} /></span><div><h2>Appearance</h2><p>Choose how this demonstration interface is displayed.</p></div></div><div className="setting-row"><span><b>Color theme</b><small>Current palette follows the FYP prototype visual identity.</small></span><div className="segmented-control" role="group" aria-label="Choose theme">{['Dark', 'Light'].map((theme) => <button key={theme} className={prefs.theme === theme ? 'selected' : ''} onClick={() => update('theme', theme)}>{theme === 'Dark' ? <Icon name="Moon" size={14} /> : <Icon name="Sun" size={14} />}{theme}</button>)}</div></div><div className="setting-row"><span><b>Layout density</b><small>Adjust spacing around cards and tables.</small></span><div className="segmented-control" role="group" aria-label="Choose layout density">{['Comfortable', 'Compact'].map((density) => <button key={density} className={prefs.density === density ? 'selected' : ''} onClick={() => update('density', density)}>{density}</button>)}</div></div></section>
      <section className="panel settings-section"><div className="settings-section-heading"><span className="settings-icon blue"><Bell size={18} /></span><div><h2>Display preferences</h2><p>Control optional interface elements for your local demo session.</p></div></div><div className="setting-row"><span><b>Sample notification previews</b><small>Show illustrative notifications in the header menu.</small></span><button className={`toggle ${prefs.notifications ? 'on' : ''}`} role="switch" aria-checked={prefs.notifications} onClick={() => update('notifications', !prefs.notifications)}><i /></button></div><div className="setting-row"><span><b>Context hints</b><small>Show explanatory notes that identify sample content.</small></span><button className={`toggle ${prefs.showHints ? 'on' : ''}`} role="switch" aria-checked={prefs.showHints} onClick={() => update('showHints', !prefs.showHints)}><i /></button></div></section>
      <section className="panel settings-section"><div className="settings-section-heading"><span className="settings-icon violet"><SlidersHorizontal size={18} /></span><div><h2>Demo data</h2><p>Sample content is static and cannot be connected to live services here.</p></div></div><div className="setting-row"><span><b>Reset local preferences</b><small>Restore the default theme, spacing, and display toggles.</small></span><button className="button button-secondary" onClick={reset}><RotateCcw size={14} /> Reset preferences</button></div></section></div>
      <aside className="panel about-card"><div className="about-logo"><span><Sparkles size={22} /></span><div><b>RESEARCH<br />INTELLIGENCE</b><small>FYP FRONTEND PROTOTYPE</small></div></div><span className="sample-pill">STANDALONE UI</span><h3>About this project</h3><p>A user-interface prototype for a multi-agent AI research and fact-verification platform.</p><div className="about-facts"><div><span>Prototype version</span><b>1.0.0</b></div><div><span>Application mode</span><b>Frontend only</b></div><div><span>Backend connection</span><b className="text-green">None</b></div><div><span>Sample data</span><b>Illustrative</b></div></div><div className="about-disclaimer"><Icon name="ShieldCheck" size={15} /> This website does not call models, APIs, databases, or the existing research application.</div></aside></div>
  </>
}
