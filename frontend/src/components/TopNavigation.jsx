import { useEffect, useRef, useState } from 'react'
import * as Icons from 'lucide-react'
import { navItems } from '../data/mockData'

const Icon = ({ name, size = 18, ...props }) => {
  const Component = Icons[name] || Icons.Circle
  return <Component size={size} strokeWidth={1.8} aria-hidden="true" {...props} />
}

export { Icon }

export default function TopNavigation({ page, onNavigate, search, onSearch, notifications = true }) {
  const [menu, setMenu] = useState('')
  const [searchOpen, setSearchOpen] = useState(false)
  const searchInput = useRef(null)
  useEffect(() => { if (searchOpen) searchInput.current?.focus() }, [searchOpen])
  useEffect(() => {
    const shortcut = (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        setSearchOpen(true)
      }
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  }, [])
  return (
    <header className="app-header">
      <div className="header-main">
        <button className="brand-lockup" onClick={() => onNavigate('overview')} aria-label="Research Intelligence overview">
          <span className="brand-mark"><Icon name="Orbit" size={22} /></span>
          <span className="brand-copy"><strong>RESEARCH <em>INTELLIGENCE</em></strong><small>Multi-Agent AI Research &amp; Fact Verification</small></span>
        </button>
        <div className="header-actions">
          <div className={`global-search ${searchOpen ? 'open' : ''}`} onClick={() => setSearchOpen(true)}><Icon name="Search" size={16} /><input ref={searchInput} value={search} onChange={(event) => onSearch(event.target.value)} placeholder="Search this demo…" aria-label="Search sample data" /><kbd>⌘ K</kbd>{searchOpen && <button className="search-close" onClick={(event) => { event.stopPropagation(); onSearch(''); setSearchOpen(false) }} aria-label="Close search"><Icon name="X" size={14} /></button>}</div>
          {notifications && <div className="menu-anchor">
            <button className="icon-button notification-button" onClick={() => setMenu(menu === 'notifications' ? '' : 'notifications')} aria-label="Sample notifications" aria-expanded={menu === 'notifications'}><Icon name="Bell" /><span className="notification-dot" /></button>
            {menu === 'notifications' && <div className="popover notification-popover"><div className="popover-heading"><strong>Notifications</strong><span className="sample-pill">SAMPLE</span></div><p className="notification-item"><span className="notification-symbol teal"><Icon name="Check" size={15} /></span><span><b>Demo report ready</b><small>Vitamin D and fracture prevention · 18m</small></span></p><p className="notification-item"><span className="notification-symbol amber"><Icon name="GitCompareArrows" size={15} /></span><span><b>Scope review suggested</b><small>Illustrative conflict CON-014 · 1h</small></span></p><button className="text-button" onClick={() => setMenu('')}>Dismiss</button></div>}
          </div>}
          <div className="menu-anchor">
            <button className="profile-button" onClick={() => setMenu(menu === 'profile' ? '' : 'profile')} aria-expanded={menu === 'profile'}><span className="avatar">RI</span><span className="profile-copy"><b>Demo workspace</b><small>Prototype account</small></span><Icon name="ChevronDown" size={15} /></button>
            {menu === 'profile' && <div className="popover profile-popover"><div className="profile-menu-label">FRONTEND PROTOTYPE</div><button onClick={() => { setMenu(''); onNavigate('settings') }}><Icon name="Settings2" size={16} /> Workspace preferences</button><button onClick={() => { setMenu(''); onNavigate('overview') }}><Icon name="CircleHelp" size={16} /> About this demo</button></div>}
          </div>
        </div>
      </div>
      <nav className="top-nav" aria-label="Primary navigation">
        <div className="nav-scroll">{navItems.map((item) => <button key={item.id} className={`nav-item ${page === item.id ? 'active' : ''}`} onClick={() => onNavigate(item.id)} aria-current={page === item.id ? 'page' : undefined}><Icon name={item.icon} size={16} /><span>{item.label}</span></button>)}</div>
      </nav>
    </header>
  )
}
