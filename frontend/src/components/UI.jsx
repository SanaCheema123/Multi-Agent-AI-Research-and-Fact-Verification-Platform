import { useEffect } from 'react'
import { Icon } from './TopNavigation'

export function DemoBanner({ children = 'Frontend demo · illustrative sample data only' }) {
  return <div className="demo-banner"><Icon name="Sparkles" size={15} /><span>{children}</span><span className="demo-banner-tag">PROTOTYPE</span></div>
}

export function PageHeading({ eyebrow = 'RESEARCH INTELLIGENCE', title, subtitle, action }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1>{subtitle && <p>{subtitle}</p>}</div>{action && <div className="heading-action">{action}</div>}</div>
}

export function StatusBadge({ value }) {
  const key = String(value || 'Sample').toLowerCase().replaceAll(' ', '-')
  const icon = key.includes('supported') || key === 'completed' || key === 'ready' || key === 'compatible' ? 'Check' : key.includes('refuted') || key.includes('high') ? 'X' : key.includes('not-enough') || key.includes('unresolved') || key.includes('review') || key.includes('moderate') || key.includes('draft') ? 'CircleHelp' : 'CircleDot'
  return <span className={`status-badge status-${key}`}><Icon name={icon} size={13} />{value}</span>
}

export function StatCard({ label, value, change, icon, tone = 'teal', footnote }) {
  return <article className="stat-card"><div className="stat-top"><span>{label}</span><span className={`stat-icon ${tone}`}><Icon name={icon} size={18} /></span></div><div className="stat-value">{value}</div><div className="stat-foot">{change && <span className="stat-change"><Icon name="TrendingUp" size={13} />{change}</span>}<span>{footnote || 'Illustrative sample'}</span></div></article>
}

export function SectionHeader({ title, description, action }) {
  return <div className="section-header"><div><h2>{title}</h2>{description && <p>{description}</p>}</div>{action}</div>
}

export function ProgressBar({ value, color = 'teal', label }) {
  return <div className="progress-wrap" aria-label={`${label || 'Progress'} ${value}%`}><div className={`progress-track ${color}`}><span style={{ width: `${Math.max(0, Math.min(value, 100))}%` }} /></div>{label && <small>{label}</small>}</div>
}

export function EmptyState({ icon = 'SearchX', title, children }) {
  return <div className="empty-state"><span><Icon name={icon} size={22} /></span><h3>{title}</h3><p>{children}</p></div>
}

export function Modal({ title, eyebrow, onClose, children, wide = false, footer }) {
  useEffect(() => {
    const close = (event) => event.key === 'Escape' && onClose()
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [onClose])
  return <div className="modal-backdrop" role="presentation" onMouseDown={(event) => event.target === event.currentTarget && onClose()}><section className={`modal ${wide ? 'modal-wide' : ''}`} role="dialog" aria-modal="true" aria-label={title}><div className="modal-head"><div>{eyebrow && <div className="eyebrow">{eyebrow}</div>}<h2>{title}</h2></div><button className="icon-button" onClick={onClose} aria-label="Close dialog"><Icon name="X" /></button></div><div className="modal-body">{children}</div>{footer && <div className="modal-footer">{footer}</div>}</section></div>
}

export function FieldLabel({ children, hint }) { return <div className="field-label"><label>{children}</label>{hint && <span>{hint}</span>}</div> }
