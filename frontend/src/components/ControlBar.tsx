import React, { useEffect, useMemo, useRef, useState } from 'react'
import type { SceneInfo } from '../api/types'

type Props = {
  scenes: SceneInfo[]
  simRunning: boolean
  onStart: () => void
  onStop: () => void
  onReset: () => void
  onSelectScene: (path: string) => void
}

export const ControlBar: React.FC<Props> = ({ scenes, simRunning, onStart, onStop, onReset, onSelectScene }) => {
  const [customScenes, setCustomScenes] = useState<SceneInfo[]>([])
  const [showCustomPicker, setShowCustomPicker] = useState(false)
  const [uploadedXmls, setUploadedXmls] = useState<SceneInfo[] | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    (async () => {
      try {
        const api = (await import('../api/client')).api
        const list = await api.getCustomScenes()
        const mapped = list.map(s => ({ label: `CUSTOM SCENES/${s.label}`, path: s.path }))
        setCustomScenes(mapped)
      } catch {}
    })()
  }, [])

  const grouped = useMemo(() => {
    const builtins = scenes.filter(s => !s.label.startsWith('CUSTOM SCENES/'))
    const customs = customScenes
    return { builtins, customs }
  }, [scenes, customScenes])

  const onClickAddCustom = () => {
    setShowCustomPicker(true)
    fileInputRef.current?.click()
  }

  const onFolderChosen: React.ChangeEventHandler<HTMLInputElement> = async (e) => {
    const files = Array.from(e.target.files || [])
    if (!files.length) { setShowCustomPicker(false); setUploadedXmls(null); return }
    const rels: string[] = []
    const form = new FormData()
    for (const f of files) {
      const rel = (f as any).webkitRelativePath || f.name
      rels.push(rel)
      form.append('files', f, f.name)
    }
    form.append('manifest', JSON.stringify({ relativePaths: rels }))
    try {
      const res = await (await import('../api/client')).api.uploadCustomFolder(form)
      if (res.ok) {
        setUploadedXmls(res.xmls)
      } else {
        setShowCustomPicker(false)
        setUploadedXmls(null)
      }
    } catch {
      setShowCustomPicker(false)
      setUploadedXmls(null)
    }
  }

  const onConfirmSetScene = (path: string) => {
    onSelectScene(path)
    const label = `CUSTOM SCENES/${path.split('/').slice(-2).join('/')}`
    setCustomScenes(prev => {
      const exists = prev.some(p => p.path === path)
      return exists ? prev : [...prev, { label, path }]
    })
    setShowCustomPicker(false)
    setUploadedXmls(null)
  }

  return (
    <div className="controlBar">
      <button onClick={simRunning ? onStop : onStart}>{simRunning ? 'Pause' : 'Start'}</button>
      <button onClick={onReset}>Reset</button>
      <select onChange={(e) => onSelectScene(e.target.value)}>
        <optgroup label="BUILT-IN SCENES">
          {grouped.builtins.map(s => (<option key={s.path} value={s.path}>{s.label}</option>))}
        </optgroup>
        {grouped.customs.length > 0 && (
          <optgroup label="CUSTOM SCENES">
            {grouped.customs.map(s => (<option key={s.path} value={s.path}>{s.label}</option>))}
          </optgroup>
        )}
      </select>
      <button onClick={onClickAddCustom}>Add Custom</button>
      <input
        ref={(el) => { fileInputRef.current = el; if (el) { try { el.setAttribute('webkitdirectory', ''); el.setAttribute('directory', ''); } catch {} } }}
        type="file"
        style={{ display: 'none' }}
        onChange={onFolderChosen as any}
        multiple={true}
      />

      {showCustomPicker && (
        <div style={{ display: 'inline-block', marginLeft: 8, background: 'rgba(0,0,0,0.5)', padding: 8, borderRadius: 6 }}>
          {uploadedXmls ? (
            <div style={{ color: '#fff' }}>
              <div style={{ fontWeight: 600, marginBottom: 4 }}>Select XML to set as scene</div>
              <div style={{ maxHeight: 200, overflow: 'auto' }}>
                {uploadedXmls.map(x => (
                  <label key={x.path} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
                    <input type="checkbox" onChange={(ev) => { if (ev.target.checked) onConfirmSetScene(x.path) }} />
                    <span>{x.label}</span>
                  </label>
                ))}
              </div>
            </div>
          ) : null}
        </div>
      )}
    </div>
  )
} 