import React from 'react'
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
  return (
    <div className="controlBar">
      <button onClick={simRunning ? onStop : onStart}>{simRunning ? 'Stop' : 'Start'}</button>
      <button onClick={onReset}>Reset</button>
      <select onChange={(e) => onSelectScene(e.target.value)}>
        {scenes.map(s => (<option key={s.path} value={s.path}>{s.label}</option>))}
      </select>
    </div>
  )
} 