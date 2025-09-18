import React from 'react'
import type { Joint } from '../api/types'

type Props = {
  joints: Joint[]
  onSetJoint: (index: number, value: number) => void
  onHilite: (jointIndex: number) => void
}

export const JointsPanel: React.FC<Props> = ({ joints, onSetJoint, onHilite }) => {
  const targets = joints.filter(j => j.type === 'hinge' || j.type === 'slide')
  return (
    <div id="jointsPanel" className="jointsPanelInner">
      {targets.map(j => (
        <div className="sliderRow" key={j.index}>
          <div className="label" title="Highlight this joint body" onClick={() => onHilite(j.index)}>{j.name}</div>
          <div className="mono">{j.type}</div>
          <input type="range"
                 min={Number.isFinite(j.lower) ? j.lower : -Math.PI}
                 max={Number.isFinite(j.upper) ? j.upper : Math.PI}
                 step={((j.upper - j.lower) / 200) || 0.001}
                 value={typeof j.current === 'number' ? j.current : j.lower}
                 onChange={(e) => onSetJoint(j.index, parseFloat(e.target.value))} />
          <div className="mono">{typeof j.current === 'number' ? j.current.toFixed(4) : ''}</div>
        </div>
      ))}
    </div>
  )
} 