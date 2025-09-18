import React, { useEffect, useMemo, useState } from 'react'
import { VideoCanvas } from '../components/VideoCanvas'
import { ControlBar } from '../components/ControlBar'
import { JointsPanel } from '../components/JointsPanel'
import { useWebSocket } from '../ws/useWebSocket'
import { api } from '../api/client'
import type { Joint, SceneInfo, Meta } from '../api/types'

export const App: React.FC = () => {
  const [meta, setMeta] = useState<Meta | null>(null)
  const [scenes, setScenes] = useState<SceneInfo[]>([])
  const [joints, setJoints] = useState<Joint[]>([])
  const wsUrl = meta?.ws_url || 'ws://127.0.0.1:8765'
  const { send, readyState } = useWebSocket(wsUrl)

  useEffect(() => {
    api.getMeta().then(setMeta).catch(() => setMeta({ ws_url: 'ws://127.0.0.1:8765', fps: 60 }))
    api.getScenes().then(setScenes).catch(() => setScenes([]))
  }, [])

  // Poll joints at ~fps (fallback 20Hz if unknown)
  useEffect(() => {
    let timer: number | undefined
    const poll = async () => {
      try { setJoints(await api.getJoints()) } catch {}
    }
    poll()
    const interval = Math.max(5, Math.floor(1000 / Math.max(1, meta?.fps || 20)))
    timer = window.setInterval(poll, interval)
    return () => { if (timer) window.clearInterval(timer) }
  }, [meta?.fps])

  return (
    <div className="root">
      <img className="video" src={api.videoUrl} alt="stream" draggable={false} />
      <canvas id="overlay" className="overlay" />
      <div className="jointsPanel">
        <JointsPanel joints={joints} onSetJoint={(index, value) => send('SET_JOINT', { index, value })} onHilite={(jointIndex) => send('HILITE', { jointIndex })} />
      </div>
      <ControlBar
        scenes={scenes}
        simRunning={false}
        onStart={() => send('SIM_START')}
        onStop={() => send('SIM_STOP')}
        onReset={() => send('SIM_RESET')}
        onSelectScene={(path) => send('SET_SCENE', { path })}
      />
      <VideoCanvas onDown={(rx, ry, button) => send('DOWN', { rx, ry, button })}
                   onUp={() => send('UP')}
                   onMove={(dx, dy) => send('MOVE', { dx, dy })}
                   onZoom={(delta) => send('ZOOM', { delta })}
                   attachToCanvasId="overlay" />
    </div>
  )
} 