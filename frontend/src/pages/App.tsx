import React, { useCallback, useEffect, useRef, useState } from 'react'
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
  const [simRunning, setSimRunning] = useState<boolean>(false)
  const wsUrl = meta?.ws_url || 'ws://127.0.0.1:8765'
  const videoCanvasRef = useRef<HTMLCanvasElement | null>(null)

  const onBinary = useCallback((buf: ArrayBuffer) => {
    const view = new DataView(buf)
    if (view.byteLength < 16) return
    const w = view.getUint32(0, true)
    const h = view.getUint32(4, true)
    const c = view.getUint32(8, true)
    // const frameId = view.getUint32(12, true)
    const canvas = videoCanvasRef.current
    if (!canvas) return
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w; canvas.height = h
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const pixels = new Uint8ClampedArray(buf, 16)

    let imageData: ImageData | null = null
    if (c === 3) {
      if (pixels.byteLength < w * h * 3) return
      const rgba = new Uint8ClampedArray(w * h * 4)
      for (let i = 0, j = 0; i < pixels.length; i += 3, j += 4) {
        rgba[j] = pixels[i]
        rgba[j + 1] = pixels[i + 1]
        rgba[j + 2] = pixels[i + 2]
        rgba[j + 3] = 255
      }
      imageData = new ImageData(rgba, w, h)
    } else if (c === 4) {
      if (pixels.byteLength < w * h * 4) return
      imageData = new ImageData(pixels, w, h)
    } else {
      return
    }

    ctx.putImageData(imageData, 0, 0)
  }, [])

  const { send } = useWebSocket(wsUrl, onBinary)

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
      <canvas ref={videoCanvasRef} className="video" />
      <canvas id="overlay" className="overlay" />
      <div className="simControls">
        <ControlBar
          scenes={scenes}
          simRunning={simRunning}
          onStart={() => { send('SIM_START'); setSimRunning(true) }}
          onStop={() => { send('SIM_STOP'); setSimRunning(false) }}
          onReset={() => { send('SIM_RESET'); setSimRunning(false) }}
          onSelectScene={(path) => { send('SET_SCENE', { path }); setSimRunning(false) }}
        />
        <div className="jointsPanel">
          <JointsPanel joints={joints} onSetJoint={(index, value) => send('SET_JOINT', { index, value })} onHilite={(jointIndex) => send('HILITE', { jointIndex })} />
        </div>
      </div>
      <VideoCanvas onDown={(rx, ry, button) => send('DOWN', { rx, ry, button })}
                   onUp={() => send('UP')}
                   onMove={(dx, dy) => send('MOVE', { dx, dy })}
                   onZoom={(delta) => send('ZOOM', { delta })}
                   attachToCanvasId="overlay" />
    </div>
  )
} 