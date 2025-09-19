import { useEffect, useRef, useState } from 'react'

export function useWebSocket(url: string, onBinary?: (data: ArrayBuffer) => void) {
  const wsRef = useRef<WebSocket | null>(null)
  const [readyState, setReadyState] = useState<number>(WebSocket.CLOSED)

  useEffect(() => {
    let alive = true
    const ws = new WebSocket(url)
    ws.binaryType = 'arraybuffer'
    wsRef.current = ws
    setReadyState(ws.readyState)

    ws.addEventListener('open', () => alive && setReadyState(ws.readyState))
    ws.addEventListener('close', () => alive && setReadyState(ws.readyState))
    ws.addEventListener('error', () => alive && setReadyState(ws.readyState))
    ws.addEventListener('message', (ev) => {
      const data = ev.data
      if (data instanceof ArrayBuffer) {
        onBinary && onBinary(data)
      } else if (data instanceof Blob) {
        data.arrayBuffer().then((buf) => { if (alive) onBinary && onBinary(buf) }).catch(() => {})
      }
    })

    return () => { alive = false; ws.close() }
  }, [url, onBinary])

  const send = (type: string, payload: any = {}) => {
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type, payload }))
  }

  return { send, readyState, wsRef }
} 