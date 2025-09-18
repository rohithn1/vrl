import { useEffect, useMemo, useRef, useState } from 'react'

export function useWebSocket(url: string) {
  const wsRef = useRef<WebSocket | null>(null)
  const [readyState, setReadyState] = useState<number>(WebSocket.CLOSED)

  useEffect(() => {
    let alive = true
    const ws = new WebSocket(url)
    wsRef.current = ws
    setReadyState(ws.readyState)

    ws.addEventListener('open', () => alive && setReadyState(ws.readyState))
    ws.addEventListener('close', () => alive && setReadyState(ws.readyState))
    ws.addEventListener('error', () => alive && setReadyState(ws.readyState))

    return () => { alive = false; ws.close() }
  }, [url])

  const send = (type: string, payload: any = {}) => {
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type, payload }))
  }

  return { send, readyState, wsRef }
} 