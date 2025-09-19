import React, { useEffect, useRef } from 'react'

type Props = {
  attachToCanvasId: string
  onDown: (rx: number, ry: number, button: number) => void
  onUp: () => void
  onMove: (dx: number, dy: number) => void
  onZoom: (delta: number) => void
}

export const VideoCanvas: React.FC<Props> = ({ attachToCanvasId, onDown, onUp, onMove, onZoom }) => {
  const lastPos = useRef<{ x: number, y: number } | null>(null)
  const pinchStart = useRef<number | null>(null)

  useEffect(() => {
    const canvas = document.getElementById(attachToCanvasId) as HTMLCanvasElement | null
    const visEl = document.querySelector('canvas.video') as HTMLCanvasElement | null
    if (!canvas || !visEl) return

    const ctx = canvas.getContext('2d')

    const resize = () => {
      canvas.width = window.innerWidth
      canvas.height = window.innerHeight
    }
    resize()
    window.addEventListener('resize', resize)

    const relXY = (clientX: number, clientY: number) => {
      const rect = visEl.getBoundingClientRect()
      const iw = (visEl as HTMLCanvasElement).width || rect.width
      const ih = (visEl as HTMLCanvasElement).height || rect.height
      const vw = rect.width
      const vh = rect.height
      const fit = (getComputedStyle(visEl).objectFit || 'cover').toLowerCase()
      const scale = (fit === 'cover') ? Math.max(vw / iw, vh / ih) : Math.min(vw / iw, vh / ih)
      const dispW = iw * scale
      const dispH = ih * scale
      const offX = (vw - dispW) * 0.5
      const offY = (vh - dispH) * 0.5
      const px = (clientX - rect.left) - offX
      const py = (clientY - rect.top) - offY
      const u = Math.max(0, Math.min(1, px / dispW))
      const v = Math.max(0, Math.min(1, py / dispH))
      return [u, v] as const
    }

    const onMouseDown = (e: MouseEvent) => {
      lastPos.current = { x: e.clientX, y: e.clientY }
      const [rx, ry] = relXY(e.clientX, e.clientY)
      onDown(rx, ry, e.button)
      e.preventDefault()
    }
    const onMouseUp = (e: MouseEvent) => { lastPos.current = null; onUp(); e.preventDefault() }
    const onMouseLeave = (e: MouseEvent) => { lastPos.current = null; onUp(); e.preventDefault() }
    const onMouseMove = (e: MouseEvent) => {
      if (!lastPos.current) return
      const dx = e.clientX - lastPos.current.x
      const dy = e.clientY - lastPos.current.y
      lastPos.current = { x: e.clientX, y: e.clientY }
      onMove(dx, dy)
      e.preventDefault()
    }

    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      let delta = e.deltaY || 0
      if (e.deltaMode === 1) delta *= 16
      else if (e.deltaMode === 2) delta *= 120
      if (e.ctrlKey) delta *= 2.0
      onZoom(delta)
    }

    const onTouchStart = (e: TouchEvent) => {
      if (e.touches.length === 1) {
        lastPos.current = { x: e.touches[0].clientX, y: e.touches[0].clientY }
        const [rx, ry] = relXY(lastPos.current.x, lastPos.current.y)
        onDown(rx, ry, 0)
        pinchStart.current = null
      } else if (e.touches.length === 2) {
        lastPos.current = null
        const dx = e.touches[1].clientX - e.touches[0].clientX
        const dy = e.touches[1].clientY - e.touches[0].clientY
        pinchStart.current = Math.hypot(dx, dy)
      }
      e.preventDefault()
    }
    const onTouchEnd = (e: TouchEvent) => { if (e.touches.length === 0) lastPos.current = null; if (e.touches.length < 2) pinchStart.current = null; onUp(); e.preventDefault() }
    const onTouchMove = (e: TouchEvent) => {
      if (e.touches.length === 2) {
        const dx = e.touches[1].clientX - e.touches[0].clientX
        const dy = e.touches[1].clientY - e.touches[0].clientY
        const dist = Math.hypot(dx, dy)
        if (pinchStart.current != null) {
          const delta = (pinchStart.current - dist) * 2.0
          onZoom(delta)
        }
        pinchStart.current = dist
      } else if (e.touches.length === 1 && lastPos.current) {
        const dx = e.touches[0].clientX - lastPos.current.x
        const dy = e.touches[0].clientY - lastPos.current.y
        lastPos.current = { x: e.touches[0].clientX, y: e.touches[0].clientY }
        onMove(dx, dy)
      }
      e.preventDefault()
    }

    canvas.addEventListener('mousedown', onMouseDown)
    canvas.addEventListener('mouseup', onMouseUp)
    canvas.addEventListener('mouseleave', onMouseLeave)
    canvas.addEventListener('mousemove', onMouseMove)
    window.addEventListener('wheel', onWheel, { passive: false })
    canvas.addEventListener('touchstart', onTouchStart, { passive: false })
    canvas.addEventListener('touchend', onTouchEnd, { passive: false })
    canvas.addEventListener('touchmove', onTouchMove, { passive: false })

    return () => {
      window.removeEventListener('resize', resize)
      canvas.removeEventListener('mousedown', onMouseDown)
      canvas.removeEventListener('mouseup', onMouseUp)
      canvas.removeEventListener('mouseleave', onMouseLeave)
      canvas.removeEventListener('mousemove', onMouseMove)
      window.removeEventListener('wheel', onWheel)
      canvas.removeEventListener('touchstart', onTouchStart)
      canvas.removeEventListener('touchend', onTouchEnd)
      canvas.removeEventListener('touchmove', onTouchMove)
    }
  }, [attachToCanvasId, onDown, onUp, onMove, onZoom])

  return null
} 