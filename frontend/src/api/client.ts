import type { Joint, SceneInfo, Meta } from './types'

const API_BASE = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:5050/api'

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { cache: 'no-store' })
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json() as Promise<T>
}

export const api = {
  base: API_BASE as string,
  videoUrl: `${API_BASE}/video`,
  getMeta(): Promise<Meta> { return getJson('/meta') },
  getJoints(): Promise<Joint[]> { return getJson('/joints') },
  getScenes(): Promise<SceneInfo[]> { return getJson('/scenes') },
} 