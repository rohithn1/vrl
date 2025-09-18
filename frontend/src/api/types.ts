export type Joint = {
  index: number
  name: string
  type: 'free' | 'ball' | 'slide' | 'hinge'
  qpos_adr: number
  lower: number
  upper: number
  current?: number | null
}

export type SceneInfo = { label: string; path: string }

export type Meta = { ws_url: string; fps: number } 