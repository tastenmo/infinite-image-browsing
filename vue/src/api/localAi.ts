import { axiosInst } from './index'

export type AiTask = 'score' | 'caption' | 'objects'
export interface AiJobItem {
  path: string
  task: AiTask | 'sidecar'
  status: string
  error: string | null
}
export interface AiJob {
  id: string
  status: string
  device: string
  caption_model: 'florence' | 'joycaption'
  check_anatomy: boolean
  error: string | null
  counts: Record<string, number>
  items: AiJobItem[]
}
export interface AiRequest {
  paths?: string[]
  album_id?: number
  recursive?: boolean
  tasks: AiTask[]
  device: 'cuda' | 'cpu'
  caption_model: 'florence' | 'joycaption'
  check_anatomy: boolean
  reprocess: boolean
  write_sidecar: boolean
}

export interface AiPreview {
  count: number
  paths: string[]
  existing_sidecars: number
  conflicts: number
  examples: { path: string, sidecar: string | null, existing: boolean, error: string | null }[]
}
export const previewAiJob = async (request: AiRequest): Promise<AiPreview> =>
  (await axiosInst.value.post('/db/ai/preview', request)).data
export const startAiJob = async (request: AiRequest): Promise<AiJob> =>
  (await axiosInst.value.post('/db/ai/jobs', request)).data
export const listAiJobs = async (): Promise<AiJob[]> =>
  (await axiosInst.value.get('/db/ai/jobs')).data
export const cancelAiJob = async (id: string): Promise<AiJob> =>
  (await axiosInst.value.post(`/db/ai/jobs/${id}/cancel`)).data
export const resumeAiJob = async (id: string): Promise<AiJob> =>
  (await axiosInst.value.post(`/db/ai/jobs/${id}/resume`)).data
export const getAiResults = async (path: string): Promise<unknown[]> =>
  (await axiosInst.value.get('/db/ai/results', { params: { path } })).data
