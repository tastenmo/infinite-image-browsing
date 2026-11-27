import type { FileNodeInfo } from './files'
import { axiosInst } from './index'

export interface DigikamAlbum {
  id: number
  path: string
  name: string
  relative_path: string
  parent_path: string
  caption: string
}

export const getDigikamConfig = async () => {
  const response = await axiosInst.value.get('/db/digikam/config')
  return response.data as { database_path: string }
}

export const saveDigikamConfig = async (database_path: string) => {
  const response = await axiosInst.value.put('/db/digikam/config', { database_path })
  return response.data as { database_path: string }
}

export const refreshDigikamIndex = async () => {
  const response = await axiosInst.value.post('/db/digikam/refresh_index')
  return response.data as { matched: number; indexed: number; added: number }
}

export const getDigikamAlbums = async () => {
  const response = await axiosInst.value.get('/db/digikam/albums')
  return response.data as { albums: DigikamAlbum[] }
}

export const getDigikamAlbumFiles = async (album_id: number) => {
  const response = await axiosInst.value.get('/db/digikam/album_files', {
    params: { album_id }
  })
  return response.data as { files: FileNodeInfo[] }
}

export const searchDigikam = async (query: string) => {
  const response = await axiosInst.value.get('/db/digikam/search', {
    params: { query }
  })
  return response.data as { files: FileNodeInfo[] }
}

export const getDigikamMetadata = async (path: string) => {
  const response = await axiosInst.value.get('/db/digikam/metadata', {
    params: { path }
  })
  return response.data as Record<string, unknown>
}
