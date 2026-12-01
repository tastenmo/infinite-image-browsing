<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { message } from 'ant-design-vue'
import FileItem from '@/components/FileItem.vue'
import LocalAiPanel from '@/components/LocalAiPanel.vue'
import { getAiResults } from '@/api/localAi'
import { getDigikamAlbumFiles, getDigikamAlbums, getDigikamConfig, getDigikamMetadata, searchDigikam, type DigikamAlbum } from '@/api/digikam'
import type { FileNodeInfo } from '@/api/files'
import { toImageUrl } from '@/util/file'
import { t } from '@/i18n'

const configuredDatabase = ref('')
const albums = ref<DigikamAlbum[]>([])
const albumId = ref<number>()
const files = ref<FileNodeInfo[]>([])
const query = ref('')
const loading = ref(false)
const metadataLoading = ref(false)
const selectedMetadata = ref<Record<string, unknown>>()
const selectedPath = ref('')
const selectedPaths = ref<string[]>([])
const aiResults = ref<unknown[]>([])
const catalogReady = computed(() => !!configuredDatabase.value)

const sortedAlbums = computed(() =>
  [...albums.value].sort((a, b) => a.relative_path.localeCompare(b.relative_path))
)

const loadAlbums = async () => {
  if (!configuredDatabase.value) {
    message.warning(t('digikamDatabasePathRequired'))
    return
  }
  loading.value = true
  try {
    const result = await getDigikamAlbums()
    albums.value = result.albums
    files.value = []
    selectedPaths.value = []
    selectedMetadata.value = undefined
    selectedPath.value = ''
    albumId.value = undefined
    if (sortedAlbums.value.length) {
      albumId.value = sortedAlbums.value[0].id
      await loadAlbumFiles(sortedAlbums.value[0].id)
    }
  } catch (error) {
    console.error('Could not load digiKam albums', error)
  } finally {
    loading.value = false
  }
}

const loadAlbumFiles = async (id: number) => {
  if (!catalogReady.value) return
  loading.value = true
  try {
    const result = await getDigikamAlbumFiles(id)
    files.value = result.files
    selectedPaths.value = []
    selectedMetadata.value = undefined
    selectedPath.value = ''
  } catch (error) {
    console.error('Could not load digiKam album', error)
  } finally {
    loading.value = false
  }
}

const runSearch = async () => {
  if (!catalogReady.value || !query.value.trim()) return
  loading.value = true
  try {
    albumId.value = undefined
    const result = await searchDigikam(query.value.trim())
    files.value = result.files
    selectedPaths.value = []
    selectedMetadata.value = undefined
    aiResults.value = []
    selectedPath.value = ''
  } catch (error) {
    console.error('Could not search digiKam catalog', error)
  } finally {
    loading.value = false
  }
}

const refreshAiResults = async () => {
  const path = selectedPath.value
  if (!path) return
  try {
    const results = await getAiResults(path)
    if (selectedPath.value === path) aiResults.value = results
  } catch (error) {
    console.error('Could not load local AI results', error)
    message.error(t('localAiLoadError'))
  }
}

const loadMetadata = async (_event: MouseEvent, file: FileNodeInfo) => {
  if (file.type !== 'file' || !catalogReady.value) return
  selectedPath.value = file.fullpath
  selectedMetadata.value = undefined
  metadataLoading.value = true
  try {
    const metadata = await getDigikamMetadata(file.fullpath)
    if (selectedPath.value === file.fullpath) selectedMetadata.value = metadata
    await refreshAiResults()
  } catch (error) {
    console.error('Could not load digiKam metadata', error)
  } finally {
    if (selectedPath.value === file.fullpath) metadataLoading.value = false
  }
}

onMounted(async () => {
  try {
    configuredDatabase.value = (await getDigikamConfig()).database_path
    if (configuredDatabase.value) await loadAlbums()
  } catch (error) {
    console.error('Could not load digiKam settings', error)
  }
})
</script>

<template>
  <div class="digikam-browser">
    <div class="toolbar">
      <a-select
        v-model:value="albumId"
        :disabled="!catalogReady"
        show-search
        option-filter-prop="label"
        :options="sortedAlbums.map(album => ({ value: album.id, label: album.relative_path || album.name }))"
        :placeholder="$t('digikamChooseFolder')"
        style="flex: 1"
        @change="value => typeof value === 'number' && loadAlbumFiles(value)"
      />
      <a-input-search v-model:value="query" :disabled="!catalogReady" :placeholder="$t('digikamSearchPlaceholder')" @search="runSearch" />
      <a-button :disabled="!catalogReady" :loading="loading" @click="loadAlbums">{{ $t('digikamReloadCatalog') }}</a-button>
      <LocalAiPanel :paths="selectedPaths.length ? selectedPaths : selectedPath ? [selectedPath] : []" @completed="refreshAiResults" />
      <LocalAiPanel v-if="albumId" :album-id="albumId" @completed="refreshAiResults" />
    </div>
    <div class="read-only-note">
      {{ $t('digikamReadOnlyNotice') }} {{ $t('digikamSearchLimitNotice') }}
    </div>
    <div class="content">
      <div class="files" v-if="!loading">
        <div v-for="(file, idx) in files" :key="file.fullpath">
        <a-checkbox :checked="selectedPaths.includes(file.fullpath)"
          @change="event => selectedPaths = event.target.checked
            ? [...selectedPaths, file.fullpath]
            : selectedPaths.filter(path => path !== file.fullpath)">{{ $t('localAiSelect') }}</a-checkbox>
        <FileItem
          :idx="idx"
          :file="file"
          :cell-width="220"
          :full-screen-preview-image-url="toImageUrl(file)"
          :enable-right-click-menu="false"
          @file-item-click="loadMetadata"
        />
        </div>
        <a-empty v-if="!files.length" :description="$t('digikamNoMedia')" />
      </div>
      <a-spin v-else class="loading" />
      <aside class="metadata">
        <template v-if="selectedPath">
          <div class="metadata-path">{{ selectedPath }}</div>
          <a-spin v-if="metadataLoading" />
          <pre v-else>{{ JSON.stringify(selectedMetadata, null, 2) }}</pre>
          <h3>{{ $t('localAiResults') }}</h3>
          <pre>{{ JSON.stringify(aiResults, null, 2) }}</pre>
        </template>
        <a-empty v-else :description="$t('digikamSelectFile')" />
      </aside>
    </div>
  </div>
</template>

<style scoped>
.digikam-browser {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 0;
  gap: 8px;
  padding: 10px;
}
.toolbar {
  display: flex;
  gap: 8px;
}
.read-only-note {
  color: var(--zp-secondary);
  font-size: 12px;
}
.content {
  display: flex;
  flex: 1;
  min-height: 0;
  gap: 12px;
}
.files {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  align-content: start;
  gap: 8px;
  flex: 1;
  min-width: 0;
  overflow: auto;
}
.loading {
  flex: 1;
}
.metadata {
  width: min(34%, 440px);
  min-width: 220px;
  overflow: auto;
  padding: 8px;
  border-left: 1px solid var(--zp-secondary);
}
.metadata-path {
  overflow-wrap: anywhere;
  margin-bottom: 8px;
}
pre {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
</style>
