<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { message } from 'ant-design-vue'
import { open } from '@tauri-apps/api/dialog'
import { getDigikamConfig, refreshDigikamIndex, saveDigikamConfig } from '@/api/digikam'
import { useGlobalStore } from '@/store/useGlobalStore'
import { isTauri } from '@/util/env'
import { t } from '@/i18n'

const globalStore = useGlobalStore()
const databasePath = ref('')
const savedDatabasePath = ref('')
const loading = ref(false)
const refreshing = ref(false)

const loadConfig = async () => {
  loading.value = true
  try {
    databasePath.value = (await getDigikamConfig()).database_path
    savedDatabasePath.value = databasePath.value
  } catch (error) {
    console.error('Could not load digiKam configuration', error)
    message.error(t('digikamConfigLoadFailed'))
  } finally {
    loading.value = false
  }
}

const chooseDatabase = async () => {
  const selected = await open({
    directory: false,
    multiple: false,
    filters: [{ name: 'SQLite database', extensions: ['db', 'sqlite', 'sqlite3'] }]
  })
  if (typeof selected === 'string') databasePath.value = selected
}

const save = async () => {
  loading.value = true
  try {
    const saved = await saveDigikamConfig(databasePath.value.trim())
    databasePath.value = saved.database_path
    savedDatabasePath.value = saved.database_path
    message.success(t('digikamConfigSaved'))
  } catch (error) {
    console.error('Could not save digiKam configuration', error)
    message.error(t('digikamConfigSaveFailed'))
  } finally {
    loading.value = false
  }
}

const refreshIndex = async () => {
  refreshing.value = true
  try {
    const result = await refreshDigikamIndex()
    message.success(
      t('digikamIndexRefreshComplete')
        .replace('{matched}', String(result.matched))
        .replace('{indexed}', String(result.indexed))
        .replace('{added}', String(result.added))
    )
  } catch (error) {
    console.error('Could not refresh digiKam metadata index', error)
    message.error(t('digikamIndexRefreshFailed'))
  } finally {
    refreshing.value = false
  }
}

onMounted(loadConfig)
</script>

<template>
  <a-form-item :label="t('digikamDatabasePath')">
    <div class="digikam-path">
      <a-input
        v-model:value="databasePath"
        :disabled="loading || globalStore.conf?.is_readonly"
        :placeholder="t('digikamDatabasePath')"
      />
      <a-button v-if="isTauri" :disabled="loading || globalStore.conf?.is_readonly" @click="chooseDatabase">
        {{ $t('digikamSelectDatabase') }}
      </a-button>
      <a-button type="primary" :loading="loading" :disabled="globalStore.conf?.is_readonly" @click="save">
        {{ $t('digikamSaveConfig') }}
      </a-button>
    </div>
    <div class="digikam-hint">{{ $t('digikamReadOnlyNotice') }}</div>
  </a-form-item>
  <a-form-item :label="$t('digikamUpdateIndex')">
    <a-button
      :loading="refreshing"
      :disabled="!savedDatabasePath || databasePath.trim() !== savedDatabasePath || loading || globalStore.conf?.is_readonly"
      @click="refreshIndex"
    >
      {{ $t('digikamRefreshIndex') }}
    </a-button>
    <span class="digikam-hint">{{ $t('digikamUpdateIndexDesc') }}</span>
  </a-form-item>
</template>

<style scoped>
.digikam-path {
  display: flex;
  gap: 8px;
}
.digikam-hint {
  display: block;
  margin-top: 6px;
  color: var(--zp-secondary);
  font-size: 12px;
}
</style>
