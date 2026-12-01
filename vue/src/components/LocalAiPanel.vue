<script setup lang="ts">
import { computed, h, onUnmounted, ref, watch } from 'vue'
import { message, Modal } from 'ant-design-vue'
import { t } from '@/i18n'
import { cancelAiJob, listAiJobs, previewAiJob, resumeAiJob, startAiJob, type AiJob, type AiTask } from '@/api/localAi'
import { useTagStore } from '@/store/useTagStore'
import { globalEvents } from '@/util'
import { postCrossTab } from '@/util/crossTab'

const props = defineProps<{ paths?: string[], albumId?: number }>()
const emit = defineEmits<{ completed: [] }>()
const visible = ref(false)
const tasks = ref<AiTask[]>(['score', 'caption', 'objects'])
const device = ref<'cuda' | 'cpu'>('cuda')
const captionModel = ref<'florence' | 'joycaption'>('florence')
const checkAnatomy = ref(true)
const recursive = ref(false)
const reprocess = ref(false)
const writeSidecar = ref(true)
const jobs = ref<AiJob[]>([])
const loading = ref(false)
const tagStore = useTagStore()
const canStart = computed(() => !!props.albumId || !!props.paths?.length)
let timer: ReturnType<typeof setInterval> | undefined
const errorText = (error: unknown) => {
  if (typeof error === 'object' && error && 'response' in error) {
    const response = (error as { response?: { data?: { detail?: unknown } } }).response
    if (typeof response?.data?.detail === 'string') return response.data.detail
  }
  return error instanceof Error ? error.message : String(error)
}

const refresh = async () => {
  try {
    const updated = await listAiJobs()
    const changed = updated.some(job => {
      const old = jobs.value.find(item => item.id === job.id)
      return old && ['queued', 'running'].includes(old.status) &&
        !['queued', 'running'].includes(job.status)
    })
    jobs.value = updated
    if (changed) {
      tagStore.invalidateTagCache()
      globalEvents.emit('backgroundMaintenanceUpdated')
      postCrossTab({ type: 'tagsChanged', all: true })
      emit('completed')
    }
  } catch (error) {
    console.error('Failed to load local AI jobs', error)
    if (timer) clearInterval(timer)
    timer = undefined
    message.error(`${t('localAiLoadError')} ${errorText(error)}`)
  }
}
const start = async () => {
  const request = {
    ...(props.albumId ? { album_id: props.albumId, recursive: recursive.value } : { paths: props.paths }),
    tasks: [...tasks.value], device: device.value, caption_model: captionModel.value, check_anatomy: checkAnatomy.value, reprocess: reprocess.value,
    write_sidecar: writeSidecar.value
  }
  loading.value = true
  let preview
  try {
    preview = await previewAiJob(request)
  } catch (error) {
    console.error('Failed to preview local AI job', error)
    message.error(`${t('localAiStartError')} ${errorText(error)}`)
    loading.value = false
    return
  }
  loading.value = false
  const summary = `${t('localAiImages')}: ${preview.count}; ${t('localAiExistingSidecars')}: ${preview.existing_sidecars}; ${t('localAiConflicts')}: ${preview.conflicts}`
  Modal.confirm({
    title: t('localAiConfirmTitle'),
    content: h('div', [
      h('p', writeSidecar.value ? t('localAiConfirmSidecar') : t('localAiConfirmDatabase')),
      ...(request.tasks.includes('caption') && request.caption_model === 'joycaption'
        ? [h('p', t('localAiJoyNotice')), h('p', t('localAiJoyContextNotice'))] : []),
      h('p', summary),
      h('div', { style: 'max-height: 200px; overflow: auto; overflow-wrap: anywhere' },
        preview.examples.map(item => h('div', item.error ? `${item.path}: ${item.error}` : item.sidecar || '')))
    ]),
    async onOk() {
      loading.value = true
      try {
        const job = await startAiJob({
          ...request, album_id: undefined, recursive: false, paths: preview.paths
        })
        jobs.value = [job, ...jobs.value.filter(item => item.id !== job.id)]
        await refresh()
        if (!['queued', 'running'].includes(job.status)) emit('completed')
      } catch (error) {
        console.error('Failed to start local AI job', error)
        message.error(`${t('localAiStartError')} ${errorText(error)}`)
      } finally {
        loading.value = false
      }
    }
  })
}
const changeJob = async (job: AiJob, action: 'cancel' | 'resume') => {
  try {
    await (action === 'cancel' ? cancelAiJob(job.id) : resumeAiJob(job.id))
    await refresh()
  } catch (error) {
    console.error('Failed to update local AI job', error)
    message.error(`${t('localAiJobError')} ${errorText(error)}`)
  }
}
watch(visible, (open) => {
  if (timer) clearInterval(timer)
  timer = undefined
  if (open) {
    refresh()
    timer = setInterval(refresh, 4000)
  }
})
onUnmounted(() => { if (timer) clearInterval(timer) })
</script>

<template>
  <a-button size="small" @click="visible = true">{{ $t(albumId ? 'localAiAlbum' : 'localAiTitle') }}</a-button>
  <a-modal v-model:visible="visible" :title="$t('localAiTitle')" :footer="null" width="760px">
    <p>{{ $t('localAiStorageNotice') }}</p>
    <p>{{ $t('localAiPeopleNotice') }}</p>
    <a-checkbox-group v-model:value="tasks">
      <a-checkbox value="score">{{ $t('localAiScore') }}</a-checkbox>
      <a-checkbox value="caption">{{ $t('localAiCaption') }}</a-checkbox>
      <a-checkbox value="objects">{{ $t('localAiObjects') }}</a-checkbox>
    </a-checkbox-group>
    <div class="ai-options">
      <a-select v-model:value="device" style="width: 120px" :get-popup-container="(trigger: HTMLElement) => trigger.parentElement || trigger">
        <a-select-option value="cuda">CUDA</a-select-option>
        <a-select-option value="cpu">CPU</a-select-option>
      </a-select>
      <a-select v-if="tasks.includes('caption')" v-model:value="captionModel" style="width: 200px" :aria-label="$t('localAiCaptionModel')" :get-popup-container="(trigger: HTMLElement) => trigger.parentElement || trigger">
        <a-select-option value="florence">Florence-2</a-select-option>
        <a-select-option value="joycaption">JoyCaption Alpha Two</a-select-option>
      </a-select>
      <a-checkbox v-if="albumId" v-model:checked="recursive">{{ $t('localAiRecursive') }}</a-checkbox>
      <a-checkbox v-if="tasks.includes('caption') && captionModel === 'joycaption'" v-model:checked="checkAnatomy">{{ $t('localAiAnatomy') }}</a-checkbox>
      <a-checkbox v-model:checked="reprocess">{{ $t('localAiReprocess') }}</a-checkbox>
      <a-checkbox v-model:checked="writeSidecar">{{ $t('localAiWriteSidecar') }}</a-checkbox>
      <a-button type="primary" :disabled="!canStart || !tasks.length" :loading="loading" @click="start">
        {{ $t('localAiStart') }}
      </a-button>
    </div>
    <p v-if="tasks.includes('caption') && captionModel === 'joycaption'">
      {{ $t('localAiJoyNotice') }}
      {{ $t('localAiJoyContextNotice') }}
      <a href="https://huggingface.co/fancyfeast/llama-joycaption-alpha-two-hf-llava/blob/main/LLAMA_LICENSE" target="_blank" rel="noopener noreferrer">Llama 3.1 license</a>
      · <a href="https://huggingface.co/fancyfeast/llama-joycaption-alpha-two-hf-llava/blob/main/LLAMA_USE_POLICY.md" target="_blank" rel="noopener noreferrer">Acceptable Use Policy</a>
    </p>
    <h3>{{ $t('localAiJobs') }}</h3>
    <div v-for="job in jobs" :key="job.id" class="ai-job">
      <strong>{{ job.status }}</strong> · {{ job.device }} · {{ job.caption_model }} ·
      {{ (job.counts.completed || 0) + (job.counts.skipped || 0) }} / {{ Object.values(job.counts).reduce((a, b) => a + b, 0) }}
      <a-button v-if="['running', 'queued'].includes(job.status)" size="small" @click="changeJob(job, 'cancel')">{{ $t('localAiCancel') }}</a-button>
      <a-button v-if="['interrupted', 'failed', 'cancelled'].includes(job.status)" size="small" @click="changeJob(job, 'resume')">{{ $t('localAiResume') }}</a-button>
      <div v-if="job.error">{{ job.error }}</div>
      <details v-if="job.items.some(item => item.error)">
        <summary>{{ $t('localAiErrors') }}</summary>
        <div v-for="item in job.items.filter(item => item.error)" :key="item.path + item.task">
          {{ item.path }} ({{ item.task }}): {{ item.error }}
        </div>
      </details>
    </div>
  </a-modal>
</template>

<style scoped>
.ai-options { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin: 12px 0; }
.ai-job { border-top: 1px solid var(--zp-secondary); padding: 8px 0; overflow-wrap: anywhere; }
.ai-job button { margin-left: 8px; }
</style>
