<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { Check, ChevronDown, RefreshCw, Database } from 'lucide-vue-next';
import { useAppStore } from '../stores/app';
import { call } from '../bridge/api';
import { confirm } from '../composables/confirm';
import { statsOpen } from '../composables/tools';
import type { SeasonOption } from '../types';
import UPopover from './ui/UPopover.vue';
import UButton from './ui/UButton.vue';
import USpinner from './ui/USpinner.vue';
import { isWindows } from '../platform';
const app = useAppStore();
const open = ref(false), loading = ref(false), switching = ref(false), starting = ref(false);
const seasons = shallowRef<SeasonOption[]>([]);
const currentSeason = computed(() => seasons.value.find(season => season.current));
let ticket = 0;
async function load() {
    const current = ++ticket;
    loading.value = true;
    try {
        const catalog = await call<SeasonOption[]>('seasons');
        if (current !== ticket)
            return;
        seasons.value = catalog;
    }
    catch { /* call reports */
    }
    finally {
        if (current === ticket)
            loading.value = false;
    }
}
watch(open, value => {
    if (value)
        void load();
});
watch(() => app.status?.syncing, (syncing, previous) => {
    if (previous && !syncing && open.value)
        void load();
});
onBeforeUnmount(() => {
    ticket++;
});
async function switchSeason(season: SeasonOption) {
    if (season.id === app.status?.season.id || switching.value || app.status?.syncing)
        return;
    switching.value = true;
    try {
        if (app.status?.mode && !await confirm({ title: '切换赛季', message: '切换赛季会停止正在运行的模式，继续？', confirmText: '切换赛季' }))
            return;
        const value = await call<{
            needs_sync: boolean;
        }>('switch_season', season.id);
        await load();
        if (value.needs_sync && await confirm({ title: '同步赛季数据', message: `${season.label} 还没有同步过数据，现在同步？`, confirmText: '同步数据' }))
            await sync(true);
    }
    catch { /* call reports */
    }
    finally {
        switching.value = false;
    }
}
async function sync(details: boolean, all = false) {
    if (starting.value || app.status?.syncing)
        return;
    starting.value = true;
    try {
        await call('sync', details, all);
    }
    catch { /* call reports */
    }
    finally {
        starting.value = false;
    }
}
function stats() {
    open.value = false;
    statsOpen.value = true;
}
</script>
<template>
  <UPopover v-model="open" :width="340" label="赛季">
    <template #trigger="{toggle}">
      <UButton class="season-button" variant="plain" size="sm" @click="toggle">
        <USpinner v-if="app.status?.syncing" :size="12" />
        {{ app.status?.season.label ?? '赛季' }}
        <ChevronDown :size="11" />
      </UButton>
    </template>
    <div class="season-control">
      <h2>赛季与数据</h2>
      <div v-if="loading&&!seasons.length" class="season-loading">
        <USpinner />
        读取中…
      </div>
      <p v-if="currentSeason" class="source-help">版本 {{ currentSeason.game_version || '未同步' }} · DataJ 主源</p>
      <div v-if="!isWindows" class="season-options">
        <button v-for="season in seasons" :key="season.id" :disabled="switching||app.status?.syncing" :data-season="season.id" class="season-option" :class="{active:season.id===app.status?.season.id}" @click="switchSeason(season)">
          <Check v-if="season.id===app.status?.season.id" :size="14" />
          <span v-else class="check-space" />
          <span>
            <strong>{{ season.label }}</strong>
            <small>{{ season.game_version ? `版本 ${season.game_version}` : '未同步' }}{{ season.has_dataj ? '' : ' · 无 dataj 统计' }}</small>
          </span>
        </button>
      </div>
      <div class="sync-buttons">
        <UButton :icon="RefreshCw" :disabled="starting||app.status?.syncing" @click="sync(true)">同步最新数据</UButton>
        <UButton :disabled="starting||app.status?.syncing" @click="sync(true,true)">同步全部赛季</UButton>
        <UButton v-if="!isWindows" :disabled="starting||app.status?.syncing" @click="sync(false)">快速同步（仅排行）</UButton>
      </div>
      <p v-if="app.status?.syncing" class="sync-progress">
        <USpinner :size="12" />
        {{ app.syncMessage || '准备同步…' }}
      </p>
      <UButton variant="plain" size="sm" :icon="Database" @click="stats">数据库统计…</UButton>
    </div>
  </UPopover>
</template>
<style scoped>
h2 {
  font-size: var(--font-sm);
  font-weight: 600;
  padding: var(--space-1) var(--space-2) var(--space-2);
}
.season-options {
  max-height: 240px;
  overflow: auto;
}
.season-option {
  display: flex;
  align-items: center;
  gap: var(--space-2);
  padding: var(--space-2);
  text-align: left;
  background: var(--transparent);
  width: 100%;
  border-radius: var(--radius-sm);
}
.season-option:hover {
  background: var(--hover);
}
.season-option.active {
  background: var(--accent-soft);
  color: var(--blue-text);
}
.season-option strong {
  font-size: var(--font-sm);
  font-weight: 500;
}
.season-option small {
  display: block;
  font-size: var(--font-xs);
  color: var(--secondary);
}
.check-space {
  width: 14px;
  flex-shrink: 0;
}
.sync-buttons {
  display: flex;
  flex-direction: column;
  gap: var(--space-2);
  margin: var(--space-3) 0;
}
.sync-progress,.season-loading {
  display: flex;
  gap: var(--space-2);
  align-items: center;
  font-size: var(--font-xs);
  color: var(--secondary);
  margin: var(--space-2);
}
.source-help {
  font-size: var(--font-xs);
  color: var(--secondary);
  line-height: 1.6;
  margin: var(--space-2);
}
@media (max-width:1120px) {
  .season-button {
    max-width: 90px;
    overflow: hidden;
  }
}
</style>
