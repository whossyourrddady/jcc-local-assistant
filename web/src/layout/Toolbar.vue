<script setup lang="ts">
import { startMode, startingMode, stopMode, stoppingMode, setDryRun, changingDryRun } from '../composables/modes';
import { computed } from 'vue';
import { useRoute, useRouter } from 'vue-router';
import { Play, Square, PanelTop, PanelRight, ChartNoAxesColumn } from 'lucide-vue-next';
import { call } from '../bridge/api';
import { useAppStore } from '../stores/app';
import { toggleHud, hudBusy, panelBusy } from '../composables/hud';
import { vWindowDrag } from '../composables/windowDrag';
import UButton from '../components/ui/UButton.vue';
import USwitch from '../components/ui/USwitch.vue';
import SeasonControl from '../components/SeasonControl.vue';
import AIControl from '../components/AIControl.vue';
import ToolsMenu from '../components/ToolsMenu.vue';
import UTooltip from '../components/ui/UTooltip.vue';
import { isWindows } from '../platform';
import { navigation } from '../navigation';
const store = useAppStore();
const route = useRoute();
const router = useRouter();
const title = computed(() => String(route.meta.title ?? navigation[0]!.title));
async function startPc() {
    await router.push('/pc-assistant');
    await startMode('assistant');
}
async function togglePcCompanion() {
    try { await call('pc_companion', !store.status?.pc_companion); }
    catch { /* call presents the error */ }
}
</script>
<template>
  <header v-window-drag="'main'" class="toolbar">
    <h1 class="toolbar-title">{{ title }}</h1>
    <div class="toolbar-space" aria-hidden="true" />
    <div class="toolbar-actions">
      <template v-if="isWindows">
        <UButton v-if="!store.status?.mode" variant="primary" size="sm" :icon="Play" :loading="startingMode==='assistant'" :disabled="!store.connected" @click="startPc">启动助手</UButton>
        <UButton v-else variant="destructive" size="sm" :icon="Square" :loading="stoppingMode || store.status?.stopping" @click="stopMode">停止助手</UButton>
        <UButton v-if="store.status?.mode" class="icon-toggle" variant="plain" size="sm" :icon="PanelRight"
                 :aria-pressed="store.status.pc_companion ?? false" @click="togglePcCompanion">右侧面板</UButton>
      </template>
      <template v-if="!isWindows">
      <span class="running-status" role="status">{{ store.status?.stopping ? '停止中' : store.status?.autopilot?.paused ? '托管已暂停' : store.status?.mode?.title ?? '未运行' }} · {{ store.status?.dry_run === false ? '真实操作' : '演练' }}</span>
      <USwitch :model-value="store.status?.dry_run ?? true" label="全局演练" :disabled="changingDryRun || !store.status" @update:model-value="setDryRun" />
      <UButton variant="destructive" size="sm" :icon="Square" :disabled="!store.status?.mode" :loading="stoppingMode" @click="stopMode">停止</UButton>
      <span class="toolbar-separator" />
      <UTooltip text="HUD 浮层 ⌘H">
        <UButton class="icon-toggle" variant="plain" size="sm" :icon="PanelTop" aria-label="HUD 浮层" :aria-pressed="store.status?.hud.overlay ?? false" :disabled="hudBusy || !store.status" @click="toggleHud()" />
      </UTooltip>
      <UTooltip text="概率面板 ⌘J">
        <UButton class="icon-toggle" variant="plain" size="sm" :icon="ChartNoAxesColumn" aria-label="概率面板" :aria-pressed="store.status?.hud.panel ?? false" :disabled="panelBusy || !store.status" @click="toggleHud(true)" />
      </UTooltip>
      <span class="toolbar-separator" />
      </template>
      <SeasonControl />
      <AIControl />
      <ToolsMenu />
    </div>
  </header>
</template>
<style scoped>
.toolbar {
  display: flex;
  align-items: center;
  gap: var(--space-3);
  height: var(--toolbar-height);
  flex-shrink: 0;
  padding: 0 var(--space-5);
  background: var(--toolbar);
  backdrop-filter: var(--material-blur);
  border-bottom: 1px solid var(--separator);
}
.running-status { color: var(--secondary); white-space: nowrap; font-size: var(--font-sm); }
.toolbar-title {
  align-self: stretch;
  display: flex;
  align-items: center;
  font-size: var(--font-lg);
  font-weight: 600;
  white-space: nowrap;
  letter-spacing: -.3px;
}
.toolbar-space {
  flex: 1;
  height: 100%;
  min-width: var(--space-3);
}
.toolbar-actions {
  display: flex;
  align-items: center;
  gap: var(--space-2);
}
.toolbar-separator {
  height: 17px;
  width: 1px;
  background: var(--separator);
  margin: 0 var(--space-half);
}
.icon-toggle[aria-pressed="true"] {
  color: var(--blue-text);
  background: var(--accent-soft);
}
@media (max-width: 1120px) {
  .toolbar {
    gap: var(--space-1);
    padding: 0 var(--space-3);
  }
  .toolbar-actions {
    gap: var(--space-1);
  }
  .toolbar-actions :deep(.u-segmented button) {
    padding: 0 var(--space-2);
  }
  .season-button {
    max-width: 90px;
    overflow: hidden;
  }
  .toolbar-separator {
    margin: 0;
  }
}
</style>
