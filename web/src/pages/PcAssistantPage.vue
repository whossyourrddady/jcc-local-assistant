<script setup lang="ts">
import { computed, ref } from 'vue';
import { Lock, ScanEye } from 'lucide-vue-next';
import { call } from '../bridge/api';
import { useAppStore } from '../stores/app';
import { useWatchComps } from '../composables/watchComps';
import { rate, decimal } from '../composables/presentation';
import UButton from '../components/ui/UButton.vue';
import UEmpty from '../components/ui/UEmpty.vue';
import UBadge from '../components/ui/UBadge.vue';
import USheet from '../components/ui/USheet.vue';
import ItemAssignments from '../components/ItemAssignments.vue';
import MetricValue from '../components/MetricValue.vue';
import PcChatPanel from '../components/PcChatPanel.vue';

const app = useAppStore();
const { isWatched, toggleWatch, watching, watchIds } = useWatchComps();
const running = computed(() => app.status?.mode?.key === 'assistant');
const replaying = computed(() => app.status?.vision_backend === 'replay');
const state = computed(() => running.value ? app.state : null);
const advice = computed(() => running.value ? app.advice : null);
const intel = computed(() => advice.value?.live_intel);
const companion = location.hash === '#/pc-companion';
const hud = computed(() => companion && advice.value?.stage === state.value?.stage ? advice.value?.pc_hud : undefined);
const marks = computed(() => new Map((hud.value?.shop ?? [])
    .filter(mark => state.value?.shop[mark.slot]?.name === mark.name).map(mark => [mark.slot, mark])));
const purchases = computed(() => advice.value?.stage === state.value?.stage
    ? (advice.value?.buys ?? []).filter(buy => state.value?.shop[buy.slot]?.name === buy.name)
    : []);
const startingScout = ref(false);
const locks = { locked: '已死锁', flex: '可摇摆', unknown: '死锁度待确认' } as const;
const previewOpen = ref(false);
const preview = ref<{ image: string; regions: Record<string, [number, number, number, number]> } | null>(null);
const labelName = ref('');
const pendingLabel = ref<{ zone: 'board' | 'bench'; index: number; frame: number } | null>(null);
const heroNames = computed(() => Object.keys(app.status?.hero_costs || {}));
const phaseLabels: Record<string, string> = {
    planning: '备战', combat: '战斗', augment: '强化选择', carousel: '选秀', pve: '野怪', spectate: '查看对手',
};
const canAsk = computed(() => !!state.value?.stage && state.value.phase !== 'spectate' && !!intel.value
    && state.value.stage === advice.value?.stage);
async function scoutNow() {
    startingScout.value = true;
    try {
        await call('scout_now');
    }
    catch { /* call presents the error */ }
    finally { startingScout.value = false; }
}

async function lock(id: string) {
    try { await call('lock_comp_for_game', app.status?.lock?.id === id ? '' : id); }
    catch { /* call presents the error */ }
}
async function toggleHud() {
    try { await call('pc_hud', !app.status?.hud.overlay); }
    catch { /* call presents the error */ }
}
async function toggleRolldown(enabled: boolean) {
    try { await call('pc_rolldown', enabled); }
    catch { /* call presents the error */ }
}
async function setRankMode(event: Event) {
    const scoring_mode = (event.target as HTMLSelectElement).value;
    try { await call('pc_risk_mode', scoring_mode); }
    catch { /* call presents the error */ }
}
function positionStyle(x: number, y: number) {
    const inside = (value: number) => Math.min(95, Math.max(5, value * 100));
    return { left: `${inside((x - .181) / .715)}%`, top: `${inside((y - .234) / .555)}%` };
}
async function hideCompanion() {
    try { await call('pc_companion', false); }
    catch { /* call presents the error */ }
}
async function toggleKeys() {
    try { await call('pc_hotkeys', !app.status?.pc_hotkeys); }
    catch { /* call presents the error */ }
}

async function calibrate() {
    try {
        preview.value = await call<NonNullable<typeof preview.value>>('pc_calibrate_preview');
        previewOpen.value = true;
    }
    catch { /* call presents the error */ }
}

function previewClosed() {
    previewOpen.value = false;
    preview.value = null;
}

async function labelUnit() {
    const target = pendingLabel.value;
    if (!target || !labelName.value.trim()) return;
    try {
        await call('pc_label_unit', target.zone, target.index, target.frame, labelName.value.trim());
        pendingLabel.value = null;
        labelName.value = '';
    }
    catch { /* call presents the error */ }
}
async function selectLabel(zone: 'board' | 'bench', index: number, frame: number) {
    try {
        await call('pc_label_unit', zone, index, frame);
        pendingLabel.value = { zone, index, frame };
        labelName.value = '';
    }
    catch { /* call presents the error */ }
}
</script>

<template>
  <div class="pc-coach" :class="{ companion }">
    <div class="pc-body">
    <div v-if="companion && hud?.mode !== 'roll_down_minimal'" class="companion-title">
      <strong>金铲铲伴随面板</strong>
      <UButton size="sm" @click="hideCompanion">隐藏</UButton>
    </div>
    <UEmpty v-if="!running" :icon="ScanEye" title="助手已停止" description="进局后点右上角「启动助手」，查看识别结果和本地建议。">
      <template #action><UButton size="sm" @click="calibrate">检查识别区域</UButton></template>
    </UEmpty>
    <UEmpty v-else-if="!state?.stage" :icon="ScanEye" title="等待对局画面"
            :description="state?.capture?.message || '保持游戏窗口可见。进入对局后会自动读回合和商店。'" />
    <template v-else>
      <section v-if="hud?.mode === 'roll_down_minimal'" class="coach-card rolldown" :class="{ 'stop-met': hud.panel.stop_met }">
        <h2>{{ hud.title }}</h2>
        <div class="roll-footer">
          <strong class="roll-gold"><MetricValue :value="hud.panel.gold" /> 金</strong>
          <span class="subtle">{{ Math.ceil(hud.panel.idle_remaining_ms / 1000) }} 秒后复位</span>
          <UButton size="sm" @click="toggleRolldown(false)">退出极简</UButton>
        </div>
        <div class="shop-legend"><span class="core-label">金 必拿</span><span class="flex-label">蓝 平替</span><span class="deny-label">红 卡三星</span></div>
      </section>
      <section v-else-if="hud?.mode === 'carousel'" class="coach-card">
        <h2>选秀</h2>
        <article v-for="choice in hud.panel.choices" :key="choice.hero_id + ':' + choice.item_id" class="opponent-row">
          <strong>{{ choice.hero }} · {{ choice.item }}</strong>
          <span class="subtle">{{ choice.priority }}</span>
          <p>{{ choice.reason }}</p>
        </article>
        <p v-if="!hud.panel.choices.length" class="subtle">
          {{ hud.panel.observed_count ? '已识别目标中暂无明确优先项' : '等待识别棋子和携带装备' }}
        </p>
      </section>
      <template v-else>
      <section v-if="hud?.mode === 'finals_positioning'" class="coach-card finals">
        <h2>{{ hud.title }}</h2>
        <p>{{ hud.panel.position_hint }}<span v-if="hud.panel.mirror"> · 可能遇到镜像</span></p>
        <p v-if="hud.panel.deny.length" class="deny-label">卡三星 · {{ hud.panel.deny.join('、') }}</p>
        <article v-for="opponent in hud.panel.opponents" :key="opponent.key" class="opponent-row">
          <strong><span v-if="opponent.seat">{{ opponent.seat }} 号 · </span>{{ opponent.name }} <MetricValue :value="opponent.hp" /></strong>
          <span class="subtle">{{ opponent.candidate ? '下轮候选 · ' : '' }}{{ opponent.seen ? `${opponent.seen} 观察` : '待观察' }}</span>
          <div v-if="opponent.positions.length" class="position-preview" aria-label="最近识别的对手站位">
            <span v-for="(unit, index) in opponent.positions" :key="index" :style="positionStyle(unit.x, unit.y)"
                  :title="`${unit.name} ${unit.star}星`">{{ unit.name.slice(0, 2) }}</span>
          </div>
          <p v-if="opponent.board">{{ opponent.board }}</p>
          <p v-if="opponent.inference" class="subtle">AI 路线 · {{ opponent.inference.route }} · {{ locks[opponent.inference.lock] }}</p>
          <p v-if="opponent.inference?.evidence" class="subtle">{{ opponent.inference.evidence }}</p>
        </article>
      </section>
      <div class="round-summary">
        <strong>{{ state.stage }} · {{ phaseLabels[state.phase] || '识别中' }}</strong>
        <span>金币 <MetricValue :value="state.gold" /></span>
        <span>等级 <MetricValue :value="state.level" /></span>
        <span>血量 <MetricValue :value="state.hp" /></span>
        <span v-if="state.xp">经验 {{ state.xp.join('/') }}</span>
        <span class="subtle">补丁 {{ intel?.patch ?? app.status?.game_version ?? '—' }}</span>
        <span v-if="replaying" class="subtle">局势回放</span>
        <template v-else>
          <UButton size="sm" :aria-pressed="app.status?.hud.overlay ?? false" @click="toggleHud">游戏 HUD</UButton>
          <UButton v-if="!companion" size="sm" title="F8 对话 · F9 HUD · F10 锁阵"
                   :aria-pressed="app.status?.pc_hotkeys ?? false" @click="toggleKeys">F8 / F9 / F10</UButton>
          <UButton v-if="!companion" size="sm" @click="calibrate">检查识别区域</UButton>
        </template>
        <UButton v-if="companion && state.phase === 'planning'" size="sm" @click="toggleRolldown(true)">大 D 极简</UButton>
      </div>
      <section v-if="hud?.mode === 'normal_econ'" class="coach-card priority">
        <h2>{{ hud.title }}</h2>
        <p>{{ hud.panel.reason }} <span v-if="hud.panel.vital !== hud.panel.reason" class="subtle">· {{ hud.panel.vital }}</span></p>
        <p v-if="hud.panel.third_line" class="third-line" :class="{ 'unlock-tip': hud.panel.unlock }">{{ hud.panel.third_line }}</p>
      </section>
      <div v-if="hud?.scout && !replaying" class="scout-control">
        <UButton size="sm" :icon="ScanEye" :variant="hud.scout.highlight ? 'primary' : 'plain'"
                 :title="hud.scout.problem || hud.scout.reason" :loading="startingScout || hud.scout.busy"
                 :disabled="!!hud.scout.problem || startingScout" @click="scoutNow">
          {{ hud.scout.busy ? '正在侦察' : hud.scout.label }}
        </UButton>
        <span v-if="hud.scout.error" class="subtle">{{ hud.scout.error }}</span>
      </div>
      <div v-if="state.shop_open" class="shop-row" aria-label="已识别商店">
        <span v-for="(slot, index) in state.shop" :key="index" :class="marks.get(index)?.kind">
          <small>{{ index + 1 }}</small>{{ slot?.name || '—' }}<small v-if="slot?.cost">{{ slot.cost }} 金</small>
          <small v-if="marks.has(index)" class="shop-mark">{{ marks.get(index)?.badge }}</small>
        </span>
      </div>
      <details v-if="hud?.mode === 'normal_econ' && hud.panel.opponents.length" class="coach-card">
        <summary>对手 · {{ hud.panel.opponents.length }} 家</summary>
        <article v-for="opponent in hud.panel.opponents" :key="opponent.key" class="opponent-row">
          <strong><span v-if="opponent.seat">{{ opponent.seat }} 号 · </span>{{ opponent.name }} <MetricValue :value="opponent.hp" /></strong>
          <span class="subtle">{{ opponent.candidate ? '下轮候选 · ' : '' }}{{ opponent.seen ? `${opponent.seen} 观察` : '待观察' }}</span>
          <p v-if="opponent.board">{{ opponent.board }}</p>
          <p v-if="opponent.board_label" class="subtle">现阵 · {{ opponent.board_label }}</p>
          <p v-if="opponent.inference" class="subtle">AI 路线 · {{ opponent.inference.route }} · {{ locks[opponent.inference.lock] }}</p>
          <p v-else-if="opponent.seen" class="subtle">路线待推断</p>
          <p v-if="opponent.inference?.evidence" class="subtle">{{ opponent.inference.evidence }}</p>
          <p v-if="opponent.inference?.contested.length" class="subtle">争抢 {{ opponent.inference.contested.join('、') }}</p>
        </article>
      </details>
      <section v-if="state.shop_open" class="coach-card">
        <h2>买棋建议</h2>
        <ul v-if="purchases.length">
          <li v-for="buy in purchases" :key="buy.slot">第 {{ buy.slot + 1 }} 格 <strong>{{ buy.name }}</strong> · {{ buy.reason }}</li>
        </ul>
        <p v-else class="subtle">{{ state.shop.some(Boolean) ? (state.gold == null ? '金币识别中' : '本次商店暂无建议买入') : '等待识别商店' }}</p>
      </section>
      <p v-if="state.odds" class="subtle">商店档位概率 {{ state.odds.map(n=>`${n}%`).join(' · ') }}</p>
      <section v-if="intel?.builds?.length" class="coach-card">
        <h2>DataJ {{ state.level }} 人口变阵</h2>
        <article v-for="build in intel.builds" :key="build.rank">
          <p>{{ build.units.join('、') }}</p>
          <small class="subtle">{{ build.sample_count }} 个样本<span v-if="build.owned.length"> · 已识别 {{ build.owned.length }} 名</span>
            <span v-if="build.avg_placement != null"> · 均名 {{ decimal(build.avg_placement) }}</span></small>
        </article>
      </section>
      <section v-if="state.board.length || state.bench.length || state.board_presence?.length || state.inspecting_unit" class="coach-card">
        <h2>棋盘与备战席</h2>
        <div v-for="zone in (['board', 'bench'] as const)" :key="zone" class="shop-row">
          <small>{{ zone === 'board' ? '棋盘' : '备战席' }}</small>
          <template v-for="(unit, index) in state[zone]" :key="index">
            <span v-if="unit.known">{{ unit.name }} · {{ unit.star }} 星</span>
            <UButton v-else-if="state.phase === 'planning' && state.capture?.frame != null" size="sm"
                     @click="selectLabel(zone, index, state.capture.frame)">
              {{ index + 1 }} · 标注
            </UButton>
          </template>
        </div>
        <p v-if="state.board_presence?.length" class="subtle">
          专属羁绊确认上阵 · {{ [...new Set(state.board_presence.map(unit => unit.name))].join('、') }}
        </p>
        <p v-if="state.inspecting_unit" class="subtle">正在查看 {{ state.inspecting_unit }}</p>
        <form v-if="pendingLabel" class="ask" @submit.prevent="labelUnit">
          <input v-model="labelName" list="pc-unit-names" class="control" aria-label="确定的棋子名称" placeholder="选择你确认的棋子" />
          <datalist id="pc-unit-names"><option v-for="name in heroNames" :key="name" :value="name" /></datalist>
          <UButton type="submit">保存特征</UButton>
          <UButton type="button" @click="pendingLabel = null">取消</UButton>
        </form>
      </section>
      <div class="coach-grid">
        <section class="coach-card">
          <h2>阵容</h2>
          <div v-for="comp in advice?.comps" :key="comp.id" class="comp-row">
            <div><strong>{{ comp.name }}</strong><p>均名 {{ decimal(comp.avg_placement) }} · 契合 {{ (comp.fit * 100).toFixed(0) }}%</p></div>
            <UButton size="sm" :icon="Lock" @click="lock(comp.id)">{{ app.status?.lock?.id === comp.id ? '取消锁定' : '锁定' }}</UButton>
            <UButton size="sm" :disabled="watching || (!isWatched(comp.id) && watchIds.length >= 4)" @click="toggleWatch(comp.id)">
              {{ isWatched(comp.id) ? '取消关注' : '关注' }}
            </UButton>
          </div>
          <p v-if="!advice?.comps.length" class="subtle">等待当季阵容建议。</p>
        </section>
        <section class="coach-card">
          <h2>强化符文</h2>
          <p v-if="intel?.augment_offer?.reroll_order.length" class="third-line">{{ intel.augment_offer.headline }}</p>
          <p v-if="!advice?.augments.length" class="subtle">出现强化选项后显示识别结果和当回合统计。</p>
          <div v-for="choice in advice?.augments" :key="choice.index" class="augment-row">
            <strong>{{ choice.index + 1 }} · {{ choice.name }}</strong>
            <UBadge v-if="choice.best" tone="blue">本地推荐</UBadge>
            <p>{{ choice.reason }}</p>
            <p v-for="row in (intel?.augment_stats || []).filter(sample => sample.name === choice.name)"
               :key="row.source + row.stage + row.comp_id" class="subtle">
              {{ row.source === 'maomi' ? '猫咪 TFT' : 'DataJ' }} · {{ row.stage === 'all' ? '全阶段' : row.stage }}
              · {{ row.comp_id ? '阵容内' : row.cohort }} · {{ row.sample_count }} 样本
              · 均名 {{ decimal(row.avg_placement) }} · 前四 {{ rate(row.top4_rate) }} · 登顶 {{ rate(row.first_place_rate) }}
            </p>
          </div>
        </section>
        <section class="coach-card">
          <h2>装备</h2>
          <p v-if="state.item_bench.length">装备栏 · {{ state.item_bench.map(item => !item.name || item.name.startsWith('?') ? '未识别' : item.name).join('、') }}</p>
          <ItemAssignments :plans="advice?.item_plan ?? []" />
        </section>
        <section class="coach-card">
          <h2>运营节奏</h2>
          <details v-if="hud?.mode === 'normal_econ' && hud.panel.routes.length">
            <summary>比较当前可走路线</summary>
            <article v-for="route in hud.panel.routes" :key="route.label" class="opponent-row">
              <strong>{{ route.label }}</strong>
              <span v-if="route.cost != null" class="subtle">{{ route.cost }} 金</span>
              <p>{{ route.reason }}</p>
            </article>
          </details>
          <template v-if="companion">
            <p v-if="advice?.econ">{{ advice.econ.reason }}</p>
            <p v-for="note in advice?.notes" :key="note" class="subtle">{{ note }}</p>
          </template>
          <label class="rank-mode">名次效用
            <select class="control" :value="hud?.risk_mode ?? app.status?.scoring_mode ?? 'climb_master'" @change="setRankMode">
              <option value="climb_master">冲分</option>
              <option value="linear_avp">线性均名</option>
              <option value="tournament_top1">争取登顶</option>
            </select>
          </label>
          <article v-for="guide in intel?.tempo_profiles" :key="guide.source_id">
            <strong>{{ guide.name }}</strong>
            <p v-for="(line, label) in guide.notes" :key="label">{{ label }} · {{ line }}</p>
            <a :href="guide.source_url" target="_blank" rel="noreferrer">TapTap 原帖 · {{ guide.author }}</a>
          </article>
        </section>
      </div>
      <p v-if="state.capture?.ocr_ms != null" class="subtle telemetry">
        {{ state.capture.client?.join(' × ') }} · 取帧 {{ state.capture.capture_ms }} ms · OCR {{ state.capture.ocr_ms }} ms · 规则 {{ state.capture.advice_ms ?? '—' }} ms
        <span v-if="state.capture.performance"> · 助手进程 CPU {{ state.capture.performance.cpu_pct }}% · {{ state.capture.performance.rss_mib ?? '—' }} MiB</span>
      </p>
      </template>
    </template>
    </div>
    <PcChatPanel v-if="running && !replaying" :active="canAsk" :companion="companion"
                 :quiet="hud?.mode === 'roll_down_minimal'" :finals="hud?.mode === 'finals_positioning'" />
    <USheet :model-value="previewOpen" title="识别区域" :width="920" @update:model-value="previewClosed">
      <div v-if="preview" class="roi-preview">
        <img :src="preview.image" alt="当前游戏窗口和识别区域" />
        <span v-for="(region, key) in preview.regions" :key="key"
              :style="{left: region[0] * 100 + '%', top: region[1] * 100 + '%', width: region[2] * 100 + '%', height: region[3] * 100 + '%'}">
          {{ key }}
        </span>
      </div>
    </USheet>
  </div>
</template>

<style scoped>
.pc-coach { height: 100%; min-height: 0; display: flex; flex-direction: column; }
.pc-body { overflow: auto; min-height: 0; flex: 1 1 auto; padding: var(--space-5); display: grid; align-content: start; gap: var(--space-3); }
:global(.pc-companion-window #app) { height: 100vh; }
.companion .pc-body { padding: var(--space-3); min-width: 0; }
.companion .coach-grid { grid-template-columns: minmax(0, 1fr); }
.companion-title { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); }
.round-summary, .shop-row, .ask, .comp-row { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-3); }
.scout-control { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); }
.round-summary strong { font-size: var(--font-lg); color: var(--text); }
.shop-row > span { flex: 1 0 92px; padding: var(--space-2); background: var(--surface); border: 1px solid var(--separator); border-radius: var(--radius-sm); display: flex; align-items: center; gap: var(--space-2); }
.shop-row > span.gold_core { border-color: #f5c542; }
.shop-row > span.blue_flex { border-color: #38bdf8; }
.shop-row > span.red_deny { border-color: #f43f5e; }
.shop-row > span .shop-mark { margin-inline-start: auto; }
.coach-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-3); }
.coach-card { border: 1px solid var(--separator); border-radius: var(--radius-md); background: var(--surface); padding: var(--space-4); display: grid; align-content: start; gap: var(--space-2); }
.priority { border-color: var(--accent); }
.rolldown { border-color: #f5c542; }
.rolldown h2 { font-size: var(--font-lg); color: #f5c542; }
.rolldown.stop-met, .rolldown.stop-met h2 { border-color: #34d399; color: #34d399; }
.roll-footer, .shop-legend, .rank-mode { display: flex; align-items: center; gap: var(--space-3); flex-wrap: wrap; }
.roll-footer button { margin-inline-start: auto; }
.roll-gold { font-variant-numeric: tabular-nums; }
.shop-legend { font-size: var(--font-xs); }
.core-label, .third-line { color: #f5c542; }
.flex-label, .unlock-tip { color: #38bdf8; }
.deny-label { color: #fb7185; }
.opponent-row { display: grid; grid-template-columns: 1fr auto; gap: var(--space-1) var(--space-2); padding: var(--space-2) 0; border-top: 1px solid var(--separator); }
.opponent-row > p, .position-preview { grid-column: 1 / -1; }
.position-preview { position: relative; height: 96px; border: 1px solid var(--separator); border-radius: var(--radius-sm); background: var(--canvas); }
.position-preview span { position: absolute; transform: translate(-50%, -50%); padding: 1px 4px; border-radius: 3px; background: var(--accent-soft); font-size: 10px; }
.coach-card h2 { margin: 0; font-size: var(--font-md); }
.coach-card p, .coach-card ul { margin: 0; line-height: 1.55; }
.coach-card ul { padding-inline-start: var(--space-4); }
.comp-row > div { flex: 1; }
.comp-row, .augment-row { padding: var(--space-2) 0; border-bottom: 1px solid var(--separator); }
.augment-row .u-badge { margin-inline-start: var(--space-2); }
.subtle, .shop-row small { color: var(--secondary); font-size: var(--font-xs); }
.ask input { flex: 1 1 220px; }
.telemetry { margin: 0; }
.roi-preview { position: relative; margin: var(--space-2); }
.roi-preview img { display: block; width: 100%; }
.roi-preview span { position: absolute; border: 1px solid #73d8ff; color: #abf0ff; text-shadow: 0 1px 2px #000; font-size: 10px; overflow: hidden; }
</style>
