<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { ChevronDown, ChevronUp, Send } from 'lucide-vue-next';
import { call } from '../bridge/api';
import { bus } from '../bridge/events';
import { useAppStore } from '../stores/app';
import type { PcChatState } from '../types';
import UButton from './ui/UButton.vue';

const props = defineProps<{
  active: boolean;
  quiet: boolean;
  finals: boolean;
  companion: boolean;
}>();
const app = useAppStore();
const question = ref('');
const expanded = ref(false);
const input = ref<HTMLInputElement>();
const transcript = ref<HTMLElement>();
const sending = ref(false);
const applying = ref('');
const seen = ref('');
const turns = computed(() => app.pcChat?.turns ?? []);
const latest = computed(() => turns.value.at(-1));
const streaming = computed(() => latest.value?.status === 'streaming');
const quiet = computed(() => props.quiet || !!app.pcChat?.quiet);
const unread = computed(() => latest.value?.status === 'done' && latest.value.id !== seen.value);
const prompts = computed(() => {
  const state = app.state;
  if (state?.phase === 'carousel') return ['这轮选秀先拿哪个？', '选秀后先做什么？'];
  if (state?.phase === 'augment') return ['这三个强化怎么选？', '哪一格值得刷新？'];
  if (props.finals) return ['下一轮怎么站位？', '现在该卡谁的三星？'];
  if (state?.stage === '2-5') return ['现在拉人口保连胜吗？', '先合哪件过渡装？'];
  if (state?.stage === '4-1') return ['抢牌还是转平替？', '这波 D 到多少金停？'];
  return ['这回合先做什么？', '什么情况值得转阵？'];
});

async function update(name: string, ...args: unknown[]) {
  try { await call(name, ...args); return true; }
  catch { return false; }
}
async function send(text: string) {
  const author = text.trim();
  if (!author || !props.active || quiet.value || sending.value) return;
  sending.value = true;
  expanded.value = true;
  if (await update('pc_chat_send', author)) question.value = '';
  sending.value = false;
}
async function apply(id: string) {
  applying.value = id;
  await update('pc_chat_apply_action', id);
  applying.value = '';
}
async function focus() {
  if (!props.active || quiet.value) return;
  expanded.value = true;
  await nextTick();
  input.value?.focus();
}
const off = bus.on('pc_chat_focus', value => {
  const event = value as { window: string };
  if (event.window === (props.companion ? 'pc-companion' : 'main')) void focus();
});
onBeforeUnmount(off);
onMounted(async () => {
  const start = app.pcChat;
  try {
    const current = await call<PcChatState>('pc_chat_state', { silent: true });
    if (app.pcChat === start) app.pcChat = current;
  } catch { /* 模式仍在启动时由事件补齐。 */ }
});
watch(() => props.finals, value => { if (value) expanded.value = false; });
watch(() => app.pcChat?.session, () => { question.value = ''; seen.value = ''; });
watch([latest, expanded, quiet], async ([turn, open, muted]) => {
  if (open && !muted && turn) {
    if (turn.status === 'done') seen.value = turn.id;
    await nextTick();
    if (transcript.value) transcript.value.scrollTop = transcript.value.scrollHeight;
  }
});
</script>

<template>
  <section v-show="!quiet && active" class="pc-chat" aria-label="对局 AI 对话">
    <div class="chat-head">
      <UButton size="sm" variant="plain" :icon="expanded ? ChevronDown : ChevronUp"
               :aria-expanded="expanded" @click="expanded = !expanded">
        AI 对话 <span v-if="unread" aria-label="有未读回复" class="unread" />
      </UButton>
      <UButton v-if="expanded && streaming" size="sm" @click="update('pc_chat_cancel')">停止回复</UButton>
      <UButton v-else-if="expanded && turns.length" size="sm" variant="plain" @click="update('pc_chat_clear')">清空</UButton>
    </div>
    <div v-if="expanded && turns.length" ref="transcript" class="transcript" role="log" aria-label="对话记录">
      <article v-for="turn in turns" :key="turn.id" class="chat-turn">
        <time :class="{ stale: turn.stale }">{{ turn.anchor }}<span v-if="turn.stale"> · 盘面已变动</span></time>
        <strong>{{ turn.question }}</strong>
        <p v-if="turn.text" class="reply">{{ turn.text }}</p>
        <small v-if="turn.error">{{ turn.error }}<span v-if="turn.text"> · 可继续使用本地建议</span></small>
        <small v-else-if="turn.status === 'streaming' && !turn.text">正在分析这帧局势…</small>
        <small v-else-if="turn.status === 'cancelled'">回复已停止</small>
        <div v-if="turn.proposals.length" class="proposals">
          <UButton v-for="action in turn.proposals" :key="action.id" size="sm" :title="action.reason"
                   :disabled="!action.allowed || !!applying" @click="apply(action.id)">
            {{ action.applied ? '已确认 · ' : action.allowed ? '确认 · ' : '已过期 · ' }}{{ action.label }}
          </UButton>
        </div>
      </article>
    </div>
    <div class="prompts" aria-label="快捷提问">
      <UButton v-for="prompt in prompts" :key="prompt" size="sm" :disabled="sending" @click="send(prompt)">{{ prompt }}</UButton>
    </div>
    <form v-if="!finals || expanded" class="composer" @submit.prevent="send(question)">
      <input ref="input" v-model="question" class="control" aria-label="想问 AI 的问题" maxlength="300" placeholder="这回合怎么打？" />
      <UButton type="submit" :icon="Send" size="sm" :disabled="!question.trim() || sending" :loading="sending">发送</UButton>
    </form>
  </section>
</template>

<style scoped>
.pc-chat { display: grid; gap: var(--space-2); flex: 0 0 auto; min-width: 0; padding: var(--space-2); border-top: 1px solid var(--separator); background: var(--surface); }
.chat-head, .composer, .prompts, .proposals { display: flex; align-items: center; gap: var(--space-2); }
.chat-head { justify-content: space-between; }
.composer input { flex: 1 1 0; min-width: 0; }
.unread { background: #fb7185; width: .5rem; height: .5rem; border-radius: 100%; }
.prompts { overflow-x: auto; }
.prompts button { white-space: nowrap; }
.transcript { display: grid; gap: var(--space-2); overflow: auto; max-height: min(29vh, 280px); }
.chat-turn { display: grid; gap: var(--space-1); min-width: 0; padding: var(--space-2); background: var(--canvas); border-radius: var(--radius-sm); }
.chat-turn time, .chat-turn small { color: var(--secondary); font-size: var(--font-xs); }
.chat-turn .stale { color: var(--tertiary); }
.chat-turn strong, .chat-turn p { overflow-wrap: anywhere; }
.reply { margin: 0; white-space: pre-wrap; line-height: 1.5; }
.proposals { flex-wrap: wrap; }
</style>
