<script setup lang="ts">
import SettingsSheet from "./components/SettingsSheet.vue";
import LabelUnitsSheet from "./components/LabelUnitsSheet.vue";
import CalibrateSheet from "./components/CalibrateSheet.vue";
import DatabaseStatsSheet from "./components/DatabaseStatsSheet.vue";
import AppShell from './layout/AppShell.vue';
import ToastHost from './components/ToastHost.vue';
import AlertHost from './components/AlertHost.vue';
import { useRoute } from 'vue-router';
import { isWindows } from './platform';
const route = useRoute();
</script>
<template>
  <RouterView v-if="route.meta.floating" />
  <template v-else>
    <AppShell />
    <SettingsSheet />
    <template v-if="!isWindows">
      <LabelUnitsSheet />
      <CalibrateSheet />
    </template>
    <DatabaseStatsSheet />
    <ToastHost />
    <AlertHost />
  </template>
</template>
