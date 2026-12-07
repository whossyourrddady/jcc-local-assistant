import { ref } from 'vue';
import { isWindows } from '../platform';
export const settingsOpen = ref(false);
const initialSection = isWindows ? 'data' : 'vision';
export const settingsSection = ref(initialSection);
export function openSettings(section = initialSection) {
    settingsSection.value = section;
    settingsOpen.value = true;
}
