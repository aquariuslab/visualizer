import { create } from 'zustand';

interface ShellUiState {
  collapsed: boolean;
  toggle: () => void;
}

/** Phones open on the instrument: the shell starts as its `#` pill (hooks stay mounted, one tap opens it). */
function startsCollapsed(): boolean {
  return typeof window !== 'undefined' && typeof window.matchMedia === 'function'
    ? window.matchMedia('(max-width: 600px)').matches
    : false;
}

export const useShellUi = create<ShellUiState>((set) => ({
  collapsed: startsCollapsed(),
  toggle: () => set((state) => ({ collapsed: !state.collapsed })),
}));
