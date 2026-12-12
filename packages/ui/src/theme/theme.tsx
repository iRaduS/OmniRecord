import { Monitor, Moon, Sun } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { Segmented } from '../components/controls';

export type ThemeSetting = 'light' | 'dark' | 'system';
const KEY = 'omni-theme';

function systemDark() {
  return window.matchMedia('(prefers-color-scheme: dark)').matches;
}

function apply(setting: ThemeSetting) {
  const dark = setting === 'dark' || (setting === 'system' && systemDark());
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
}

/** The boot script in index.html sets data-theme before first paint; this hook keeps it in sync afterwards. */
export function useTheme() {
  const [setting, setSetting] = useState<ThemeSetting>(() => {
    const v = typeof localStorage !== 'undefined' ? localStorage.getItem(KEY) : null;
    return v === 'light' || v === 'dark' ? v : 'system';
  });
  const [resolved, setResolved] = useState<'light' | 'dark'>(() =>
    typeof document !== 'undefined' && document.documentElement.dataset.theme === 'dark'
      ? 'dark'
      : 'light',
  );

  useEffect(() => {
    apply(setting);
    setResolved(document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light');
    if (setting !== 'system') return;
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const on = () => {
      apply('system');
      setResolved(mq.matches ? 'dark' : 'light');
    };
    mq.addEventListener('change', on);
    return () => mq.removeEventListener('change', on);
  }, [setting]);

  const set = useCallback((v: ThemeSetting) => {
    localStorage.setItem(KEY, v);
    setSetting(v);
  }, []);

  return { setting, resolved, setTheme: set };
}

/** Light, Dark, System. Compact mode shows icons only, still with accessible names. */
export function ThemeToggle({ compact = false }: { compact?: boolean }) {
  const { setting, setTheme } = useTheme();
  const opts = [
    { value: 'light' as const, label: 'Light', icon: <Sun aria-hidden /> },
    { value: 'dark' as const, label: 'Dark', icon: <Moon aria-hidden /> },
    { value: 'system' as const, label: 'System', icon: <Monitor aria-hidden /> },
  ];
  return (
    <Segmented
      label="Theme"
      value={setting}
      onValueChange={setTheme}
      options={compact ? opts.map((o) => ({ ...o, label: o.label })) : opts}
      className={compact ? '[&_button>span]:sr-only [&_button]:px-2.5' : undefined}
    />
  );
}

/** The inline boot script for index.html (DESIGN §14), exported for reference and tests. */
export const THEME_BOOT_SCRIPT = `(function(){var s=localStorage.getItem('omni-theme')||'system';var d=s==='dark'||(s==='system'&&matchMedia('(prefers-color-scheme: dark)').matches);document.documentElement.dataset.theme=d?'dark':'light';})();`;
