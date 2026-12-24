import { useEffect, useState } from 'react';

const KEY = 'medtriage-theme';

const saved = () => {
  try {
    return localStorage.getItem(KEY) === 'night' ? 'night' : 'day';
  } catch {
    return 'day'; // storage blocked: the switch still works for this visit
  }
};

/** Day / night mode of the v2 screens. The choice is kept on this device. */
export default function useTheme() {
  const [theme, setTheme] = useState(saved);
  useEffect(() => {
    try {
      localStorage.setItem(KEY, theme);
    } catch {
      /* not saved */
    }
  }, [theme]);
  return [theme, () => setTheme((t) => (t === 'night' ? 'day' : 'night'))];
}
