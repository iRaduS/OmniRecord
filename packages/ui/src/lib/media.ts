/**
 * Read a clip's duration in the browser with a hidden <video>, before anything is uploaded. Null when
 * the browser can't decode it. Shared by the fan page and the dashboard (checkClipFile then decides).
 */
export function readDuration(file: File): Promise<number | null> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const v = document.createElement('video');
    v.preload = 'metadata';
    v.muted = true;
    const done = (d: number | null) => {
      URL.revokeObjectURL(url);
      v.removeAttribute('src');
      v.load();
      resolve(d);
    };
    v.onloadedmetadata = () => {
      // Some phones report Infinity until the end is seeked to.
      if (Number.isFinite(v.duration)) return done(v.duration);
      v.currentTime = 1e7;
      v.ontimeupdate = () => done(Number.isFinite(v.duration) ? v.duration : null);
    };
    v.onerror = () => done(null);
    setTimeout(() => done(null), 8000);
    v.src = url;
  });
}
