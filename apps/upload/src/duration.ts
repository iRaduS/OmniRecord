/** Read a clip's duration on the device with a hidden <video>, before anything is uploaded. */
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

/** A short still from the clip for the disc thumbnail; null if the browser can't decode it. */
export function readThumb(file: File): Promise<string | null> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const v = document.createElement('video');
    v.muted = true;
    v.playsInline = true;
    v.preload = 'auto';
    v.onloadeddata = () => {
      v.currentTime = Math.min(1, (v.duration || 2) / 2);
    };
    v.onseeked = () => {
      try {
        const c = document.createElement('canvas');
        c.width = 108;
        c.height = 108;
        const ctx = c.getContext('2d')!;
        const s = Math.min(v.videoWidth, v.videoHeight);
        ctx.drawImage(v, (v.videoWidth - s) / 2, (v.videoHeight - s) / 2, s, s, 0, 0, 108, 108);
        resolve(c.toDataURL('image/jpeg', 0.7));
      } catch {
        resolve(null);
      }
      URL.revokeObjectURL(url);
    };
    v.onerror = () => resolve(null);
    setTimeout(() => resolve(null), 6000);
    v.src = url;
  });
}
