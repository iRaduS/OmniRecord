import { continueRender, delayRender, staticFile } from 'remotion';

// Self-hosted variable faces, the same files the apps ship. Rendering waits until both are loaded.
const handle = delayRender('Loading fonts');
const faces = [
  new FontFace('Anybody Variable', `url(${staticFile('fonts/anybody-latin-standard-normal.woff2')}) format('woff2')`, {
    weight: '100 900',
    stretch: '50% 150%',
  }),
  new FontFace('Onest Variable', `url(${staticFile('fonts/onest-latin-wght-normal.woff2')}) format('woff2')`, {
    weight: '100 900',
  }),
];
Promise.all(
  faces.map((f) =>
    f.load().then((loaded) => {
      document.fonts.add(loaded);
    }),
  ),
)
  .then(() => continueRender(handle))
  .catch((e) => {
    console.error('Font load failed', e);
    continueRender(handle);
  });
