import React from 'react';
import { AbsoluteFill, Audio, Sequence, interpolate, staticFile } from 'remotion';
import { Enter, Grain } from './kit';
import { Close, Feo, Moat, Pick } from './scenes/outro';
import { Event, Fan, Live } from './scenes/flow';
import { Open, Problem, Reveal } from './scenes/intro';
import { OmniMix, Personas, Swarm } from './scenes/ai';
import { FPS, LEAD, MANIFEST, SCENES, TOTAL, type SceneId } from './timeline';

const VIEW: Record<SceneId, { C: React.FC; enter: 'cut' | 'fade' | 'rise' | 'none' }> = {
  open: { C: Open, enter: 'none' },
  problem: { C: Problem, enter: 'cut' },
  reveal: { C: Reveal, enter: 'fade' },
  event: { C: Event, enter: 'cut' },
  fan: { C: Fan, enter: 'cut' },
  live: { C: Live, enter: 'cut' },
  personas: { C: Personas, enter: 'rise' },
  omnimix: { C: OmniMix, enter: 'cut' },
  swarm: { C: Swarm, enter: 'fade' },
  feo: { C: Feo, enter: 'cut' },
  pick: { C: Pick, enter: 'rise' },
  moat: { C: Moat, enter: 'cut' },
  close: { C: Close, enter: 'fade' },
};

/** Narration intervals in absolute frames, for ducking the music under the voice. */
const VO = SCENES.filter((s) => s.vo).map((s) => [s.from + LEAD, s.from + LEAD + Math.round(s.voDuration * FPS)] as const);

function musicVolume(f: number): number {
  const base = 0.5;
  const duck = 0.17;
  let d = Infinity;
  for (const [a, b] of VO) {
    if (f >= a && f <= b) return duck;
    d = Math.min(d, f < a ? a - f : f - b);
  }
  const v = interpolate(d, [0, 14], [duck, base], { extrapolateRight: 'clamp' });
  const fadeIn = interpolate(f, [0, 30], [0, 1], { extrapolateRight: 'clamp' });
  const fadeOut = interpolate(f, [TOTAL - 60, TOTAL], [1, 0], { extrapolateLeft: 'clamp' });
  return v * fadeIn * fadeOut;
}

export const Pitch: React.FC = () => (
  <AbsoluteFill style={{ backgroundColor: '#1C0B16' }}>
    {SCENES.map((s) => {
      const { C, enter } = VIEW[s.id];
      return (
        <Sequence key={s.id} from={s.from} durationInFrames={s.durationInFrames} name={s.id}>
          <Enter kind={enter}>
            <C />
          </Enter>
          {s.vo && (
            <Sequence from={LEAD} layout="none" name={`vo-${s.id}`}>
              <Audio src={staticFile(s.vo)} volume={1} />
            </Sequence>
          )}
        </Sequence>
      );
    })}
    {MANIFEST.music && <Audio src={staticFile(MANIFEST.music.file)} volume={musicVolume} />}
    <Grain opacity={0.035} />
  </AbsoluteFill>
);

/** One scene alone, for checking it in the Studio. */
export const SceneOnly: React.FC<{ id: SceneId }> = ({ id }) => {
  const s = SCENES.find((x) => x.id === id)!;
  const { C } = VIEW[id];
  return (
    <AbsoluteFill>
      <C />
      {s.vo && (
        <Sequence from={LEAD} layout="none">
          <Audio src={staticFile(s.vo)} />
        </Sequence>
      )}
    </AbsoluteFill>
  );
};
