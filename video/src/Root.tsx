import React from 'react';
import { Composition, Folder } from 'remotion';
import './fonts';
import { Pitch, SceneOnly } from './Pitch';
import { FPS, SCENES, TOTAL } from './timeline';

export const Root: React.FC = () => (
  <>
    <Composition id="Pitch" component={Pitch} durationInFrames={TOTAL} fps={FPS} width={1920} height={1080} />
    <Folder name="Scenes">
      {SCENES.map((s) => (
        <Composition
          key={s.id}
          id={`scene-${s.id}`}
          component={SceneOnly}
          defaultProps={{ id: s.id }}
          durationInFrames={s.durationInFrames}
          fps={FPS}
          width={1920}
          height={1080}
        />
      ))}
    </Folder>
  </>
);
