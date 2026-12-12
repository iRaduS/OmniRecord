// ElevenLabs for the pitch video: narration with word timings, music and sound effects.
// Reads ELEVENLABS_API_KEY (or ELEVENLABS) from the environment or the repo's .env; never prints it.
//
//   node scripts/eleven.mjs estimate            timings without audio (2.6 words/s), for building scenes
//   node scripts/eleven.mjs voices              list the account's voices
//   node scripts/eleven.mjs vo <voiceId> [id…]  narration for every scene (or the ids given)
//   node scripts/eleven.mjs music [seconds]     the music bed
//   node scripts/eleven.mjs sfx                 the sound effects listed below
import { readFileSync, writeFileSync, mkdirSync, existsSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';

const ROOT = join(import.meta.dirname, '..');
const AUDIO = join(ROOT, 'public', 'audio');
const MANIFEST = join(AUDIO, 'manifest.json');
const script = JSON.parse(readFileSync(join(ROOT, 'script.json'), 'utf8'));

function apiKey() {
  if (process.env.ELEVENLABS_API_KEY) return process.env.ELEVENLABS_API_KEY;
  const env = join(ROOT, '..', '.env');
  if (existsSync(env)) {
    for (const name of ['ELEVENLABS_API_KEY', 'ELEVENLABS']) {
      const line = readFileSync(env, 'utf8')
        .split('\n')
        .find((l) => l.startsWith(`${name}=`));
      const v = line?.slice(name.length + 1).trim().replace(/^["']|["']$/g, '');
      if (v) return v;
    }
  }
  throw new Error('ELEVENLABS_API_KEY is not set (add it to the repo .env).');
}

async function eleven(path, { method = 'GET', body, query = '' } = {}) {
  const res = await fetch(`https://api.elevenlabs.io${path}${query}`, {
    method,
    headers: { 'xi-api-key': apiKey(), ...(body ? { 'content-type': 'application/json' } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) throw new Error(`${method} ${path}: ${res.status} ${await res.text()}`);
  return res;
}

const readManifest = () =>
  existsSync(MANIFEST) ? JSON.parse(readFileSync(MANIFEST, 'utf8')) : { scenes: {} };
const writeManifest = (m) => {
  mkdirSync(AUDIO, { recursive: true });
  writeFileSync(MANIFEST, JSON.stringify(m, null, 2) + '\n');
};

/** Words with start and end seconds, from ElevenLabs' per-character alignment. */
function wordsFrom(alignment) {
  const { characters: ch, character_start_times_seconds: s, character_end_times_seconds: e } =
    alignment;
  const words = [];
  let cur = null;
  for (let i = 0; i < ch.length; i++) {
    if (/\s/.test(ch[i])) {
      if (cur) words.push(cur), (cur = null);
      continue;
    }
    if (!cur) cur = { w: '', s: s[i], e: e[i] };
    cur.w += ch[i];
    cur.e = e[i];
  }
  if (cur) words.push(cur);
  return words.map((w) => ({ ...w, s: +w.s.toFixed(3), e: +w.e.toFixed(3) }));
}

function probeSeconds(file) {
  const out = execFileSync('ffprobe', [
    '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', file,
  ]);
  return +(+out.toString().trim()).toFixed(3);
}

const [cmd, ...args] = process.argv.slice(2);

if (cmd === 'estimate') {
  const m = readManifest();
  for (const sc of script.scenes) {
    if (m.scenes[sc.id]?.file) continue;
    let t = 0.1;
    const words = sc.text.split(/\s+/).map((w) => {
      const d = Math.max(0.18, w.length * 0.062) + (/[.,:?]$/.test(w) ? 0.28 : 0);
      const word = { w, s: +t.toFixed(3), e: +(t + d - 0.04).toFixed(3) };
      t += d;
      return word;
    });
    m.scenes[sc.id] = { file: null, duration: +t.toFixed(3), words, estimated: true };
  }
  writeManifest(m);
  console.log('estimated', Object.keys(m.scenes).length, 'scenes');
} else if (cmd === 'voices') {
  const r = await (await eleven('/v1/voices')).json();
  for (const v of r.voices)
    console.log(
      v.voice_id,
      '|',
      v.name,
      '|',
      v.category,
      '|',
      Object.values(v.labels ?? {}).join(', '),
    );
} else if (cmd === 'vo') {
  const [voiceId, ...only] = args;
  if (!voiceId) throw new Error('usage: vo <voiceId> [sceneId…]');
  mkdirSync(join(AUDIO, 'vo'), { recursive: true });
  const m = readManifest();
  const list = script.scenes;
  for (let i = 0; i < list.length; i++) {
    const sc = list[i];
    if (only.length && !only.includes(sc.id)) continue;
    const res = await eleven(`/v1/text-to-speech/${voiceId}/with-timestamps`, {
      method: 'POST',
      query: '?output_format=mp3_44100_128',
      body: {
        text: sc.text,
        model_id: script.voice.model,
        previous_text: list[i - 1]?.text,
        next_text: list[i + 1]?.text,
        voice_settings: { stability: 0.42, similarity_boost: 0.8, style: 0.32, use_speaker_boost: true, speed: 1.0 },
      },
    });
    const j = await res.json();
    const file = join(AUDIO, 'vo', `${sc.id}.mp3`);
    const raw = join(AUDIO, 'vo', `${sc.id}.raw.mp3`);
    writeFileSync(raw, Buffer.from(j.audio_base64, 'base64'));
    // ElevenLabs delivers about −23 LUFS; bring the voice to −16 so it sits above the music.
    execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', raw, '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11', '-ar', '44100', '-b:a', '160k', file]);
    rmSync(raw);
    m.scenes[sc.id] = {
      file: `audio/vo/${sc.id}.mp3`,
      duration: probeSeconds(file),
      words: wordsFrom(j.alignment),
      voiceId,
    };
    writeManifest(m);
    console.log('vo', sc.id, m.scenes[sc.id].duration + 's');
  }
} else if (cmd === 'music') {
  const seconds = +(args[0] ?? 130);
  const res = await eleven('/v1/music', {
    method: 'POST',
    query: '?output_format=mp3_44100_128',
    body: {
      prompt:
        'Instrumental for a confident tech product launch film about live concerts and fans. ' +
        'Modern melodic electronic pop around 118 BPM: warm analog synth pads, plucked arpeggios, ' +
        'punchy but light drums, a deep round bass. Starts sparse and intimate, builds steadily, ' +
        'a bright lift about a third of the way in, a fuller euphoric section in the last third, ' +
        'and a clean resolved ending. Leaves room for a narrator: no vocals, no vocal chops, no risers that shout.',
      music_length_ms: seconds * 1000,
      model_id: 'music_v1',
    },
  });
  mkdirSync(AUDIO, { recursive: true });
  const file = join(AUDIO, 'music.mp3');
  writeFileSync(file, Buffer.from(await res.arrayBuffer()));
  const m = readManifest();
  m.music = { file: 'audio/music.mp3', duration: probeSeconds(file) };
  writeManifest(m);
  console.log('music', m.music.duration + 's');
} else if (cmd === 'sfx') {
  const SFX = {
    ping: ['A soft, friendly phone notification ping, short and clean', 0.6],
    whoosh: ['A quick airy whoosh for a fast camera move, soft and modern', 0.8],
    pop: ['A small rounded UI pop, like a card appearing', 0.4],
    click: ['A crisp quiet mouse click', 0.3],
    tick: ['A tiny soft digital tick for a counter', 0.2],
    success: ['A short warm two-note chime for a success confirmation', 0.9],
    crowd: ['A concert crowd cheering and whistling in a large arena, from inside the crowd', 4],
    boom: ['A deep soft cinematic sub boom impact for a logo reveal, warm, not harsh', 2.2],
    shutter: ['A phone camera shutter sound', 0.4],
  };
  mkdirSync(join(AUDIO, 'sfx'), { recursive: true });
  const m = readManifest();
  m.sfx = m.sfx ?? {};
  for (const [name, [text, dur]] of Object.entries(SFX)) {
    if (args.length && !args.includes(name)) continue;
    const res = await eleven('/v1/sound-generation', {
      method: 'POST',
      body: { text, duration_seconds: Math.max(0.5, dur), prompt_influence: 0.5 },
    });
    const file = join(AUDIO, 'sfx', `${name}.mp3`);
    writeFileSync(file, Buffer.from(await res.arrayBuffer()));
    m.sfx[name] = `audio/sfx/${name}.mp3`;
    writeManifest(m);
    console.log('sfx', name);
  }
} else {
  console.log('commands: estimate | voices | vo <voiceId> [ids] | music [s] | sfx [names]');
}
