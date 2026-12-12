/**
 * Demo content for VITE_USE_FIXTURES=true. Everything here is fictional and reproduces the canvas demo
 * (design/reference/encore_geometry.py): the artist "Selene Arcade", the org "Northside Live", 8 candidates,
 * 5 personas, FEO 84 / 79 / 71, and Video C polarizing because Casual Scroller leaves at 0:06.
 */
import { retentionFromWatches } from '@omnirecord/ui/brand';
import type { Criterion } from '@omnirecord/contracts';
import type { CandidateResult, Persona, PersonasResponse } from '@omnirecord/contracts';

export const DUR = 181;
export const ORG = { id: 'org-northside', name: 'Northside Live' };
export const ORG2 = { id: 'org-harbour', name: 'Harbour Records' };
export const USER = {
  id: 'user-1',
  email: 'producer@northside.example',
  displayName: 'Nadia Lungu',
};

type Crit = Record<Criterion, number>;

export const PERSONAS: Persona[] = [
  {
    id: 'p-rave',
    key: 'rave-kid',
    name: 'Rave Kid',
    weight: 0.28,
    enabled: true,
    tagline: 'Here for the drop and the crowd going off.',
    ageRange: '18–24',
    attentionSpanSeconds: 9,
    hooksThatWork: [
      'A drop in the first five seconds',
      'Wide shots of the floor jumping',
      'Cuts that land on the beat',
    ],
    scrollAwayTriggers: ['Slow intros', 'Long close-ups that kill the energy'],
    shareTriggers: ['The crowd at its loudest'],
    voiceSamples: ['that drop with the whole floor jumping. need to be in this crowd'],
    evidence: [
      'Most comments land on drop moments (sample of 1,200 comments)',
      'Top-engaged posts are crowd shots',
    ],
  },
  {
    id: 'p-super',
    key: 'superfan',
    name: 'Superfan',
    weight: 0.24,
    enabled: true,
    tagline: 'Knows every lyric and wants every singalong.',
    ageRange: '18–34',
    attentionSpanSeconds: 40,
    hooksThatWork: ['The whole room singing the chorus', 'The artist clearly visible at the peaks'],
    scrollAwayTriggers: ['Edits that cut the chorus short', 'Long shots without the artist'],
    shareTriggers: ['Singalongs to send to friends who missed it'],
    voiceSamples: [
      'you can hear the entire arena sing the chorus. sending this to everyone who missed it',
    ],
    evidence: ['Saves and shares peak on singalong clips', 'Comments quote lyrics word for word'],
  },
  {
    id: 'p-casual',
    key: 'casual-scroller',
    name: 'Casual Scroller',
    weight: 0.21,
    enabled: true,
    tagline: 'Scrolling fast. Gives a video three seconds.',
    ageRange: '16–30',
    attentionSpanSeconds: 6,
    hooksThatWork: [
      'Something big in the first three seconds',
      'Faces and light, not dark wide shots',
    ],
    scrollAwayTriggers: ['Slow wide intros', 'One angle held for more than five seconds'],
    shareTriggers: ['A moment that is funny or huge'],
    voiceSamples: ['first minute had me, then it slowed down'],
    evidence: [
      'Median watch time on long posts is 7 seconds',
      'Arrives from the For You feed, not the profile',
    ],
  },
  {
    id: 'p-purist',
    key: 'audio-purist',
    name: 'Audio Purist',
    weight: 0.15,
    enabled: true,
    tagline: 'Listens before watching. The mix has to hold up.',
    ageRange: '25–44',
    attentionSpanSeconds: 60,
    hooksThatWork: ['Clean sound on the drop', 'Cuts that respect the vocal line'],
    scrollAwayTriggers: ['Clipping or distorted phone audio', 'Cuts in the middle of a lyric'],
    shareTriggers: ['A live version that sounds better than the record'],
    voiceSamples: ['mix sounds clean for once, no clipping on the drop'],
    evidence: ['Comments mention sound quality three times more than average'],
  },
  {
    id: 'p-curator',
    key: 'aesthetic-curator',
    name: 'Aesthetic Curator',
    weight: 0.12,
    enabled: true,
    tagline: 'Saves posts for the colour and the framing.',
    ageRange: '20–34',
    attentionSpanSeconds: 20,
    hooksThatWork: ['Saturated stage colour', 'Steady, well-framed shots'],
    scrollAwayTriggers: ['Shaky handheld footage', 'Blown-out lights'],
    shareTriggers: ['A frame that works as a wallpaper'],
    voiceSamples: ['the blue lights at 1:52 are unreal. a few shaky phones though'],
    evidence: ['Highest save rate of any segment', 'Follows photographers and lighting designers'],
  },
];

export const FACTS: NonNullable<PersonasResponse['facts']> = {
  artist: 'Selene Arcade',
  collectedAt: '2026-12-10T09:12:00Z',
  followers: { instagram: 412000, tiktok: 986000, youtube: 156000, spotify: 1240000 },
  engagementRate: { instagram: 0.046, tiktok: 0.081 },
  topCountries: [
    { code: 'RO', share: 0.46 },
    { code: 'MD', share: 0.12 },
    { code: 'IT', share: 0.09 },
    { code: 'DE', share: 0.07 },
    { code: 'ES', share: 0.05 },
  ],
  ageBuckets: [
    { range: '13–17', share: 0.08 },
    { range: '18–24', share: 0.41 },
    { range: '25–34', share: 0.33 },
    { range: '35–44', share: 0.12 },
    { range: '45+', share: 0.06 },
  ],
  topContent: [
    {
      url: 'https://example.com/post/1',
      title: 'Neon Harbour (live at the pier)',
      format: 'Crowd singalong, vertical',
      durationS: 24,
      views: 2400000,
      likes: 310000,
    },
    {
      url: 'https://example.com/post/2',
      format: 'Drop from the pit, vertical',
      durationS: 15,
      views: 1900000,
      likes: 260000,
    },
    {
      url: 'https://example.com/post/3',
      format: 'Backstage walk-on',
      durationS: 31,
      views: 870000,
      likes: 96000,
    },
  ],
  audience: {
    peopleFound: 2140,
    peopleRead: 300,
    fans: 213,
    justLikeTheSong: 39,
    critics: 9,
    unclear: 39,
  },
  notes:
    'Fictional demo data. A young crowd that comes for the drop, with a loyal core who know every lyric.',
};

interface PV {
  ps: number;
  share: number;
  watched: [number, number];
  comment: string;
  why: string;
}

interface CandDef {
  letter: string;
  feo: number;
  absolute: number;
  relative: number;
  craft: number;
  shareIntent: number;
  crit: Crit;
  note: string;
  clips: number;
  fans: number;
  disagreement: number;
  pv: Record<string, PV>;
}

const C3 = (rave: PV, superfan: PV, casual: PV, purist: PV, curator: PV) => ({
  'rave-kid': rave,
  superfan,
  'casual-scroller': casual,
  'audio-purist': purist,
  'aesthetic-curator': curator,
});

export const CANDIDATES: CandDef[] = [
  {
    letter: 'A',
    feo: 84,
    absolute: 81,
    relative: 88,
    craft: 85,
    shareIntent: 71,
    clips: 41,
    fans: 33,
    disagreement: 11,
    crit: {
      hook: 88,
      energy: 86,
      emotion: 82,
      artist: 74,
      crowd: 90,
      sound: 79,
      visual: 72,
      shareable: 85,
    },
    note: 'Strong hook: the lights-up shot lands on the first downbeat. The second verse holds one angle for six seconds; trimming it would lift the middle.',
    pv: C3(
      {
        ps: 91,
        share: 85,
        watched: [181, 181],
        comment: 'that drop at 0:47 with the whole floor jumping. need to be in this crowd',
        why: 'The energy never dips and the drops are cut right on the beat.',
      },
      {
        ps: 89,
        share: 82,
        watched: [181, 181],
        comment:
          'you can hear the entire arena sing the chorus. sending this to everyone who missed it',
        why: 'Every big singalong is in, and the artist is clear at each peak.',
      },
      {
        ps: 63,
        share: 48,
        watched: [74, 96],
        comment: 'first minute had me, then it slowed down',
        why: 'Shots 31 to 38 hold one angle for too long in the second verse.',
      },
      {
        ps: 82,
        share: 64,
        watched: [181, 166],
        comment: 'mix sounds clean for once, no clipping on the drop',
        why: 'Loudness is steady and the cuts never chop a vocal line.',
      },
      {
        ps: 76,
        share: 62,
        watched: [142, 181],
        comment: 'the blue lights at 1:52 are unreal. a few shaky phones though',
        why: 'Beautiful colour in the bridge; two handheld shots shake.',
      },
    ),
  },
  {
    letter: 'B',
    feo: 79,
    absolute: 77,
    relative: 80,
    craft: 82,
    shareIntent: 63,
    clips: 37,
    fans: 29,
    disagreement: 14,
    crit: {
      hook: 80,
      energy: 84,
      emotion: 76,
      artist: 81,
      crowd: 78,
      sound: 83,
      visual: 80,
      shareable: 74,
    },
    note: 'Best artist coverage of the set, with clean cuts on the beat. The intro takes eight seconds to reach the stage.',
    pv: C3(
      {
        ps: 84,
        share: 72,
        watched: [181, 168],
        comment: 'clean cuts on every drop, felt like being there',
        why: 'Energy holds and the cuts land on the beat, though the intro is slow.',
      },
      {
        ps: 90,
        share: 80,
        watched: [181, 181],
        comment: 'finally an edit where you actually see her on stage',
        why: 'The artist is on screen at every big moment.',
      },
      {
        ps: 52,
        share: 35,
        watched: [41, 58],
        comment: 'took too long to get going',
        why: 'Eight seconds before the stage shows up; gone by 0:41.',
      },
      {
        ps: 70,
        share: 52,
        watched: [120, 104],
        comment: 'vocals get buried in the second half',
        why: 'The mix drops behind the crowd noise after the second chorus.',
      },
      {
        ps: 88,
        share: 74,
        watched: [181, 181],
        comment: 'every shot is framed like a poster',
        why: 'Steady shots and great colour all the way through.',
      },
    ),
  },
  {
    letter: 'C',
    feo: 71,
    absolute: 72,
    relative: 62,
    craft: 80,
    shareIntent: 54,
    clips: 35,
    fans: 27,
    disagreement: 27,
    crit: {
      hook: 58,
      energy: 79,
      emotion: 80,
      artist: 77,
      crowd: 75,
      sound: 81,
      visual: 76,
      shareable: 70,
    },
    note: 'Great sound and a strong ending, but the first six seconds are a slow wide shot that loses casual viewers.',
    pv: C3(
      {
        ps: 76,
        share: 58,
        watched: [150, 131],
        comment: 'the ending is huge but the start drags',
        why: 'Great energy once it gets going; the ending carries it.',
      },
      {
        ps: 88,
        share: 78,
        watched: [181, 181],
        comment: 'the full outro singalong. chills',
        why: 'It keeps the whole final chorus, the part to send to everyone.',
      },
      {
        ps: 41,
        share: 18,
        watched: [6, 9],
        comment: 'slow wide shot, scrolled',
        why: 'Six seconds of a dark wide shot. Nothing made me stay.',
      },
      {
        ps: 88,
        share: 70,
        watched: [181, 181],
        comment: 'best sounding edit by far',
        why: 'The audio is clean and the cuts never chop the vocal.',
      },
      {
        ps: 66,
        share: 40,
        watched: [96, 77],
        comment: 'pretty colours but a lot of shaky phones',
        why: 'Beautiful light in the second half; the shaky clips lose me.',
      },
    ),
  },
  ...(
    [
      ['D', 66, 68, 58, 74, 47, 'Lots of crowd, little of the artist; the chorus is cut short.'],
      ['E', 63, 64, 57, 70, 44, 'A steady edit without a peak. The best singalong is missing.'],
      ['F', 60, 61, 55, 66, 40, 'Several clips with clipped audio make the drop sound harsh.'],
      [
        'G',
        56,
        58,
        49,
        62,
        36,
        'Starts in the middle of a verse; the hook arrives after 20 seconds.',
      ],
      ['H', 51, 53, 44, 58, 31, 'Too many similar wide shots back to back; pacing feels flat.'],
    ] as const
  ).map(([letter, feo, absolute, relative, craft, shareIntent, note], i): CandDef => {
    const base = 60 - i * 4;
    const t = (o: number) => Math.max(20, Math.min(181, Math.round(181 - i * 14 - o)));
    return {
      letter,
      feo,
      absolute,
      relative,
      craft,
      shareIntent,
      note,
      clips: 30 - i * 2,
      fans: 25 - i * 2,
      disagreement: 12 + i,
      crit: {
        hook: base + 6,
        energy: base + 10,
        emotion: base + 4,
        artist: base + 2,
        crowd: base + 12,
        sound: base + 3,
        visual: base + 1,
        shareable: base,
      },
      pv: C3(
        {
          ps: absolute + 6,
          share: shareIntent + 8,
          watched: [t(10), t(30)],
          comment: 'good energy but nothing new',
          why: 'Fine pacing, no moment that stands out.',
        },
        {
          ps: absolute + 4,
          share: shareIntent + 10,
          watched: [181, t(20)],
          comment: 'missing my favourite part of the set',
          why: 'The best singalong is cut.',
        },
        {
          ps: absolute - 14,
          share: shareIntent - 18,
          watched: [t(140), t(130)],
          comment: 'lost me early',
          why: 'Nothing big in the first seconds.',
        },
        {
          ps: absolute + 2,
          share: shareIntent - 4,
          watched: [t(40), t(60)],
          comment: 'the sound is rough in places',
          why: 'Some clips clip on the drop.',
        },
        {
          ps: absolute - 2,
          share: shareIntent,
          watched: [t(70), t(50)],
          comment: 'a few nice frames, mostly dark',
          why: 'The light is flat in most shots.',
        },
      ),
    };
  }),
];

/** Small deterministic per-persona offsets so each persona's criteria differ from the candidate mean. */
function personaCriteria(base: Crit, personaIndex: number, letter: string): Crit {
  const out = {} as Crit;
  (Object.keys(base) as Criterion[]).forEach((k, i) => {
    const o = ((personaIndex * 7 + i * 5 + letter.charCodeAt(0)) % 17) - 8;
    out[k] = Math.max(0, Math.min(100, base[k] + o));
  });
  return out;
}

export function buildCandidateScores(
  opts: { failed?: Set<string>; anomalies?: Set<string> } = {},
): CandidateResult[] {
  return CANDIDATES.map((c, ci) => {
    const watches = PERSONAS.map((p) => ({
      key: p.key,
      weight: p.weight,
      watchedUntilS: c.pv[p.key]!.watched,
    }));
    const retention = retentionFromWatches(watches, DUR);
    return {
      id: `cand-${c.letter.toLowerCase()}`,
      letter: c.letter,
      rank: ci + 1,
      status: 'scored',
      durationS: DUR,
      posterUrl: `/demo/clip-${[3, 1, 2, 5, 4, 6, 8, 10][ci] ?? 1}.webp`,
      feo: c.feo,
      absolute: c.absolute,
      relative: c.relative,
      craft: c.craft,
      shareIntent: c.shareIntent,
      criteria: c.crit,
      retention,
      hookRetention: retention[3] ?? null,
      halfLifeS:
        retention.findIndex((r) => r < 0.5) === -1 ? null : retention.findIndex((r) => r < 0.5),
      disagreement: c.disagreement,
      editorNote: c.note,
      credits: { fans: c.fans, clips: c.clips },
      byPersona: PERSONAS.map((p, pi) => {
        const v = c.pv[p.key]!;
        const cellKey = `${p.key}:cand-${c.letter.toLowerCase()}`;
        if (opts.failed?.has(cellKey)) {
          return {
            personaKey: p.key,
            status: 'failed' as const,
            anomaly: false,
            error: 'The model answered twice without valid JSON.',
            personaScore: null,
            taste: null,
            watch: null,
            share: null,
            watchedUntilS: [],
            comment: null,
            why: null,
            criteria: null,
          };
        }
        const watch = Math.round((100 * (v.watched[0] + v.watched[1])) / 2 / DUR);
        const taste = Math.max(
          0,
          Math.min(100, Math.round((v.ps - 0.3 * watch - 0.2 * v.share) / 0.5)),
        );
        return {
          personaKey: p.key,
          status: 'done' as const,
          anomaly: opts.anomalies?.has(cellKey) ?? false,
          error: null,
          personaScore: v.ps,
          taste,
          watch,
          share: v.share,
          watchedUntilS: v.watched,
          comment: v.comment,
          why: v.why,
          criteria: personaCriteria(c.crit, pi, c.letter),
        };
      }),
    };
  });
}

const FIRST = [
  'Ana',
  'Mihai',
  'Ioana',
  'Radu',
  'Elena',
  'Vlad',
  'Sara',
  'Tudor',
  'Irina',
  'Dan',
  'Maria',
  'Luca',
  'Bianca',
  'Andrei',
  'Clara',
  'Ștefan',
  'Oana',
  'Petru',
];
const LAST = [
  'Pop',
  'Ionescu',
  'Marin',
  'Stan',
  'Dobre',
  'Toma',
  'Rusu',
  'Lazăr',
  'Neagu',
  'Ilie',
  'Matei',
  'Sava',
];

export function fanName(i: number) {
  return `${FIRST[i % FIRST.length]} ${LAST[(i * 5) % LAST.length]}`;
}
