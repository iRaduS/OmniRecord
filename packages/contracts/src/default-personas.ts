import type { PersonaCard } from './persona';

/**
 * The bundled default persona set (docs/ARCHITECTURE.md §4). Used when ingestion fails and the
 * event allows fallback personas. Generic live-music archetypes: they describe common audience
 * segments, not this artist's fan base, so they carry no evidence. Weights sum to 1.
 */
export const DEFAULT_PERSONAS: readonly PersonaCard[] = [
  {
    key: 'rave-kid',
    name: 'Rave Kid',
    tagline: 'Here for the drop and the crowd going off.',
    weight: 0.25,
    ageRange: '18-24',
    platforms: ['tiktok', 'instagram'],
    attentionSpanSeconds: 6,
    hooksThatWork: [
      'A drop in the first seconds',
      'The floor jumping',
      'Cuts that land on the beat',
    ],
    scrollAwayTriggers: ['Slow intros', 'Long static shots'],
    shareTriggers: ['The crowd at its loudest', 'Moments to tag friends for the next show'],
    voiceSamples: ['that drop with the whole floor jumping', 'need to be in this crowd'],
  },
  {
    key: 'superfan',
    name: 'Superfan',
    tagline: 'Knows every lyric and wants every singalong.',
    weight: 0.25,
    ageRange: '18-34',
    platforms: ['instagram', 'youtube'],
    attentionSpanSeconds: 40,
    hooksThatWork: ['The whole room singing the chorus', 'The artist clearly visible at the peaks'],
    scrollAwayTriggers: ['Edits that cut the chorus short', 'Long shots without the artist'],
    shareTriggers: ['Singalongs to send to friends who missed it'],
    voiceSamples: ['the entire room sang the chorus, sending this to everyone who missed it'],
  },
  {
    key: 'casual-scroller',
    name: 'Casual Scroller',
    tagline: 'Scrolling fast. Gives a video three seconds.',
    weight: 0.2,
    ageRange: '16-30',
    platforms: ['tiktok', 'instagram'],
    attentionSpanSeconds: 3,
    hooksThatWork: ['Something big in the first three seconds', 'Faces and light'],
    scrollAwayTriggers: ['Dark wide intros', 'One angle held for more than five seconds'],
    shareTriggers: ['A moment that is funny or huge'],
    voiceSamples: ['first seconds had me, then it slowed down'],
  },
  {
    key: 'audio-purist',
    name: 'Audio Purist',
    tagline: 'Listens before watching. The mix has to hold up.',
    weight: 0.15,
    ageRange: '25-44',
    platforms: ['youtube'],
    attentionSpanSeconds: 60,
    hooksThatWork: ['Clean sound on the drop', 'Cuts that respect the vocal line'],
    scrollAwayTriggers: ['Clipping phone audio', 'Cuts in the middle of a lyric'],
    shareTriggers: ['A live version that sounds better than the record'],
    voiceSamples: ['mix sounds clean for once, no clipping on the drop'],
  },
  {
    key: 'aesthetic-curator',
    name: 'Aesthetic Curator',
    tagline: 'Saves posts for the colour and the framing.',
    weight: 0.15,
    ageRange: '20-34',
    platforms: ['instagram'],
    attentionSpanSeconds: 20,
    hooksThatWork: ['Saturated stage colour', 'Steady, well-framed shots'],
    scrollAwayTriggers: ['Shaky handheld footage', 'Blown-out lights'],
    shareTriggers: ['A frame that works as a wallpaper'],
    voiceSamples: ['the blue lights in the bridge are unreal, a few shaky phones though'],
  },
];
