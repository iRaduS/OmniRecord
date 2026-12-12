/**
 * /kit (dev only): every Encore component in every state, light and dark side by side.
 * This is how the design system is reviewed. The page itself is pinned to light so the dark column can
 * scope data-theme="dark"; popovers, menus and toasts open in a portal and so always show the light theme.
 */
import {
  Avatar,
  Button,
  Card,
  CardTitle,
  Checkbox,
  CheckboxRow,
  Chip,
  ClipTile,
  ConcertFrame,
  CreditsBand,
  CriteriaRadar,
  DialogContent,
  Dialog,
  DialogTrigger,
  EmptyState,
  ErrorState,
  FEOScore,
  Field,
  Formula,
  IconButton,
  Input,
  Lockup,
  Mark,
  NumberRoll,
  PersonaCard,
  PersonaCardSkeleton,
  PersonaSigil,
  Progress,
  QRCard,
  RetentionCurve,
  RunnerUpCard,
  ScoreBreakdownBar,
  Segmented,
  Select,
  Skeleton,
  Slider,
  Spinner,
  SwarmGrid,
  Switch,
  Tabs,
  TabsContent,
  TabsList,
  TabsTrigger,
  TextLink,
  ThemeToggle,
  Tooltip,
  VerdictCard,
  Why,
  WinnerCard,
  Wordmark,
  dropEvents,
  sigilCut,
  stageClass,
  toast,
  toastUndo,
  type CandidateData,
  type PersonaInfo,
  type PersonaSlot,
  type SwarmCell,
} from '@omnirecord/ui';
import { Play, Trash2 } from 'lucide-react';
import { useEffect, useState, type ReactNode } from 'react';
import { CANDIDATES, PERSONAS, buildCandidateScores } from '../fixtures/data';

const personas: PersonaInfo[] = PERSONAS.map((p, i) => ({
  key: p.key,
  name: p.name,
  weight: p.weight,
  slot: (i + 1) as PersonaSlot,
}));
const scores = buildCandidateScores();
const toCandidate = (i: number): CandidateData => {
  const s = scores[i]!;
  const def = CANDIDATES[i]!;
  const hi = [...s.byPersona].sort((a, b) => (b.personaScore ?? 0) - (a.personaScore ?? 0));
  return {
    id: s.id,
    letter: s.letter,
    rank: s.rank,
    durationS: s.durationS,
    feo: s.feo,
    parts: { absolute: s.absolute!, relative: s.relative!, craft: s.craft! },
    shareIntent: s.shareIntent!,
    watchThrough: Math.round((s.retention[s.retention.length - 1] ?? 0) * 100),
    criteria: s.criteria!,
    retention: s.retention,
    drops: dropEvents(
      s.byPersona.map((v) => ({ key: v.personaKey, weight: 0, watchedUntilS: v.watchedUntilS })),
      s.durationS,
    ),
    editorNote: s.editorNote ?? undefined,
    polarizing:
      def.disagreement > 20
        ? {
            spread: def.disagreement,
            high: {
              name: PERSONAS.find((p) => p.key === hi[0]!.personaKey)!.name,
              score: hi[0]!.personaScore!,
            },
            low: {
              name: PERSONAS.find((p) => p.key === hi[hi.length - 1]!.personaKey)!.name,
              score: hi[hi.length - 1]!.personaScore!,
            },
          }
        : undefined,
  };
};

const cells: SwarmCell[] = CANDIDATES.flatMap((c, ci) =>
  PERSONAS.map((p, pi) => {
    const k = ci * 5 + pi;
    const state =
      k < 26 ? 'done' : k < 29 ? 'running' : k === 29 ? 'failed' : k === 12 ? 'anomaly' : 'queued';
    return {
      personaKey: p.key,
      candidateId: `cand-${c.letter.toLowerCase()}`,
      repeats: [
        {
          state: k === 12 ? 'anomaly' : state,
          score: c.pv[p.key]!.ps,
          error: state === 'failed' ? 'The model answered twice without valid JSON.' : null,
        },
      ],
    } as SwarmCell;
  }),
);

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-4 border-t border-border pt-6">
      <h3 className="font-display text-display-xs font-bold font-wider">{title}</h3>
      {children}
    </section>
  );
}

function Row({ children, label }: { children: ReactNode; label?: string }) {
  return (
    <div className="flex flex-col gap-2">
      {label ? <span className="text-xs text-muted-foreground">{label}</span> : null}
      <div className="flex flex-wrap items-center gap-3">{children}</div>
    </div>
  );
}

function Column({ theme }: { theme: 'light' | 'dark' }) {
  const [checked, setChecked] = useState(false);
  const [seg, setSeg] = useState('all');
  const [sel, setSel] = useState('ready');
  const [sw, setSw] = useState(true);
  const [picked, setPicked] = useState<string | null>(null);
  const [roll, setRoll] = useState(0);
  const [verdictRetrying, setVerdictRetrying] = useState(false);
  const p = (s: string) => `${theme}-${s}`;
  return (
    <div
      data-theme={theme}
      className="flex min-w-0 flex-col gap-6 rounded-xl bg-background p-5 text-foreground shadow-[inset_0_0_0_1px_var(--border)] md:p-8"
    >
      <div className="flex items-baseline justify-between">
        <h2 className="font-display text-display-md font-extrabold font-wider">
          {theme === 'light' ? 'Light' : 'Dark, wine'}
        </h2>
        <span className="text-xs text-muted-foreground">data-theme="{theme}"</span>
      </div>

      <Section title="Brand">
        <Row label="Mark: gradient, white on burgundy, ink, violet, 16 px favicon cut">
          <Mark size={56} label="OmniRecord" />
          <span className="grid size-16 place-items-center rounded-md bg-burgundy-700">
            <Mark size={40} variant="white" />
          </span>
          <Mark size={40} variant="ink" />
          <Mark size={40} variant="violet" />
          <Mark size={16} />
        </Row>
        <Row label="Lockup and wordmark">
          <Lockup size={24} />
          <Wordmark className="text-[14px]" />
        </Row>
        <Row label="Persona sigils: 16, 22, 26, 28, 40, 56">
          {[16, 22, 26, 28, 40, 56].map((s) => (
            <PersonaSigil
              key={s}
              personaKey="casual-scroller"
              slot={3}
              size={s}
              label="Casual Scroller sigil"
            />
          ))}
        </Row>
        <Row label="Demo personas, then hashed keys (angle and offset from the key) and a 7th persona folded to neutral">
          {personas.map((pp) => (
            <span key={pp.key} className="flex items-center gap-2 text-xs">
              <PersonaSigil personaKey={pp.key} slot={pp.slot} size={26} />
              {pp.name}
            </span>
          ))}
          {['night-owl', 'festival-family'].map((k, i) => (
            <span key={k} className="flex items-center gap-2 text-xs tabular">
              <PersonaSigil personaKey={k} slot={6 as PersonaSlot} size={26} />
              {k} {sigilCut(k).angle}° {sigilCut(k).offset}
              {i === 1 ? null : null}
            </span>
          ))}
          <span className="flex items-center gap-2 text-xs">
            <PersonaSigil personaKey="vinyl-collector" slot={null} size={26} />
            Other
          </span>
        </Row>
        <div className="grid grid-cols-5 gap-2">
          {[1, 2, 3, 4, 5].map((s) => (
            <div key={s} className="aspect-[9/14] overflow-hidden rounded-md">
              <ConcertFrame seed={s} w={180} h={280} />
            </div>
          ))}
        </div>
      </Section>

      <Section title="Type">
        <p className="font-display text-display-xl font-black font-wide leading-none tracking-[-0.03em]">
          Encore
        </p>
        <p className="font-display text-display-md font-extrabold tracking-[-0.025em] [font-stretch:115%] [font-variation-settings:'wdth'_115]">
          Your fans' top 3 of 8
        </p>
        <p className="font-display text-display-xs font-bold [font-stretch:105%] [font-variation-settings:'wdth'_105]">
          “first minute had me, then it slowed down”
        </p>
        <p className="max-w-[46ch] text-lg">
          Lead: the crowd films it, the fans it is for pick the edit.
        </p>
        <p className="text-base">Body 16/1.5 in Onest. Diacritics: ă â î ș ț Ă Â Î Ș Ț.</p>
        <p className="text-sm font-medium">
          UI 15 medium · <TextLink href="#kit">A link</TextLink> ·{' '}
          <TextLink inline href="#kit">
            an inline link
          </TextLink>
        </p>
        <p className="text-xs text-muted-foreground">Meta 13, muted foreground</p>
        <div className="flex items-end gap-6 font-display font-black font-tall leading-[0.85]">
          <span className="text-score-lg">92</span>
          <span className="text-score-md">64</span>
          <span className="text-score-sm">40</span>
        </div>
      </Section>

      <Section title="Colour tokens">
        <div className="grid grid-cols-[repeat(auto-fill,minmax(120px,1fr))] gap-2 text-xs">
          {[
            'background',
            'card',
            'popover',
            'muted',
            'primary',
            'primary-soft',
            'link',
            'link-soft',
            'destructive',
            'success',
            'warning',
            'border',
            'border-strong',
          ].map((t) => (
            <div key={t} className="flex items-center gap-2">
              <span
                className="size-7 shrink-0 rounded-xs shadow-[inset_0_0_0_1px_var(--border)]"
                style={{ background: `var(--${t})` }}
              />
              {t}
            </div>
          ))}
          {[1, 2, 3, 4, 5, 6].map((n) => (
            <div key={n} className="flex items-center gap-2">
              <span
                className="size-7 shrink-0 rounded-full"
                style={{ background: `var(--persona-${n})` }}
              />
              persona-{n}
            </div>
          ))}
        </div>
        <div className="h-10 rounded-md bg-sunset" aria-label="Sunset gradient" role="img" />
      </Section>

      <Section title="Buttons">
        <Row label="primary, secondary, ghost, destructive, link">
          <Button>Pick Video A</Button>
          <Button variant="secondary">Compare</Button>
          <Button variant="ghost">Cancel</Button>
          <Button variant="destructive">
            <Trash2 aria-hidden />
            Revoke link
          </Button>
          <Button variant="link">See why</Button>
        </Row>
        <Row label="sizes sm 36, md 46, lg 58; icon 44">
          <Button size="sm">Retry</Button>
          <Button size="md">Generate</Button>
          <Button size="lg">Add your clips</Button>
          <IconButton aria-label="Play Video A">
            <Play aria-hidden />
          </IconButton>
        </Row>
        <Row label="focused (ring), disabled, loading (width kept)">
          <Button variant="secondary" className="outline-3 outline-offset-3 outline-ring">
            Focused
          </Button>
          <Button disabled>Generate</Button>
          <Button loading loadingLabel="Picking Video A">
            Pick Video A
          </Button>
          <Button variant="secondary" loading>
            Download PNG
          </Button>
        </Row>
      </Section>

      <Section title="Fields">
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label="Your email" hint="We only use it to credit you." id={p('em')}>
            <Input type="email" defaultValue="ana@example.com" />
          </Field>
          <Field label="Your name" error="Add your name so we can credit you." id={p('nm')}>
            <Input defaultValue="" />
          </Field>
          <Field label="Event title" id={p('dis')}>
            <Input disabled defaultValue="Live at Arena" />
          </Field>
        </div>
        <CheckboxRow checked={checked} onCheckedChange={setChecked}>
          I agree that OmniRecord may use my clips as described above.
        </CheckboxRow>
        <CheckboxRow
          checked={false}
          onCheckedChange={() => {}}
          error="Agree to the terms to continue. Your clips are only used with your consent."
        >
          I agree (error state)
        </CheckboxRow>
        <Row label="checkbox alone: unchecked, checked, disabled">
          <Checkbox aria-label="Unchecked" />
          <Checkbox aria-label="Checked" defaultChecked />
          <Checkbox aria-label="Disabled" disabled />
        </Row>
      </Section>

      <Section title="Chips">
        <Row>
          <Chip tone="soft">Polarizing</Chip>
          <Chip tone="success">Ready</Chip>
          <Chip tone="danger">Too long</Chip>
          <Chip tone="warning">Score and comment disagree</Chip>
          <Chip tone="live">Scoring, 31 of 40</Chip>
          <Chip tone="neutral">Excluded</Chip>
          <Chip tone="outline">Collecting</Chip>
          <Chip tone="warning">Default personas</Chip>
        </Row>
      </Section>

      <Section title="Controls">
        <Row label="Segmented (filters, theme)">
          <Segmented
            label="Clip filter"
            value={seg}
            onValueChange={setSeg}
            options={[
              { value: 'all', label: 'All' },
              { value: 'ready', label: 'Ready' },
              { value: 'rejected', label: 'Rejected' },
            ]}
          />
          <ThemeToggle />
        </Row>
        <Row label="Select, switch, slider">
          <Select
            label="Status"
            value={sel}
            onValueChange={setSel}
            options={[
              { value: 'ready', label: 'Ready' },
              { value: 'rejected', label: 'Rejected' },
              { value: 'probing', label: 'Checking' },
            ]}
          />
          <Switch checked={sw} onCheckedChange={setSw} aria-label="Include Rave Kid" />
          <Switch disabled aria-label="Disabled switch" />
          <div className="w-56">
            <Slider label="Weight" defaultValue={[28]} max={100} />
          </div>
        </Row>
        <Tabs defaultValue="a">
          <TabsList aria-label="Example tabs">
            <TabsTrigger value="a">Overview</TabsTrigger>
            <TabsTrigger value="b">Clips</TabsTrigger>
            <TabsTrigger value="c">Results</TabsTrigger>
          </TabsList>
          <TabsContent value="a" className="pt-2 text-sm text-muted-foreground">
            Tabs switch instantly, without animation.
          </TabsContent>
          <TabsContent value="b" className="pt-2 text-sm text-muted-foreground">
            Clips tab.
          </TabsContent>
          <TabsContent value="c" className="pt-2 text-sm text-muted-foreground">
            Results tab.
          </TabsContent>
        </Tabs>
      </Section>

      <Section title="Overlays and toasts">
        <Row>
          <Dialog>
            <DialogTrigger asChild>
              <Button variant="secondary">Open dialog</Button>
            </DialogTrigger>
            <DialogContent
              title="Pick Video A?"
              description="The page behind is staged out; focus is trapped and restored."
            >
              <p className="text-sm">33 fans filmed Video A.</p>
              <Button>Pick Video A</Button>
            </DialogContent>
          </Dialog>
          <Dialog>
            <DialogTrigger asChild>
              <Button variant="secondary">Open sheet</Button>
            </DialogTrigger>
            <DialogContent side="bottom" title="Consent" description="Version 2026-12-12.1">
              <p className="text-sm">A sheet from the bottom on phones, centred from 640 px.</p>
            </DialogContent>
          </Dialog>
          <Tooltip content="Casual Scroller scrolls away at 0:06">
            <Button variant="ghost">Tooltip</Button>
          </Tooltip>
          <Why label="Why 84?" title="Why Video A scores 84">
            <Formula>84 = 0.5 × 81 absolute + 0.3 × 88 relative + 0.2 × 85 craft</Formula>
          </Why>
        </Row>
        <Row>
          <Button variant="secondary" onClick={() => toast.success('Weight saved')}>
            Success toast
          </Button>
          <Button
            variant="secondary"
            onClick={() =>
              toast.error("Couldn't exclude the clip. Check your connection and try again.")
            }
          >
            Error toast
          </Button>
          <Button
            variant="secondary"
            onClick={() => toastUndo('Video A picked', () => toast('Pick undone'))}
          >
            Undo toast
          </Button>
        </Row>
      </Section>

      <Section title="States">
        <Row label="Skeletons, shaped like their content">
          <Skeleton className="size-12 rounded-full" />
          <Skeleton className="h-5 w-40" />
          <Skeleton className="h-24 w-40 rounded-lg" />
        </Row>
        <EmptyState title="No clips yet" action={<Button>Show the QR code</Button>}>
          Put the QR code on the screens and the first ones arrive in minutes.
        </EmptyState>
        <ErrorState
          title="OmniMix-1 didn't answer."
          reason="The render timed out after 10 minutes."
          onRetry={() => {}}
          jobId="job-omx-7f2a"
        />
        <Progress value={31} max={40} label="Verdicts" />
        <Progress value={null} label="Waiting for OmniMix-1" />
        <Row>
          <Spinner label="Reading the fan base…" />
          <Avatar initials="NL" label="Signed in as Nadia Lungu" />
          <Avatar initials="AP" size={34} />
        </Row>
      </Section>

      <Section title="Cards">
        <div className="grid gap-4 sm:grid-cols-2">
          <Card>
            <CardTitle>Card</CardTitle>
            <p className="mt-2 text-sm text-muted-foreground">bg-card, rounded-lg, e1.</p>
          </Card>
          <Card interactive>
            <CardTitle>Linked card</CardTitle>
            <p className="mt-2 text-sm text-muted-foreground">Lifts 2 px on hover.</p>
          </Card>
        </div>
      </Section>

      <Section title="Score and charts">
        <Row label="FEO: disc (rank 1, opens Why?), tall numerals (rank 2), scoring (no guessed number)">
          <FEOScore
            value={84}
            rank={1}
            candidateLabel="Video A"
            parts={{ absolute: 81, relative: 88, craft: 85 }}
          />
          <FEOScore
            value={79}
            rank={2}
            candidateLabel="Video B"
            parts={{ absolute: 77, relative: 80, craft: 82 }}
          />
          <FEOScore value={null} rank={1} candidateLabel="Video D" />
        </Row>
        <ScoreBreakdownBar
          feo={84}
          parts={{ absolute: 81, relative: 88, craft: 85 }}
          candidateLabel="Video A"
        />
        <div className="grid gap-6 lg:grid-cols-2">
          <CriteriaRadar
            values={toCandidate(0).criteria!}
            candidateLabel="Video A"
            title="Video A criteria"
          />
          <CriteriaRadar
            values={toCandidate(1).criteria!}
            candidateLabel="Video B"
            tone="link"
            title="Video B criteria (small multiple)"
          />
        </div>
        <RetentionCurve
          title="Predicted retention, Video A"
          retention={toCandidate(0).retention!}
          drops={toCandidate(0).drops!}
          personas={personas}
          candidateLabel="Video A"
        />
        <RetentionCurve
          title="Video C: Casual Scroller leaves at 0:06"
          tone="link"
          retention={toCandidate(2).retention!}
          drops={toCandidate(2).drops!}
          personas={personas}
          candidateLabel="Video C"
        />
        <SwarmGrid
          personas={personas}
          candidates={CANDIDATES.map((c) => ({
            id: `cand-${c.letter.toLowerCase()}`,
            label: `Video ${c.letter}`,
          }))}
          cells={cells}
          onRetry={() => toast('Retry queued')}
        />
      </Section>

      <Section title="Personas and verdicts">
        <div className="grid gap-4 [grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr))]">
          <PersonaCard persona={{ ...PERSONAS[0]!, slot: 1 }} onEnabledChange={() => {}} />
          <PersonaCard
            persona={{ ...PERSONAS[2]!, slot: 3, enabled: false }}
            onEnabledChange={() => {}}
          />
          <PersonaCardSkeleton />
        </div>
        <div className="grid gap-4 [grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr))]">
          <VerdictCard
            candidateLabel="Video A"
            verdict={{
              persona: { ...personas[0]!, slot: 1 },
              state: 'done',
              watchLine: 'watched all 3:01',
              comment: scores[0]!.byPersona[0]!.comment!,
              why: scores[0]!.byPersona[0]!.why!,
              score: {
                score: 91,
                taste: scores[0]!.byPersona[0]!.taste!,
                watch: 100,
                share: 85,
                criteria: scores[0]!.byPersona[0]!.criteria!,
              },
            }}
          />
          <VerdictCard
            verdict={{
              persona: { ...personas[3]!, slot: 4 },
              state: 'anomaly',
              watchLine: 'watched 2:54 on average',
              comment: 'meh, average',
              why: 'Loudness is steady and the cuts never chop a vocal line.',
            }}
          />
          <VerdictCard
            verdict={{
              persona: { ...personas[4]!, slot: 5 },
              state: 'failed',
              error: 'The model answered twice without valid JSON.',
            }}
            retrying={verdictRetrying}
            onRetry={() => {
              setVerdictRetrying(true);
              setTimeout(() => setVerdictRetrying(false), 1500);
            }}
          />
          <VerdictCard verdict={{ persona: { ...personas[1]!, slot: 2 }, state: 'pending' }} />
        </div>
      </Section>

      <Section title="Candidates (press Pick: stage the focus)">
        <div className="flex flex-wrap items-start gap-5">
          <div className={`min-w-0 flex-[999_1_560px] ${stageClass('A', picked)}`}>
            <WinnerCard
              c={toCandidate(0)}
              personas={personas}
              onPick={() => setPicked('A')}
              picked={picked === 'A'}
            />
          </div>
          <div className="flex min-w-0 flex-[1_1_340px] flex-col gap-5">
            <div className={stageClass('B', picked)}>
              <RunnerUpCard c={toCandidate(1)} personas={personas} onPick={() => setPicked('B')} />
            </div>
            <div className={stageClass('C', picked)}>
              <RunnerUpCard c={toCandidate(2)} personas={personas} onPick={() => setPicked('C')} />
            </div>
            {picked ? (
              <Button variant="ghost" onClick={() => setPicked(null)}>
                Undo
              </Button>
            ) : null}
          </div>
        </div>
        <CreditsBand
          fans={33}
          clips={41}
          letter="A"
          action={
            <Button className="bg-burgundy-300 text-wine-950 hover:bg-burgundy-200">
              Download credit list
            </Button>
          }
        />
      </Section>

      <Section title="Clips">
        <div className="grid gap-3 [grid-template-columns:repeat(auto-fill,minmax(150px,1fr))]">
          <ClipTile
            clip={{
              id: '1',
              index: 1,
              durationS: 13.9,
              status: 'ready',
              excluded: false,
              contributors: ['AP', 'MI'],
            }}
            onToggleExclude={() => {}}
            onPlay={() => {}}
          />
          <ClipTile
            clip={{
              id: '2',
              index: 2,
              durationS: 14.2,
              status: 'ready',
              excluded: true,
              contributors: ['IR'],
            }}
            onToggleExclude={() => {}}
          />
          <ClipTile
            clip={{
              id: '3',
              index: 3,
              durationS: null,
              status: 'probing',
              excluded: false,
              contributors: ['DS'],
            }}
          />
          <ClipTile
            clip={{
              id: '4',
              index: 4,
              durationS: 17.2,
              status: 'rejected',
              rejectReason: '17 seconds. Over the 15-second limit.',
              excluded: false,
              contributors: ['VT'],
            }}
          />
          <ClipTile
            clip={{
              id: '5',
              index: 5,
              durationS: null,
              status: 'uploading',
              excluded: false,
              contributors: ['EM'],
            }}
          />
        </div>
      </Section>

      <Section title="Upload link">
        <QRCard
          url="http://localhost:5175/u/k7Q2sV9xSeLeNe"
          state="active"
          windowText="Open 12 Dec, 17:00 to 14 Dec, 23:59"
          onPause={() => {}}
          onRevoke={() => {}}
        />
        <QRCard
          url="http://localhost:5175/u/f3RrYn1ghT"
          state="paused"
          onResume={() => {}}
          onRevoke={() => {}}
        />
        <QRCard url="http://localhost:5175/u/old" state="revoked" onNewLink={() => {}} />
      </Section>

      <Section title="Motion">
        <Row label="Number roll (700 ms, once; final at once under reduced motion)">
          <span className="font-display text-score-md font-black font-tall">
            <NumberRoll key={roll} value={84} />
          </span>
          <Button variant="secondary" onClick={() => setRoll((r) => r + 1)}>
            Replay
          </Button>
        </Row>
        <Row label="Pop and rise (CSS keyframes from theme.css)">
          <span
            key={`pop-${roll}`}
            className="inline-block animate-pop rounded-full bg-primary px-4 py-2 text-sm font-semibold text-primary-foreground"
          >
            Video A picked
          </span>
          <span className="overflow-hidden">
            <span
              key={`rise-${roll}`}
              className="block animate-rise font-display text-display-sm font-extrabold font-wider"
            >
              Rises from a mask
            </span>
          </span>
        </Row>
      </Section>
    </div>
  );
}

export default function Kit() {
  useEffect(() => {
    document.title = 'Kit · OmniRecord';
    const html = document.documentElement;
    const prev = html.dataset.theme;
    html.dataset.theme = 'light';
    return () => {
      if (prev) html.dataset.theme = prev;
    };
  }, []);
  return (
    <div className="min-h-dvh bg-background">
      <header className="sticky top-0 z-40 flex flex-wrap items-center justify-between gap-4 bg-background/90 px-5 py-4 backdrop-blur md:px-8">
        <div className="flex items-center gap-4">
          <Lockup size={19} />
          <span className="text-sm text-muted-foreground">
            Encore kit · every component, every state
          </span>
        </div>
        <span className="text-xs text-muted-foreground">
          Overlays open in a portal and show the light theme
        </span>
      </header>
      <main id="kit" className="grid gap-6 px-4 pb-20 md:px-8 2xl:grid-cols-2">
        <Column theme="light" />
        <Column theme="dark" />
      </main>
    </div>
  );
}
