import { CreateEventBodySchema, type ArtistPlatform } from '@omnirecord/contracts';
import {
  Button,
  Dialog,
  DialogClose,
  DialogContent,
  ErrorState,
  Field,
  Input,
} from '@omnirecord/ui';
import { useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { errorMessage } from '../api/client';
import { useCreateEvent } from '../api/queries';
import { LinkFields } from './ArtistLinks';
import { emptyLinks, linkErrors, type LinkValues } from './artistLinkRules';

type Key = 'artist' | 'title' | 'venue' | 'city' | 'startsAt';

const REQUIRED: Record<Key, string> = {
  artist: "Enter the artist's name.",
  title: 'Name the event, like Live at Arena.',
  venue: 'Enter the venue.',
  city: 'Enter the city.',
  startsAt: 'Pick the date and start time.',
};

/** Create an event: the artist (name and profile links) and the night itself. */
export function CreateEventDialog({
  orgId,
  open,
  onOpenChange,
}: {
  orgId: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const nav = useNavigate();
  const create = useCreateEvent(orgId);
  const [v, setV] = useState<Record<Key, string>>({
    artist: '',
    title: '',
    venue: '',
    city: '',
    startsAt: '',
  });
  const [links, setLinks] = useState<LinkValues>(emptyLinks);
  const [errors, setErrors] = useState<Partial<Record<Key | ArtistPlatform, string>>>({});
  const [failure, setFailure] = useState<string | null>(null);

  const set = (k: Key) => (e: React.ChangeEvent<HTMLInputElement>) =>
    setV((prev) => ({ ...prev, [k]: e.target.value }));

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const next: typeof errors = { ...linkErrors(links) };
    (Object.keys(REQUIRED) as Key[]).forEach((k) => {
      if (!v[k].trim()) next[k] = REQUIRED[k];
    });
    const startsAt = v.startsAt ? new Date(v.startsAt) : null;
    if (startsAt && Number.isNaN(startsAt.getTime())) next.startsAt = REQUIRED.startsAt;
    const body = {
      title: v.title,
      venue: v.venue,
      city: v.city,
      startsAt: startsAt && !Number.isNaN(startsAt.getTime()) ? startsAt.toISOString() : '',
      artist: { name: v.artist, links },
    };
    if (!Object.keys(next).length) {
      // The API validates with the same schema; anything left is shown on its field.
      const parsed = CreateEventBodySchema.safeParse(body);
      if (!parsed.success)
        for (const i of parsed.error.issues) {
          const k = (i.path[0] === 'artist' ? (i.path[2] ?? 'artist') : i.path[0]) as Key;
          next[k] ??= i.message;
        }
    }
    setErrors(next);
    if (Object.keys(next).length) return;
    setFailure(null);
    create.mutate(body, {
      onSuccess: (event) => {
        onOpenChange(false);
        nav(`/o/${orgId}/events/${event.id}`);
      },
      onError: (err) => setFailure(errorMessage(err)),
    });
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        title="Create an event"
        description="One artist, one night. The upload link and QR code open once the song is in."
      >
        <form onSubmit={submit} noValidate className="flex flex-col gap-5">
          {failure ? (
            <ErrorState compact title="The event wasn't created." reason={failure} />
          ) : null}
          <Field label="Artist" error={errors.artist}>
            <Input autoComplete="off" value={v.artist} onChange={set('artist')} />
          </Field>
          <Field label="Event name" hint="Fans see it on the upload page." error={errors.title}>
            <Input autoComplete="off" value={v.title} onChange={set('title')} />
          </Field>
          <div className="grid gap-5 sm:grid-cols-2">
            <Field label="Venue" error={errors.venue}>
              <Input autoComplete="off" value={v.venue} onChange={set('venue')} />
            </Field>
            <Field label="City" error={errors.city}>
              <Input autoComplete="address-level2" value={v.city} onChange={set('city')} />
            </Field>
          </div>
          <Field label="Date and start time" error={errors.startsAt}>
            <Input type="datetime-local" value={v.startsAt} onChange={set('startsAt')} />
          </Field>
          <fieldset className="flex flex-col gap-5 border-t border-border pt-5">
            <legend className="sr-only">Artist profiles</legend>
            <div className="flex flex-col gap-1">
              <h3 className="text-sm font-semibold">Artist profiles</h3>
              <p className="text-sm text-muted-foreground">
                The personas are built from these public profiles. Add at least one before you build
                them; you can change them later.
              </p>
            </div>
            <LinkFields
              values={links}
              errors={errors}
              onChange={(p, value) => setLinks((l) => ({ ...l, [p]: value }))}
            />
          </fieldset>
          <div className="flex flex-wrap justify-end gap-3">
            <DialogClose asChild>
              <Button type="button" variant="ghost">
                Cancel
              </Button>
            </DialogClose>
            <Button type="submit" loading={create.isPending} loadingLabel="Creating the event">
              Create event
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}
