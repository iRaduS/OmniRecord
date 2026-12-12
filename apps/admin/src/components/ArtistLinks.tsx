import {
  ARTIST_PLATFORMS,
  ARTIST_PLATFORM_LABEL,
  ArtistLinksInputSchema,
  type ArtistLinks,
  type ArtistPlatform,
} from '@omnirecord/contracts';
import {
  Button,
  Dialog,
  DialogClose,
  DialogContent,
  ErrorState,
  Field,
  Input,
} from '@omnirecord/ui';
import { useEffect, useState, type FormEvent } from 'react';
import { errorMessage } from '../api/client';
import { useSaveArtistLinks } from '../api/queries';
import { LINK_EXAMPLE, emptyLinks, linkErrors, type LinkValues } from './artistLinkRules';

/** The three profile links: YouTube, Instagram and TikTok. */
export function LinkFields({
  values,
  errors,
  onChange,
}: {
  values: LinkValues;
  errors: Partial<Record<ArtistPlatform, string>>;
  onChange: (platform: ArtistPlatform, value: string) => void;
}) {
  return (
    <>
      {ARTIST_PLATFORMS.map((p) => (
        <Field key={p} label={`${ARTIST_PLATFORM_LABEL[p]} link`} error={errors[p]}>
          <Input
            type="url"
            inputMode="url"
            autoComplete="off"
            spellCheck={false}
            placeholder={LINK_EXAMPLE[p]}
            value={values[p]}
            onChange={(e) => onChange(p, e.target.value)}
          />
        </Field>
      ))}
    </>
  );
}

/** Edit the artist's links from the Personas tab. Saved links apply to the next build. */
export function ArtistLinksDialog({
  orgId,
  eventId,
  artist,
  open,
  onOpenChange,
}: {
  orgId: string;
  eventId: string;
  artist: { id: string; name: string; links: ArtistLinks };
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const save = useSaveArtistLinks(orgId, eventId);
  const [values, setValues] = useState<LinkValues>(emptyLinks);
  const [errors, setErrors] = useState<Partial<Record<ArtistPlatform, string>>>({});
  const [failure, setFailure] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setValues({
      youtube: artist.links.youtube ?? '',
      instagram: artist.links.instagram ?? '',
      tiktok: artist.links.tiktok ?? '',
    });
    setErrors({});
    setFailure(null);
  }, [open, artist.links]);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const next = linkErrors(values);
    setErrors(next);
    if (Object.keys(next).length) return;
    setFailure(null);
    save.mutate(
      { artistId: artist.id, links: values },
      {
        onSuccess: () => onOpenChange(false),
        onError: (err) => setFailure(errorMessage(err)),
      },
    );
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        title={`${artist.name}'s profiles`}
        description="Personas are built from these public profiles. Changes count from the next build."
      >
        <form onSubmit={submit} noValidate className="flex flex-col gap-5">
          {failure ? (
            <ErrorState compact title="The links weren't saved." reason={failure} />
          ) : null}
          <LinkFields
            values={values}
            errors={errors}
            onChange={(p, value) => setValues((v) => ({ ...v, [p]: value }))}
          />
          <div className="flex flex-wrap justify-end gap-3">
            <DialogClose asChild>
              <Button type="button" variant="ghost">
                Cancel
              </Button>
            </DialogClose>
            <Button type="submit" loading={save.isPending} loadingLabel="Saving the links">
              Save links
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}
