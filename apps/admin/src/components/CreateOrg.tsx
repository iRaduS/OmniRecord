import { CreateOrgBodySchema } from '@omnirecord/contracts';
import {
  Button,
  Dialog,
  DialogClose,
  DialogContent,
  ErrorState,
  Field,
  Input,
  Select,
} from '@omnirecord/ui';
import { useState, type FormEvent, type ReactNode } from 'react';
import { useNavigate } from 'react-router-dom';
import { errorMessage } from '../api/client';
import { useCreateOrg } from '../api/queries';

type Kind = 'organizer' | 'label' | 'artist_team';

const KINDS: { value: Kind; label: string }[] = [
  { value: 'organizer', label: 'Event organizer' },
  { value: 'label', label: 'Record label' },
  { value: 'artist_team', label: "Artist's team" },
];

/** Name and kind of a new organisation; the creator becomes its owner and lands in it. */
export function CreateOrgForm({
  actions,
  onCreated,
}: {
  actions?: ReactNode;
  onCreated?: () => void;
}) {
  const nav = useNavigate();
  const create = useCreateOrg();
  const [name, setName] = useState('');
  const [kind, setKind] = useState<Kind>('organizer');
  const [error, setError] = useState<string | undefined>();
  const [failure, setFailure] = useState<string | null>(null);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const parsed = CreateOrgBodySchema.safeParse({ name, kind });
    if (!parsed.success) {
      setError('Name the organisation, like Northside Live.');
      return;
    }
    setError(undefined);
    setFailure(null);
    create.mutate(parsed.data, {
      onSuccess: (org) => {
        onCreated?.();
        nav(`/o/${org.id}`);
      },
      onError: (err) => setFailure(errorMessage(err)),
    });
  };

  return (
    <form onSubmit={submit} noValidate className="flex flex-col gap-5">
      {failure ? (
        <ErrorState compact title="The organisation wasn't created." reason={failure} />
      ) : null}
      <Field label="Name" hint="Your team sees it in the top bar." error={error}>
        <Input autoComplete="organization" value={name} onChange={(e) => setName(e.target.value)} />
      </Field>
      <div className="flex flex-col gap-2">
        <span className="text-sm font-semibold">What kind of team</span>
        <Select
          label="What kind of team"
          value={kind}
          onValueChange={(v) => setKind(v as Kind)}
          options={KINDS}
        />
      </div>
      <div className="flex flex-wrap justify-end gap-3">
        {actions}
        <Button type="submit" loading={create.isPending} loadingLabel="Creating the organisation">
          Create organisation
        </Button>
      </div>
    </form>
  );
}

export function CreateOrgDialog({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        title="Create an organisation"
        description="A label, an organizer or an artist's team. You become its owner and can invite people next."
      >
        <CreateOrgForm
          onCreated={() => onOpenChange(false)}
          actions={
            <DialogClose asChild>
              <Button type="button" variant="ghost">
                Cancel
              </Button>
            </DialogClose>
          }
        />
      </DialogContent>
    </Dialog>
  );
}
