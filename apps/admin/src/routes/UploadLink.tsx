import {
  Button,
  Dialog,
  DialogClose,
  DialogContent,
  EmptyState,
  QRCard,
  Skeleton,
} from '@omnirecord/ui';
import { useState } from 'react';
import { useCreateLink, useLinkAction, useLinks } from '../api/queries';
import { QueryError } from '../components/states';
import { useEventCtx } from './EventLayout';

const fmt = (iso: string) =>
  new Date(iso).toLocaleString('en-GB', {
    day: 'numeric',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
  });

export default function UploadLinkPage() {
  const { orgId, eventId, event } = useEventCtx();
  const links = useLinks(orgId, eventId);
  const action = useLinkAction(orgId, eventId);
  const create = useCreateLink(orgId, eventId);
  const [confirm, setConfirm] = useState(false);

  if (links.isPending) return <Skeleton className="h-[420px] rounded-xl" />;
  if (links.isError)
    return (
      <QueryError what="the upload link" error={links.error} onRetry={() => void links.refetch()} />
    );
  const link = links.data.items[0];
  if (!link) {
    // The song must be in storage; checking it can still be running.
    const noTrack =
      !event.track || event.track.status === 'pending_upload' || event.track.status === 'rejected';
    return (
      <EmptyState
        title="Create the upload link"
        action={
          <Button
            onClick={() => create.mutate()}
            disabled={noTrack}
            loading={create.isPending}
            loadingLabel="Creating the link"
          >
            Create link
          </Button>
        }
      >
        {noTrack
          ? 'Upload the song first. The link opens once the song is in.'
          : 'One link and QR code for the whole event. Fans need no app and no account.'}
      </EmptyState>
    );
  }
  const busy = action.isPending
    ? (action.variables?.action ?? null)
    : create.isPending
      ? 'new'
      : null;
  return (
    <div className="flex flex-col gap-6">
      <QRCard
        url={link.url}
        state={link.status}
        windowText={
          link.opensAt && link.closesAt
            ? `Open ${fmt(link.opensAt)} to ${fmt(link.closesAt)}, ${link.submissions} submissions`
            : `${link.submissions} submissions`
        }
        busy={busy}
        onPause={() => action.mutate({ linkId: link.id, action: 'pause' })}
        onResume={() => action.mutate({ linkId: link.id, action: 'resume' })}
        onRevoke={() => setConfirm(true)}
        onNewLink={() => create.mutate()}
      />
      <p className="text-sm text-muted-foreground">
        Print the SVG for flyers and wristbands; use the PNG on the venue screens. Pausing stops new
        uploads and keeps the code; revoking ends it for good.
      </p>
      <Dialog open={confirm} onOpenChange={setConfirm}>
        <DialogContent
          title="Revoke this link?"
          description="Fans who scan the code will see that uploads are closed. This can't be undone; you can create a new link afterwards."
        >
          <div className="flex flex-wrap justify-end gap-3">
            <DialogClose asChild>
              <Button variant="ghost">Keep the link</Button>
            </DialogClose>
            <Button
              variant="destructive"
              onClick={() => {
                action.mutate({ linkId: link.id, action: 'revoke' });
                setConfirm(false);
              }}
            >
              Revoke link
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
