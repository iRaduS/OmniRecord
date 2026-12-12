import type { Invitation, Member, OrgRole } from '@omnirecord/contracts';
import {
  Button,
  Card,
  Chip,
  EmptyState,
  ErrorState,
  Field,
  Input,
  Select,
  Skeleton,
  timeAgo,
  toast,
} from '@omnirecord/ui';
import { Copy, Link2, UserPlus } from 'lucide-react';
import { useEffect, useState, type FormEvent } from 'react';
import { useParams } from 'react-router-dom';
import { errorMessage } from '../api/client';
import {
  useChangeRole,
  useInvitations,
  useInvite,
  useMe,
  useMembers,
  useRemoveMember,
  useRevokeInvite,
} from '../api/queries';
import { AppShell } from '../components/AppShell';
import { QueryError, SectionTitle } from '../components/states';

const ROLE_LABEL: Record<OrgRole, string> = { owner: 'Owner', admin: 'Admin', member: 'Member' };
const ROLE_HELP: Record<OrgRole, string> = {
  owner: 'Everything, including roles and removing people.',
  admin: 'Creates events, links and renders, and invites people.',
  member: 'Sees events, clips and results.',
};

const shortDate = (iso: string) =>
  new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });

async function copy(url: string) {
  try {
    await navigator.clipboard.writeText(url);
    toast.success('Invite link copied');
  } catch {
    toast.error("Couldn't copy. Select the link and copy it yourself.");
  }
}

/** Who is in the org, invites by email, and roles (DESIGN §11, admin). */
export function MembersPage() {
  const { orgId = '' } = useParams();
  const me = useMe();
  const membership = me.data?.memberships.find((m) => m.orgId === orgId);
  const role = membership?.role;
  const isAdmin = role === 'owner' || role === 'admin';
  const isOwner = role === 'owner';
  const members = useMembers(orgId);
  const invites = useInvitations(orgId, isAdmin);

  return (
    <AppShell orgId={orgId}>
      <div className="flex flex-col gap-2 pt-4">
        <h1 className="font-display text-display-lg font-black font-wide tracking-[-0.035em]">
          Members
        </h1>
        <p className="max-w-[60ch] text-muted-foreground">
          {membership ? `${membership.orgName}: ` : ''}
          who can see and run this organisation&apos;s events.
        </p>
      </div>

      {isAdmin ? (
        <InviteCard orgId={orgId} isOwner={isOwner} />
      ) : role ? (
        <p className="text-sm text-muted-foreground">Admins and owners invite people.</p>
      ) : null}

      <SectionTitle
        aside={
          members.data
            ? `${members.data.items.length} ${members.data.items.length === 1 ? 'person' : 'people'}`
            : undefined
        }
      >
        People
      </SectionTitle>
      {members.isPending ? (
        <Skeleton className="h-48 rounded-lg" />
      ) : members.isError ? (
        <QueryError
          what="the members"
          error={members.error}
          onRetry={() => void members.refetch()}
        />
      ) : (
        <MembersTable
          orgId={orgId}
          items={members.data.items}
          myId={me.data?.user.id}
          isOwner={isOwner}
        />
      )}

      {isAdmin ? (
        <>
          <SectionTitle aside="Links work once, for two weeks.">Waiting to join</SectionTitle>
          {invites.isPending ? (
            <Skeleton className="h-24 rounded-lg" />
          ) : invites.isError ? (
            <QueryError
              what="the invites"
              error={invites.error}
              onRetry={() => void invites.refetch()}
            />
          ) : invites.data.items.length === 0 ? (
            <EmptyState title="No open invites">
              Invite someone by email above. If they already have an account, they join at once.
            </EmptyState>
          ) : (
            <InvitesTable orgId={orgId} items={invites.data.items} />
          )}
        </>
      ) : null}
    </AppShell>
  );
}

function InviteCard({ orgId, isOwner }: { orgId: string; isOwner: boolean }) {
  const invite = useInvite(orgId);
  const [email, setEmail] = useState('');
  const [role, setRole] = useState<OrgRole>('member');
  const [error, setError] = useState<string | undefined>();
  const [failure, setFailure] = useState<string | null>(null);
  const [sent, setSent] = useState<Invitation | null>(null);
  useEffect(() => setSent(null), [orgId]);

  const roles = (
    isOwner ? (['member', 'admin', 'owner'] as const) : (['member', 'admin'] as const)
  ).map((r) => ({ value: r, label: ROLE_LABEL[r] }));

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!/^\S+@\S+\.\S+$/.test(email.trim())) {
      setError('Enter their email, like name@label.com.');
      return;
    }
    setError(undefined);
    setFailure(null);
    invite.mutate(
      { email: email.trim(), role },
      {
        onSuccess: (res) => {
          setEmail('');
          setSent(res.status === 'invited' ? res.invitation : null);
        },
        onError: (err) => setFailure(errorMessage(err)),
      },
    );
  };

  return (
    <Card className="flex flex-col gap-5 p-[26px]">
      <div className="flex flex-col gap-1">
        <h2 className="font-display text-display-sm font-extrabold font-wider tracking-[-0.02em]">
          Invite by email
        </h2>
        <p className="text-sm text-muted-foreground">
          Someone with an account joins at once. Anyone else gets a link: they sign up with this
          email and land in the organisation. {ROLE_HELP[role]}
        </p>
      </div>
      {failure ? <ErrorState compact title="No invite was sent." reason={failure} /> : null}
      <form
        onSubmit={submit}
        noValidate
        className="grid gap-4 sm:grid-cols-[minmax(0,1fr)_180px_auto] sm:items-end"
      >
        <Field label="Email" error={error}>
          <Input
            type="email"
            autoComplete="off"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
          />
        </Field>
        <div className="flex flex-col gap-2">
          <span className="text-sm font-semibold">Role</span>
          <Select
            label="Role"
            value={role}
            onValueChange={(v) => setRole(v as OrgRole)}
            options={roles}
          />
        </div>
        <Button type="submit" loading={invite.isPending} loadingLabel="Inviting">
          <UserPlus aria-hidden />
          Invite
        </Button>
      </form>
      {sent ? (
        <div className="flex flex-col gap-3 rounded-lg bg-muted p-4" role="status">
          <p className="text-sm">
            <strong>Send this link to {sent.email}.</strong> There&apos;s no email from OmniRecord
            yet, so share it yourself. It works once, until {shortDate(sent.expiresAt)}.
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <Input readOnly value={sent.url} aria-label="Invite link" className="min-w-0 flex-1" />
            <Button variant="secondary" onClick={() => void copy(sent.url)}>
              <Copy aria-hidden />
              Copy link
            </Button>
          </div>
        </div>
      ) : null}
    </Card>
  );
}

function MembersTable({
  orgId,
  items,
  myId,
  isOwner,
}: {
  orgId: string;
  items: Member[];
  myId: string | undefined;
  isOwner: boolean;
}) {
  const changeRole = useChangeRole(orgId);
  const remove = useRemoveMember(orgId);
  const [confirming, setConfirming] = useState<string | null>(null);
  useEffect(() => {
    if (!confirming) return;
    const t = setTimeout(() => setConfirming(null), 5000);
    return () => clearTimeout(t);
  }, [confirming]);
  return (
    <div
      className="relative overflow-x-auto rounded-lg bg-card shadow-e1"
      tabIndex={0}
      role="region"
      aria-label="Members table"
    >
      <table className="w-full min-w-[720px] text-sm">
        <caption className="sr-only">People in this organisation</caption>
        <thead>
          <tr className="text-left text-xs text-muted-foreground">
            {['Name', 'Email', 'Role', 'Joined', ''].map((h, i) => (
              <th key={i} scope="col" className="border-b border-border px-4 py-3 font-semibold">
                {h || <span className="sr-only">Actions</span>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {items.map((m) => {
            const self = m.userId === myId;
            return (
              <tr key={m.userId} className="border-b border-border last:border-0">
                <td className="px-4 py-2.5 font-medium">
                  <span className="inline-flex items-center gap-2">
                    {m.displayName}
                    {self ? <Chip tone="neutral">You</Chip> : null}
                  </span>
                </td>
                <td className="px-4 py-2.5 text-muted-foreground">{m.email}</td>
                <td className="px-4 py-1.5">
                  {isOwner ? (
                    <Select
                      label={`Role of ${m.displayName}`}
                      value={m.role}
                      onValueChange={(v) =>
                        changeRole.mutate({ userId: m.userId, role: v as OrgRole })
                      }
                      options={(['owner', 'admin', 'member'] as const).map((r) => ({
                        value: r,
                        label: ROLE_LABEL[r],
                      }))}
                      className="w-[140px]"
                    />
                  ) : (
                    <Chip tone={m.role === 'owner' ? 'live' : 'neutral'}>{ROLE_LABEL[m.role]}</Chip>
                  )}
                </td>
                <td className="whitespace-nowrap px-4 py-2.5 text-muted-foreground">
                  {timeAgo(m.joinedAt)}
                </td>
                <td className="px-4 py-1.5 text-right">
                  {isOwner && !self ? (
                    <Button
                      size="sm"
                      variant={confirming === m.userId ? 'destructive' : 'ghost'}
                      className="h-11"
                      loading={remove.isPending && remove.variables === m.userId}
                      loadingLabel="Removing"
                      onClick={() => {
                        if (confirming === m.userId) {
                          setConfirming(null);
                          remove.mutate(m.userId);
                        } else setConfirming(m.userId);
                      }}
                    >
                      {confirming === m.userId ? `Remove ${m.displayName}?` : 'Remove'}
                    </Button>
                  ) : null}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function InvitesTable({ orgId, items }: { orgId: string; items: Invitation[] }) {
  const revoke = useRevokeInvite(orgId);
  return (
    <div
      className="relative overflow-x-auto rounded-lg bg-card shadow-e1"
      tabIndex={0}
      role="region"
      aria-label="Open invites"
    >
      <table className="w-full min-w-[720px] text-sm">
        <caption className="sr-only">Invites waiting to be accepted</caption>
        <thead>
          <tr className="text-left text-xs text-muted-foreground">
            {['Email', 'Role', 'Invited by', 'Expires', ''].map((h, i) => (
              <th key={i} scope="col" className="border-b border-border px-4 py-3 font-semibold">
                {h || <span className="sr-only">Actions</span>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {items.map((i) => (
            <tr key={i.id} className="border-b border-border last:border-0">
              <td className="px-4 py-2.5 font-medium">{i.email}</td>
              <td className="px-4 py-2.5">
                <Chip tone="neutral">{ROLE_LABEL[i.role]}</Chip>
              </td>
              <td className="px-4 py-2.5 text-muted-foreground">{i.invitedBy ?? '—'}</td>
              <td className="whitespace-nowrap px-4 py-2.5 text-muted-foreground">
                {shortDate(i.expiresAt)}
              </td>
              <td className="px-4 py-1.5 text-right">
                <span className="inline-flex gap-2">
                  <Button
                    size="sm"
                    variant="secondary"
                    className="h-11"
                    onClick={() => void copy(i.url)}
                  >
                    <Link2 aria-hidden />
                    Copy link
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    className="h-11"
                    loading={revoke.isPending && revoke.variables === i.id}
                    loadingLabel="Cancelling"
                    onClick={() => revoke.mutate(i.id)}
                  >
                    Cancel invite
                  </Button>
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
