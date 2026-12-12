import {
  AcceptInviteResultSchema,
  AuthTokenSchema,
  InvitePreviewSchema,
  MeSchema,
  type InvitePreview,
} from '@omnirecord/contracts';
import { Button, ErrorState, Field, Input, Lockup, Skeleton } from '@omnirecord/ui';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useState, type FormEvent, type ReactNode } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { z } from 'zod';
import {
  api,
  errorMessage,
  hasAccessToken,
  isDemo,
  refreshAccessToken,
  setAccessToken,
  setDemo,
} from '../api/client';
import { qk, useAuthOptions } from '../api/queries';

const ROLE_TEXT = { owner: 'an owner', admin: 'an admin', member: 'a member' } as const;

function AppLink({ to, children }: { to: string; children: ReactNode }) {
  return (
    <Link
      to={to}
      className="rounded-xs text-sm font-semibold text-link underline-offset-4 hover:underline focus-visible:underline"
    >
      {children}
    </Link>
  );
}

function AuthLayout({ children, below }: { children: ReactNode; below?: ReactNode }) {
  return (
    <main className="grid min-h-dvh place-items-center px-5 py-10">
      <div className="flex w-full max-w-[440px] flex-col gap-8">
        <Lockup size={24} />
        <div className="flex flex-col gap-5 rounded-xl bg-card p-[26px] shadow-e1">{children}</div>
        {below ? <div className="flex flex-col items-start gap-2 px-1">{below}</div> : null}
      </div>
    </main>
  );
}

function Heading({ children }: { children: ReactNode }) {
  return (
    <h1 className="font-display text-display-sm font-extrabold font-wider tracking-[-0.02em]">
      {children}
    </h1>
  );
}

/** Invites and accounts are real; a browser with demo data on is asked to switch it off first. */
function DemoOff({ what }: { what: string }) {
  return (
    <AuthLayout>
      <Heading>Demo data is on</Heading>
      <p className="text-sm text-muted-foreground">
        This browser shows the fictional demo. Turn demo data off to {what}.
      </p>
      <Button
        onClick={() => {
          setDemo(false);
          window.location.reload();
        }}
      >
        Turn demo data off
      </Button>
    </AuthLayout>
  );
}

/** Asks for a fresh access token once (refresh cookie), like the sign-in gate. */
function useSession() {
  const [state, setState] = useState<'checking' | 'in' | 'out'>(
    hasAccessToken() ? 'in' : 'checking',
  );
  useEffect(() => {
    if (state !== 'checking') return;
    void refreshAccessToken().then((ok) => setState(ok ? 'in' : 'out'));
  }, [state]);
  return [state, setState] as const;
}

const validEmail = (v: string) => /^\S+@\S+\.\S+$/.test(v.trim());

/* ---------- /invite/:token ---------- */

export function InvitePage() {
  if (isDemo()) return <DemoOff what="accept this invite" />;
  return <Invite />;
}

function Invite() {
  const { token = '' } = useParams();
  const nav = useNavigate();
  const qc = useQueryClient();
  const preview = useQuery({
    queryKey: ['invite', token],
    queryFn: () => api(InvitePreviewSchema, 'GET', `/invitations/${token}`),
    retry: false,
  });
  const [session, setSession] = useSession();
  const me = useQuery({
    queryKey: qk.me,
    queryFn: () => api(MeSchema, 'GET', '/me'),
    enabled: session === 'in',
  });
  const [failure, setFailure] = useState<string | null>(null);
  const [joining, setJoining] = useState(false);

  const join = async () => {
    setJoining(true);
    setFailure(null);
    try {
      const res = await api(AcceptInviteResultSchema, 'POST', `/invitations/${token}/accept`);
      localStorage.setItem('omni-org', res.orgId);
      await qc.invalidateQueries({ queryKey: qk.me });
      nav(`/o/${res.orgId}`, { replace: true });
    } catch (err) {
      setFailure(errorMessage(err));
      void preview.refetch();
    } finally {
      setJoining(false);
    }
  };

  if (preview.isPending || session === 'checking' || (session === 'in' && me.isPending))
    return (
      <AuthLayout>
        <Skeleton className="h-8 w-56" />
        <Skeleton className="h-24 rounded-lg" />
      </AuthLayout>
    );

  if (preview.isError)
    return (
      <AuthLayout below={<AppLink to="/login">Sign in</AppLink>}>
        <Heading>This invite doesn&apos;t work</Heading>
        <ErrorState
          compact
          title="We couldn't open the invite."
          reason={errorMessage(preview.error)}
        />
      </AuthLayout>
    );

  const p = preview.data;
  const from = p.invitedBy ? `${p.invitedBy} invited you` : 'You were invited';

  if (p.status !== 'pending')
    return (
      <AuthLayout below={<AppLink to="/">Go to the dashboard</AppLink>}>
        <Heading>
          {p.status === 'accepted'
            ? 'This invite was already used'
            : p.status === 'revoked'
              ? 'This invite was cancelled'
              : 'This invite has expired'}
        </Heading>
        <p className="text-sm text-muted-foreground">
          {p.status === 'accepted'
            ? `Sign in as ${p.email} to open ${p.orgName}.`
            : `Ask ${p.invitedBy ?? 'the person who invited you'} for a new link to ${p.orgName}.`}
        </p>
      </AuthLayout>
    );

  if (session === 'in' && me.data) {
    if (me.data.user.email === p.email)
      return (
        <AuthLayout>
          <Heading>Join {p.orgName}</Heading>
          <p className="text-sm text-muted-foreground">
            {from} as {ROLE_TEXT[p.role]}. You&apos;re signed in as {me.data.user.email}.
          </p>
          {failure ? <ErrorState compact title="You didn't join." reason={failure} /> : null}
          <Button size="lg" loading={joining} loadingLabel="Joining" onClick={() => void join()}>
            Join {p.orgName}
          </Button>
        </AuthLayout>
      );
    return (
      <AuthLayout>
        <Heading>This invite is for someone else</Heading>
        <p className="text-sm text-muted-foreground">
          You&apos;re signed in as {me.data.user.email}, and the invite to {p.orgName} is for{' '}
          {p.email}. Sign out, then continue as {p.email}.
        </p>
        <Button
          variant="secondary"
          onClick={async () => {
            await api(z.null(), 'POST', '/auth/logout').catch(() => null);
            setAccessToken(null);
            qc.removeQueries({ queryKey: qk.me });
            setSession('out');
          }}
        >
          Sign out and continue
        </Button>
      </AuthLayout>
    );
  }

  return p.accountExists ? (
    <SignInToJoin preview={p} from={from} onSignedIn={() => void join()} failure={failure} />
  ) : (
    <SignUpForm
      title={`Join ${p.orgName}`}
      intro={`${from} as ${ROLE_TEXT[p.role]}. Create your account to join.`}
      fixedEmail={p.email}
      inviteToken={token}
      onDone={() => {
        localStorage.setItem('omni-org', p.orgId);
        nav(`/o/${p.orgId}`, { replace: true });
      }}
    />
  );
}

function SignInToJoin({
  preview,
  from,
  onSignedIn,
  failure: joinFailure,
}: {
  preview: InvitePreview;
  from: string;
  onSignedIn: () => void;
  failure: string | null;
}) {
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | undefined>();
  const [failure, setFailure] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!password) {
      setError('Enter your password.');
      return;
    }
    setError(undefined);
    setBusy(true);
    setFailure(null);
    try {
      const { accessToken } = await api(AuthTokenSchema, 'POST', '/auth/login', {
        email: preview.email,
        password,
      });
      setAccessToken(accessToken);
      onSignedIn();
    } catch (err) {
      setFailure(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <AuthLayout>
      <form onSubmit={submit} noValidate className="flex flex-col gap-5">
        <Heading>Join {preview.orgName}</Heading>
        <p className="text-sm text-muted-foreground">
          {from} as {ROLE_TEXT[preview.role]}. You already have an account: sign in to join.
        </p>
        {(failure ?? joinFailure) ? (
          <ErrorState compact title="You didn't join yet." reason={(failure ?? joinFailure)!} />
        ) : null}
        <Field label="Email">
          <Input type="email" value={preview.email} readOnly />
        </Field>
        <Field label="Password" error={error}>
          <Input
            type="password"
            autoComplete="current-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </Field>
        <Button type="submit" size="lg" loading={busy} loadingLabel="Signing in">
          Sign in and join
        </Button>
      </form>
    </AuthLayout>
  );
}

function SignUpForm({
  title,
  intro,
  fixedEmail,
  inviteToken,
  onDone,
  below,
}: {
  title: string;
  intro: string;
  fixedEmail?: string;
  inviteToken?: string;
  onDone: () => void;
  below?: ReactNode;
}) {
  const qc = useQueryClient();
  const [name, setName] = useState('');
  const [email, setEmail] = useState(fixedEmail ?? '');
  const [password, setPassword] = useState('');
  const [errors, setErrors] = useState<{ name?: string; email?: string; password?: string }>({});
  const [failure, setFailure] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    const next: typeof errors = {};
    if (!name.trim()) next.name = 'Enter your name, as your team will see it.';
    if (!validEmail(email)) next.email = 'Enter your email, like name@label.com.';
    if (password.length < 8) next.password = 'Use at least 8 characters.';
    setErrors(next);
    if (Object.keys(next).length) return;
    setBusy(true);
    setFailure(null);
    try {
      const { accessToken } = await api(AuthTokenSchema, 'POST', '/auth/signup', {
        email: email.trim(),
        password,
        displayName: name.trim(),
        ...(inviteToken ? { inviteToken } : {}),
      });
      setAccessToken(accessToken);
      await qc.invalidateQueries({ queryKey: qk.me });
      onDone();
    } catch (err) {
      setFailure(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <AuthLayout below={below}>
      <form onSubmit={submit} noValidate className="flex flex-col gap-5">
        <Heading>{title}</Heading>
        <p className="text-sm text-muted-foreground">{intro}</p>
        {failure ? (
          <ErrorState compact title="The account wasn't created." reason={failure} />
        ) : null}
        <Field label="Your name" error={errors.name}>
          <Input autoComplete="name" value={name} onChange={(e) => setName(e.target.value)} />
        </Field>
        <Field
          label="Email"
          error={errors.email}
          hint={fixedEmail ? 'The invite is for this email.' : undefined}
        >
          <Input
            type="email"
            autoComplete="email"
            value={email}
            readOnly={!!fixedEmail}
            onChange={(e) => setEmail(e.target.value)}
          />
        </Field>
        <Field label="Password" hint="At least 8 characters." error={errors.password}>
          <Input
            type="password"
            autoComplete="new-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </Field>
        <Button type="submit" size="lg" loading={busy} loadingLabel="Creating your account">
          {inviteToken ? 'Create account and join' : 'Create account'}
        </Button>
      </form>
    </AuthLayout>
  );
}

/* ---------- /signup ---------- */

export function SignupPage() {
  if (isDemo()) return <DemoOff what="create an account" />;
  return <Signup />;
}

function Signup() {
  const nav = useNavigate();
  const options = useAuthOptions();
  const signIn = (
    <p className="text-sm text-muted-foreground">
      Already have an account? <AppLink to="/login">Sign in</AppLink>
    </p>
  );
  if (options.isPending)
    return (
      <AuthLayout>
        <Skeleton className="h-8 w-56" />
        <Skeleton className="h-40 rounded-lg" />
      </AuthLayout>
    );
  if (options.isError || !options.data.signupOpen)
    return (
      <AuthLayout below={signIn}>
        <Heading>Sign-up is by invite</Heading>
        <p className="text-sm text-muted-foreground">
          Open sign-up is off on this server. Ask someone in your organisation to invite you by
          email, then open the link they send you.
        </p>
      </AuthLayout>
    );
  return (
    <SignUpForm
      title="Create your account"
      intro="Then create your organisation, or open an invite link to join one."
      onDone={() => nav('/', { replace: true })}
      below={signIn}
    />
  );
}
