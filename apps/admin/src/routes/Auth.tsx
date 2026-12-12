import { Button, Field, Input, Lockup, ErrorState } from '@omnirecord/ui';
import { useEffect, useState, type FormEvent } from 'react';
import { Link, Navigate, Outlet, useLocation, useNavigate } from 'react-router-dom';
import {
  isDemo,
  setDemo,
  api,
  errorMessage,
  hasAccessToken,
  refreshAccessToken,
  setAccessToken,
} from '../api/client';
import { AuthTokenSchema } from '@omnirecord/contracts';
import { useAuthOptions } from '../api/queries';

/** On load, ask for a fresh access token once (refresh cookie); without one, go to sign-in. */
export function AuthGate() {
  const [state, setState] = useState<'checking' | 'in' | 'out'>(
    isDemo() || hasAccessToken() ? 'in' : 'checking',
  );
  const loc = useLocation();
  useEffect(() => {
    if (state !== 'checking') return;
    void refreshAccessToken().then((ok) => setState(ok ? 'in' : 'out'));
  }, [state]);
  if (state === 'checking') return <div className="min-h-dvh" aria-busy="true" />;
  if (state === 'out') return <Navigate to="/login" replace state={{ from: loc.pathname }} />;
  return <Outlet />;
}

export function Login() {
  const nav = useNavigate();
  const loc = useLocation();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [errors, setErrors] = useState<{ email?: string; password?: string }>({});
  const [failure, setFailure] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const options = useAuthOptions();

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    const next: typeof errors = {};
    if (!/^\S+@\S+\.\S+$/.test(email))
      next.email = 'Enter the email you signed up with, like name@label.com.';
    if (password.length < 8) next.password = 'Passwords have at least 8 characters.';
    setErrors(next);
    if (Object.keys(next).length) return;
    setBusy(true);
    setFailure(null);
    try {
      const { accessToken } = await api(AuthTokenSchema, 'POST', '/auth/login', {
        email,
        password,
      });
      setAccessToken(accessToken);
      nav((loc.state as { from?: string } | null)?.from ?? '/', { replace: true });
    } catch (err) {
      setFailure(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <main className="grid min-h-dvh place-items-center px-5 py-10">
      <div className="flex w-full max-w-[420px] flex-col gap-8">
        <Lockup size={24} />
        <form
          onSubmit={submit}
          noValidate
          className="flex flex-col gap-5 rounded-xl bg-card p-[26px] shadow-e1"
        >
          <h1 className="font-display text-display-sm font-extrabold font-wider tracking-[-0.02em]">
            Sign in
          </h1>
          {failure ? <ErrorState compact title="Sign-in failed." reason={failure} /> : null}
          <Field label="Email" error={errors.email}>
            <Input
              type="email"
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
            />
          </Field>
          <Field label="Password" error={errors.password}>
            <Input
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />
          </Field>
          <Button type="submit" size="lg" loading={busy} loadingLabel="Signing in">
            Sign in
          </Button>
        </form>
        <div className="flex flex-col items-start gap-2 px-1">
          <p className="text-sm text-muted-foreground">
            {options.data?.signupOpen ? (
              <>
                New to OmniRecord?{' '}
                <Link
                  to="/signup"
                  className="rounded-xs font-semibold text-link underline-offset-4 hover:underline focus-visible:underline"
                >
                  Create an account
                </Link>
                .{' '}
              </>
            ) : (
              'Joining a team? Open the invite link they sent you. '
            )}
            Or explore the demo, on fictional data in your browser: an event, its clips, a Swarm
            render and the results.
          </p>
          <Button
            variant="secondary"
            onClick={() => {
              setDemo(true);
              nav('/', { replace: true });
            }}
          >
            Explore the demo
          </Button>
        </div>
      </div>
    </main>
  );
}
