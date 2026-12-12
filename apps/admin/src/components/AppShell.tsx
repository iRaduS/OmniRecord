import { Chip, OrgSwitcher, TopBar } from '@omnirecord/ui';
import type { ReactNode } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { USE_FIXTURES } from '../api/client';
import { useMe } from '../api/queries';

/** Top bar (mark + wordmark, org pill, theme toggle, avatar) and the 1360 px container. */
export function AppShell({ orgId, children }: { orgId: string; children: ReactNode }) {
  const me = useMe();
  const nav = useNavigate();
  const orgs =
    me.data?.memberships.map((m) => ({ id: m.orgId, name: m.orgName, role: m.role })) ?? [];
  return (
    <div className="min-h-dvh">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-full focus:bg-card focus:px-4 focus:py-3 focus:shadow-e2"
      >
        Skip to content
      </a>
      <TopBar
        home={(l) => (
          <Link to={`/o/${orgId}`} className="rounded-full" aria-label="OmniRecord, all events">
            {l}
          </Link>
        )}
        org={
          orgs.length ? (
            <OrgSwitcher
              orgs={orgs}
              currentId={orgId}
              onSelect={(id) => {
                localStorage.setItem('omni-org', id);
                nav(`/o/${id}`);
              }}
            />
          ) : null
        }
        right={
          USE_FIXTURES ? (
            <Chip tone="outline" className="hidden sm:inline-flex">
              Demo data
            </Chip>
          ) : null
        }
        user={me.data ? { name: me.data.user.displayName } : undefined}
      />
      <main
        id="main"
        className="mx-auto flex max-w-[1360px] flex-col gap-[30px] px-5 pb-20 pt-3 md:px-8 xl:px-10"
      >
        {children}
      </main>
    </div>
  );
}
