import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MotionRoot, Toaster, TooltipProvider } from '@omnirecord/ui';
import { StrictMode, lazy, Suspense } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { ApiFailure } from './api/client';
import { AuthGate, Login } from './routes/Auth';
import { OrgHome } from './routes/OrgHome';
import { EventsPage } from './routes/Events';
import { OrgLayout } from './api/live';
import { EventLayout } from './routes/EventLayout';
import { InvitePage, SignupPage } from './routes/Join';
import { MembersPage } from './routes/Members';
import { PageSkeleton } from './components/states';
import './index.css';

const Overview = lazy(() => import('./routes/Overview'));
const UploadLinkPage = lazy(() => import('./routes/UploadLink'));
const ClipsPage = lazy(() => import('./routes/Clips'));
const PersonasPage = lazy(() => import('./routes/Personas'));
const RendersPage = lazy(() => import('./routes/Renders'));
const ResultsPage = lazy(() => import('./routes/Results'));
const JobsPage = lazy(() => import('./routes/Jobs'));
const Kit = import.meta.env.DEV ? lazy(() => import('./routes/Kit')) : null;

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: (n, e) => (e instanceof ApiFailure ? e.retryable && n < 2 : n < 2),
      refetchOnWindowFocus: false,
    },
  },
});

const page = (el: React.ReactNode) => <Suspense fallback={<PageSkeleton />}>{el}</Suspense>;

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <MotionRoot>
        <TooltipProvider delayDuration={250}>
          <BrowserRouter>
            <Routes>
              {Kit && <Route path="/kit" element={page(<Kit />)} />}
              <Route path="/login" element={<Login />} />
              <Route path="/signup" element={<SignupPage />} />
              <Route path="/invite/:token" element={<InvitePage />} />
              <Route element={<AuthGate />}>
                <Route index element={<OrgHome />} />
                <Route path="/o/:orgId" element={<OrgLayout />}>
                  <Route index element={<EventsPage />} />
                  <Route path="members" element={<MembersPage />} />
                  <Route path="events/:eventId" element={<EventLayout />}>
                    <Route index element={page(<Overview />)} />
                    <Route path="link" element={page(<UploadLinkPage />)} />
                    <Route path="clips" element={page(<ClipsPage />)} />
                    <Route path="personas" element={page(<PersonasPage />)} />
                    <Route path="renders" element={page(<RendersPage />)} />
                    <Route path="results" element={page(<ResultsPage />)} />
                    <Route path="jobs" element={page(<JobsPage />)} />
                  </Route>
                </Route>
              </Route>
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </BrowserRouter>
          <Toaster />
        </TooltipProvider>
      </MotionRoot>
    </QueryClientProvider>
  </StrictMode>,
);
