import {
  LazyMotion,
  MotionConfig,
  animate,
  domAnimation,
  m,
  useReducedMotion,
  type Transition,
} from 'motion/react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { cn } from '../lib/cn';

export { AnimatePresence, LayoutGroup, m, useReducedMotion } from 'motion/react';

/** DESIGN §6 springs. */
export const springLayout: Transition = { type: 'spring', stiffness: 380, damping: 34 };
export const springPop: Transition = { type: 'spring', stiffness: 520, damping: 26 };
export const easeOut = [0.22, 1, 0.36, 1] as const;
export const INSTANT: Transition = { duration: 0 };

/** Wrap each app once: feature-split Motion and the user's reduced-motion preference for every m.* element. */
export function MotionRoot({ children }: { children: ReactNode }) {
  return (
    <LazyMotion features={domAnimation} strict>
      <MotionConfig reducedMotion="user" transition={springLayout}>
        {children}
      </MotionConfig>
    </LazyMotion>
  );
}

/** A spring, or an instant end state under reduced motion. */
export function useSpring(kind: 'layout' | 'pop' = 'layout'): Transition {
  const reduce = useReducedMotion();
  if (reduce) return INSTANT;
  return kind === 'pop' ? springPop : springLayout;
}

/**
 * Stage the focus (DESIGN §6): returns the class for an item, given which item is the subject.
 * `subject === null` means nothing is staged.
 */
export function stageClass(itemId: string, subject: string | null): string {
  if (subject === null) return 'stage-item';
  return cn('stage-item', itemId === subject ? 'stage-subject' : 'stage-dimmed');
}

/**
 * Number roll: digits roll from `from` (the previous value, or 0) to `value` over 700 ms, once.
 * Reduced motion, or `animateOnMount=false` (a revisit), shows the final number at once.
 */
export function NumberRoll({
  value,
  from = 0,
  duration = 0.7,
  animateOnMount = true,
  className,
}: {
  value: number;
  from?: number;
  duration?: number;
  animateOnMount?: boolean;
  className?: string;
}) {
  const reduce = useReducedMotion();
  const [shown, setShown] = useState(animateOnMount && !reduce ? from : value);
  const prev = useRef(animateOnMount && !reduce ? from : value);
  useEffect(() => {
    if (reduce) {
      setShown(value);
      prev.current = value;
      return;
    }
    const controls = animate(prev.current, value, {
      duration,
      ease: easeOut,
      onUpdate: (v) => setShown(Math.round(v)),
    });
    prev.current = value;
    return () => controls.stop();
  }, [value, duration, reduce]);
  return (
    <span className={cn('tabular', className)}>
      {/* Screen readers get the final number only. */}
      <span aria-hidden>{shown}</span>
      <span className="sr-only">{value}</span>
    </span>
  );
}

/** Pops in once (scale .82 → 1 with the pop spring). */
export function PopIn({
  children,
  className,
  delay = 0,
}: {
  children: ReactNode;
  className?: string;
  delay?: number;
}) {
  const t = useSpring('pop');
  return (
    <m.div
      className={className}
      initial={{ opacity: 0, scale: 0.82 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={t.type === 'spring' ? { ...t, delay } : t}
    >
      {children}
    </m.div>
  );
}

/** Mask reveal: a line rises from an overflow-hidden box, 60 ms stagger per line (DESIGN §6). */
export function RiseLines({
  lines,
  className,
  lineClassName,
  as: Tag = 'span',
  delay = 0,
}: {
  lines: string[];
  className?: string;
  lineClassName?: string;
  as?: 'span' | 'div';
  delay?: number;
}) {
  return (
    <Tag className={className}>
      {lines.map((line, i) => (
        <span key={i} className="block overflow-hidden pb-[0.08em]">
          <span
            className={cn('block animate-rise', lineClassName)}
            style={{ animationDelay: `${delay + i * 60}ms` }}
          >
            {line}
          </span>
        </span>
      ))}
    </Tag>
  );
}
