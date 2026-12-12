import { CircleAlert } from 'lucide-react';
import {
  createContext,
  forwardRef,
  useContext,
  useId,
  type InputHTMLAttributes,
  type ReactNode,
} from 'react';
import { cn } from '../lib/cn';

interface FieldCtx {
  id: string;
  hintId: string;
  errorId: string;
  invalid: boolean;
  hasHint: boolean;
}
const FieldContext = createContext<FieldCtx | null>(null);

/**
 * Field = label + input + hint + error (DESIGN §8). The label is always visible; the error sits under
 * the field and is linked with aria-describedby.
 */
export function Field({
  label,
  hint,
  error,
  children,
  className,
  id: idProp,
}: {
  label: ReactNode;
  hint?: ReactNode;
  error?: ReactNode;
  children: ReactNode;
  className?: string;
  id?: string;
}) {
  const auto = useId();
  const id = idProp ?? auto;
  const ctx: FieldCtx = {
    id,
    hintId: `${id}-hint`,
    errorId: `${id}-error`,
    invalid: !!error,
    hasHint: !!hint,
  };
  return (
    <FieldContext.Provider value={ctx}>
      <div className={cn('flex flex-col gap-1.5', className)}>
        <label htmlFor={id} className="text-sm font-semibold text-foreground">
          {label}
        </label>
        {children}
        {hint ? (
          <p id={ctx.hintId} className="text-xs text-muted-foreground">
            {hint}
          </p>
        ) : null}
        {error ? (
          <p
            id={ctx.errorId}
            className="flex items-start gap-1.5 text-xs font-medium text-destructive"
          >
            <CircleAlert className="mt-px size-4 shrink-0" aria-hidden />
            <span>{error}</span>
          </p>
        ) : null}
      </div>
    </FieldContext.Provider>
  );
}

export const inputClass =
  'h-[46px] w-full min-w-0 rounded-sm border-[1.5px] border-input bg-card px-3.5 text-sm text-foreground placeholder:text-muted-foreground transition-colors duration-(--duration-fast) focus-visible:border-ring disabled:opacity-40 aria-invalid:border-destructive';

export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(
  function Input({ className, ...props }, ref) {
    const f = useContext(FieldContext);
    const describedBy = [
      f?.hasHint ? f.hintId : null,
      f?.invalid ? f.errorId : null,
      props['aria-describedby'],
    ]
      .filter(Boolean)
      .join(' ');
    return (
      <input
        ref={ref}
        id={f?.id ?? props.id}
        aria-invalid={f?.invalid || props['aria-invalid'] || undefined}
        aria-describedby={describedBy || undefined}
        className={cn(inputClass, className)}
        {...props}
      />
    );
  },
);

/** Plain label for controls outside a Field. */
export function Label({ className, ...props }: React.LabelHTMLAttributes<HTMLLabelElement>) {
  return <label className={cn('text-sm font-semibold text-foreground', className)} {...props} />;
}

/** Links: violet, underlined on hover and focus; inline links always underlined. */
export function TextLink({
  className,
  inline = false,
  ...props
}: React.AnchorHTMLAttributes<HTMLAnchorElement> & { inline?: boolean }) {
  return (
    <a
      className={cn(
        'rounded-xs font-semibold text-link underline-offset-4 hover:underline focus-visible:underline',
        inline && 'underline',
        className,
      )}
      {...props}
    />
  );
}
