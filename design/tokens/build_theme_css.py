import json, sys
T = json.load(open(sys.argv[1])); R = T["ramps"]; L = T["light"]; D = T["dark"]; P = T["persona"]
SEM = [  # css var, token key, comment
 ("background", "background", "page ground"), ("foreground", "text", "body text"),
 ("card", "surface", "cards, panels"), ("card-foreground", "text", ""),
 ("popover", "surface-raised", "menus, dialogs, toasts"), ("popover-foreground", "text", ""),
 ("primary", "primary", "main actions: burgundy (light) / rose (dark)"), ("primary-foreground", "primary-fg", ""),
 ("primary-hover", "primary-hover", ""), ("primary-soft", "primary-soft", "soft chips, e.g. Polarizing"), ("primary-soft-foreground", "primary-soft-fg", ""),
 ("secondary", "surface-sunken", "shadcn secondary"), ("secondary-foreground", "text", ""),
 ("muted", "surface-sunken", "sunken areas, skeletons"), ("muted-foreground", "text-muted", "secondary text, 4.5:1+"),
 ("accent", "surface-sunken", "shadcn hover background (not the brand violet)"), ("accent-foreground", "text", ""),
 ("link", "accent", "links, focus, info, live states: violet"), ("link-foreground", "accent-fg", "text on a filled violet"), ("link-soft", "accent-soft", ""),
 ("destructive", "danger", "errors, rejected clips"), ("destructive-foreground", "danger-fg", ""),
 ("success", "success", ""), ("warning", "warning", ""),
 ("border", "border", "hairlines, card edges (decorative)"), ("border-strong", "border-strong", "3:1 boundaries"), ("input", "input", "field borders, 3:1"), ("ring", "ring", "focus ring, 3:1"),
]
def block(T, mode):
    out = [f"  color-scheme: {mode};"]
    for v, k, c in SEM:
        out.append(f"  --{v}: {T[k]};" + (f" /* {c} */" if c else ""))
    for i, col in enumerate(P[mode]):
        out.append(f"  --persona-{i + 1}: {col};")
    if mode == "light":
        out += ["  --shadow-color: 29 16 38;", "  --elev-1: 0 1px 0 var(--border);", "  --elev-2: 0 12px 40px -24px rgb(var(--shadow-color) / 0.35);", "  --elev-3: 0 30px 80px -40px rgb(122 36 64 / 0.45);"]
    else:
        out += ["  --shadow-color: 0 0 0;", "  --elev-1: 0 0 0 1px var(--border);", "  --elev-2: 0 16px 40px -20px rgb(var(--shadow-color) / 0.6);", "  --elev-3: 0 30px 80px -40px rgb(228 138 166 / 0.28);"]
    return "\n".join(out)
ramps = []
for name in ["lilac", "wine", "burgundy", "violet", "green", "amber", "red"]:
    ramps.append("  " + " ".join(f"--color-{name}-{s}: {R[name][str(s)]};" for s in [50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 950]))
theme_colors = "\n".join(f"  --color-{v}: var(--{v});" for v, _, _ in SEM) + "\n" + "\n".join(f"  --color-persona-{i}: var(--persona-{i});" for i in range(1, 7))
css = f"""/* packages/ui/src/styles/theme.css: the Encore theme for Tailwind v4.
   Generated from design/tokens/encore.tokens.json (design/tokens/build_tokens.py). Edit the tokens, not this file.
   Each app's src/index.css:  @import 'tailwindcss';  @import '@omnirecord/ui/theme.css';  @source '../../../packages/ui/src'; */

@custom-variant dark (&:where([data-theme="dark"], [data-theme="dark"] *));

/* Brand ramps (OKLCH-interpolated). The default Tailwind palette is removed so only brand colours exist. */
@theme {{
  --color-*: initial;
  --color-white: #FFFFFF;
  --color-black: #000000;
  --color-transparent: transparent;
  --color-current: currentColor;
{chr(10).join(ramps)}

  --font-display: 'Anybody Variable', 'Anybody', ui-sans-serif, system-ui, sans-serif;
  --font-sans: 'Onest Variable', 'Onest', ui-sans-serif, system-ui, sans-serif;

  /* type scale: Onest for UI, Anybody for display (pair with font-wide / font-tall) */
  --text-xs: 0.8125rem;   --text-xs--line-height: 1.4;     /* 13 */
  --text-sm: 0.9375rem;   --text-sm--line-height: 1.45;    /* 15 */
  --text-base: 1rem;      --text-base--line-height: 1.5;   /* 16 */
  --text-lg: 1.1875rem;   --text-lg--line-height: 1.55;    /* 19 */
  --text-display-xs: 1.25rem;  --text-display-xs--line-height: 1.15;  /* 20 */
  --text-display-sm: 1.625rem; --text-display-sm--line-height: 1.05;  /* 26 */
  --text-display-md: 2.125rem; --text-display-md--line-height: 1.06;  /* 34 */
  --text-display-lg: 3.25rem;  --text-display-lg--line-height: 1.04;  /* 52 */
  --text-display-xl: 4.75rem;  --text-display-xl--line-height: 1.02;  /* 76 */
  --text-display-2xl: 5.75rem; --text-display-2xl--line-height: 1.02; /* 92 */
  --text-score-sm: 2.5rem;  --text-score-sm--line-height: 0.9;  /* 40 */
  --text-score-md: 4rem;    --text-score-md--line-height: 0.9;  /* 64 */
  --text-score-lg: 5.75rem; --text-score-lg--line-height: 0.85; /* 92 */
  --text-score-xl: 12.5rem; --text-score-xl--line-height: 0.8; /* 200 */

  --radius-xs: 0.5rem;   /* 8: tiny chips inside cards */
  --radius-sm: 0.875rem; /* 14: inputs, small tiles */
  --radius-md: 1.25rem;  /* 20: thumbnails, inner panels */
  --radius-lg: 1.75rem;  /* 28: cards, players */
  --radius-xl: 2.25rem;  /* 36: hero cards, bands */
  --radius-2xl: 2.5rem;  /* 40: the winner card */

  --breakpoint-xs: 22.5rem; /* 360 */

  --ease-out: cubic-bezier(0.22, 1, 0.36, 1);
  --ease-spring: cubic-bezier(0.34, 1.56, 0.64, 1);
  --ease-in-out: cubic-bezier(0.65, 0, 0.35, 1);

  --animate-pop: pop 420ms var(--ease-spring) both;
  --animate-swell: swell 1200ms var(--ease-out) both;
  --animate-rise: rise 700ms var(--ease-out) both;
  --animate-pulse-ring: pulse-ring 900ms var(--ease-out) 1;
  @keyframes pop {{ from {{ opacity: 0; transform: scale(0.82); }} to {{ opacity: 1; transform: scale(1); }} }}
  @keyframes swell {{ from {{ opacity: 0; font-variation-settings: 'wdth' 60; }} to {{ opacity: 1; font-variation-settings: 'wdth' 125; }} }}
  @keyframes rise {{ from {{ transform: translateY(105%); }} to {{ transform: translateY(0); }} }}
  @keyframes pulse-ring {{ from {{ opacity: 0.7; transform: scale(1); }} to {{ opacity: 0; transform: scale(1.9); }} }}
}}

/* Semantic tokens: utilities read these, so one class works in both themes (bg-card, text-muted-foreground, ring-ring ...). */
@theme inline {{
{theme_colors}
  --shadow-e1: var(--elev-1);
  --shadow-e2: var(--elev-2);
  --shadow-e3: var(--elev-3);
}}

:root {{
{block(L, "light")}
  --duration-instant: 0ms;
  --duration-fast: 120ms;
  --duration-base: 220ms;
  --duration-slow: 420ms;
  --duration-deliberate: 700ms;
  --duration-cinematic: 1200ms;
  --gradient-sunset: linear-gradient(135deg, #3C5FCB 0%, #943498 40%, #DA677A 72%, #FA9452 100%);
}}

[data-theme="dark"] {{
{block(D, "dark")}
}}

@utility font-wide {{ font-stretch: 125%; font-variation-settings: 'wdth' 125; }}
@utility font-wider {{ font-stretch: 112%; font-variation-settings: 'wdth' 112; }}
@utility font-tall {{ font-stretch: 58%; font-variation-settings: 'wdth' 58; }}
@utility bg-sunset {{ background-image: var(--gradient-sunset); }}
@utility text-sunset {{ background-image: var(--gradient-sunset); -webkit-background-clip: text; background-clip: text; color: transparent; }}

@layer base {{
  html {{ background: var(--background); color: var(--foreground); font-family: var(--font-sans); -webkit-font-smoothing: antialiased; }}
  ::selection {{ background: var(--link-soft); color: var(--foreground); }}
  :focus-visible {{ outline: 3px solid var(--ring); outline-offset: 3px; }}
  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{ animation-duration: 0.001ms !important; animation-iteration-count: 1 !important; transition-duration: 0.001ms !important; scroll-behavior: auto !important; }}
  }}
}}
"""
open(sys.argv[2], "w").write(css)
print(len(css.splitlines()), "lines")
