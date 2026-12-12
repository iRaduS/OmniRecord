// Marks the two build outputs so Node and bundlers read them with the right module system.
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

const dist = resolve(import.meta.dirname, '..', 'dist');
writeFileSync(resolve(dist, 'cjs', 'package.json'), JSON.stringify({ type: 'commonjs' }) + '\n');
writeFileSync(resolve(dist, 'esm', 'package.json'), JSON.stringify({ type: 'module' }) + '\n');
