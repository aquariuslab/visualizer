import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import fs from 'node:fs';
import path from 'node:path';

import { cloudflare } from "@cloudflare/vite-plugin";

const LOCAL_PUBLIC_FIXTURES_DIR = path.resolve(__dirname, 'public/runtime/fixtures');
const RUNTIME_FIXTURES_DIRS = [LOCAL_PUBLIC_FIXTURES_DIR].filter((dir) => {
  try {
    return fs.existsSync(dir) && fs.statSync(dir).isDirectory();
  } catch {
    return false;
  }
});

function serveRuntimeFixturesPlugin(): Plugin {
  const attach = (middlewares: {
    use: (
      prefix: string,
      handler: (
        req: { url?: string },
        res: { statusCode: number; setHeader: (k: string, v: string) => void; end: (b?: unknown) => void },
        next: () => void
      ) => void
    ) => void;
  }) => {
    middlewares.use('/runtime/fixtures', (req, res, next) => {
      const cleanRel = decodeURIComponent((req.url || '/').split('?')[0]).replace(/^\/+/, '');
      if (!cleanRel) return next();
      for (const baseDir of RUNTIME_FIXTURES_DIRS) {
        const target = path.resolve(baseDir, cleanRel);
        if (!target.startsWith(baseDir)) {
          res.statusCode = 403;
          res.end('Forbidden');
          return;
        }
        try {
          if (fs.existsSync(target) && fs.statSync(target).isFile()) {
            const ext = path.extname(target).toLowerCase();
            res.setHeader(
              'Content-Type',
              ext === '.json' ? 'application/json; charset=utf-8' : 'application/octet-stream'
            );
            res.end(fs.readFileSync(target));
            return;
          }
        } catch {
          // Fall through to next fixture dir or next middleware
        }
      }
      next();
    });
  };
  return {
    name: 'serve-runtime-fixtures',
    configureServer(server) {
      attach(server.middlewares);
    },
    configurePreviewServer(server) {
      attach(server.middlewares);
    },
  };
}

export default defineConfig({
  plugins: [serveRuntimeFixturesPlugin(), react(), cloudflare()],
  build: {
    target: 'esnext',
    sourcemap: false,
    chunkSizeWarningLimit: 1800,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/three/')) {
            return 'three';
          }
          if (id.includes('node_modules/@react-three/')) {
            return 'r3f';
          }
          if (id.includes('/src/cad/') || id.includes('/src/runtime/')) {
            return 'cad-viewer';
          }
          return undefined;
        },
      },
    },
  },
  optimizeDeps: {
    esbuildOptions: {
      target: 'esnext',
    },
  },
});