import { execFileSync } from 'node:child_process'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

/** The last commit that changed this folder. GET /health names the one of the server, and the page compares them. */
function commit(): string {
  try {
    return execFileSync('git', ['log', '-1', '--format=%H', '--', '.'], { cwd: import.meta.dirname, encoding: 'utf8' }).trim()
  } catch {
    return '' // no git here
  }
}

export default defineConfig(({ command }) => {
  if (command === 'build') process.env.VITE_COMMIT = commit()
  return {
    base: '/app/',
    plugins: [react()],
    server: {
      port: 5173,
      proxy: {
        '/api': {
          target: 'http://127.0.0.1:8000',
          changeOrigin: true,
        },
      },
    },
  }
})
