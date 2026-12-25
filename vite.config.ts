import { defineConfig } from 'vite';
import { VitePWA } from 'vite-plugin-pwa';

// استقرار روی مسیر فرعی (مثل /hokmyar/) با base نسبی؛ همهٔ مسیرها Hash Routing هستند.
export default defineConfig({
  base: './',
  worker: { format: 'es' },
  // فقط هاست پیش‌نمایش ابری و محلی مجازند (حفاظت DNS-rebinding سرور توسعه؛ بیلد تولیدی بی‌تأثیر است)
  server: { allowedHosts: ['localhost', '127.0.0.1', '.e2e.app'] },
  preview: { allowedHosts: ['localhost', '127.0.0.1', '.e2e.app'] },
  build: {
    outDir: 'dist',
    sourcemap: false,
    target: 'es2022',
  },
  plugins: [
    VitePWA({
      registerType: 'prompt',
      includeAssets: ['icons/favicon.svg', 'icons/icon-192.png', 'icons/icon-512.png', 'icons/maskable-512.png'],
      manifest: {
        name: 'حکم‌یار',
        short_name: 'حکم‌یار',
        description: 'مشاور آفلاین بازی حکم خانوادگی: ثبت سریع حرکت، استنتاج قطعی و پیشنهاد احتمالی.',
        lang: 'fa',
        dir: 'rtl',
        display: 'standalone',
        orientation: 'portrait',
        background_color: '#091B17',
        theme_color: '#091B17',
        start_url: './index.html',
        scope: './',
        icons: [
          { src: 'icons/icon-192.png', sizes: '192x192', type: 'image/png' },
          { src: 'icons/icon-512.png', sizes: '512x512', type: 'image/png' },
          { src: 'icons/maskable-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
        ],
      },
      workbox: {
        globPatterns: ['**/*.{js,css,html,svg,png,ico,woff,woff2}'],
        maximumFileSizeToCacheInBytes: 4 * 1024 * 1024,
      },
      devOptions: { enabled: false },
    }),
  ],
});
