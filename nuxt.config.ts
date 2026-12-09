import tailwindcss from '@tailwindcss/vite'
import { defineNuxtConfig } from 'nuxt/config'
import { readFileSync, readdirSync } from 'node:fs'
import { join, basename } from 'node:path'
import { learningCourses } from './data/learning/courses'
import { learningMaterialArticles } from './data/learning/materials'
import { BLOG_ENABLED } from './data/site-config'

function parsePostFrontmatter(source: string): Record<string, unknown> {
  const match = source.match(/^---\r?\n([\s\S]*?)\r?\n---/)
  if (!match) return {}
  const yaml = match[1]
  const data: Record<string, unknown> = {}

  for (const line of yaml.split('\n')) {
    const colon = line.indexOf(':')
    if (colon < 0) continue
    const key = line.slice(0, colon).trim()
    const val = line.slice(colon + 1).trim()
    if (!key || key.startsWith('-')) continue
    if (val === 'true') { data[key] = true; continue }
    if (val === 'false') { data[key] = false; continue }
    if (val) data[key] = val.replace(/^['"]|['"]$/g, '')
  }

  const arrayInline = yaml.match(/([\w-]+):\s*\[([^\]]+)\]/g)
  if (arrayInline) {
    for (const m of arrayInline) {
      const [, k, v] = m.match(/([\w-]+):\s*\[([^\]]+)\]/) ?? []
      if (k && v) data[k] = v.split(',').map((s: string) => s.trim().replace(/^['"]|['"]$/g, ''))
    }
  }

  const mlArray = yaml.matchAll(/^(\w+):\s*\n((?:\s+-\s+.+\n?)*)/gm)
  for (const m of mlArray) {
    const [, k, block] = m
    data[k] = block.split('\n')
      .filter((l) => l.trim().startsWith('-'))
      .map((l) => l.trim().replace(/^-\s*/, '').replace(/^['"]|['"]$/g, ''))
  }

  return data
}

function isVisiblePost(data: Record<string, unknown>) {
  return data.draft !== true && data.hidden !== true && data.published !== false
}

function toTagSlug(tag: string) {
  return tag
    .trim()
    .replace(/\s*\/\s*/g, '-')
    .replace(/\s+/g, '-')
    .toLowerCase()
}

// 在构建时静态读取所有公开 post 文件，提取 slug
function getPostSlugs() {
  try {
    const dir = join(process.cwd(), 'content', 'posts')
    return readdirSync(dir)
      .filter((f) => f.endsWith('.md'))
      .filter((f) => {
        const data = parsePostFrontmatter(readFileSync(join(dir, f), 'utf-8'))
        return isVisiblePost(data) || data.legacy === true
      })
      .map((f) => `/posts/${basename(f, '.md')}`)
  } catch {
    return []
  }
}

// 提取所有 tag，用于预渲染标签页
function getTagRoutes() {
  try {
    const dir = join(process.cwd(), 'content', 'posts')
    const tags = new Set<string>()
    for (const f of readdirSync(dir).filter((f) => f.endsWith('.md'))) {
      const text = readFileSync(join(dir, f), 'utf-8')
      const data = parsePostFrontmatter(text)
      if (!isVisiblePost(data)) continue
      if (Array.isArray(data.tags)) {
        for (const tag of data.tags) {
          if (typeof tag === 'string' && tag) tags.add(toTagSlug(tag))
        }
      }
    }
    return [...tags].map((t) => `/tags/${encodeURIComponent(t)}`)
  } catch {
    return []
  }
}

export default defineNuxtConfig({
  compatibilityDate: '2025-01-01',
  modules: BLOG_ENABLED ? ['@nuxt/content'] : [],
  ignore: BLOG_ENABLED
    ? []
    : [
        'layouts/default.vue',
        'pages/blog.vue',
        'pages/about.vue',
        'pages/friends.vue',
        'pages/posts/**',
        'pages/tags/**',
        'pages/learning/**',
        'server/api/posts.get.ts',
        'server/api/learning/**',
        'server/routes/rss.xml.ts',
      ],
  css: [
    ...(BLOG_ENABLED ? ['katex/dist/katex.min.css'] : []),
    '@fontsource-variable/inter/index.css',
    '@fontsource-variable/jetbrains-mono/index.css',
    '~/assets/css/main.css',
    '~/assets/css/journal.css',
    '~/assets/css/profile.css',
  ],
  vite: { plugins: [tailwindcss()] },
  ...(BLOG_ENABLED
    ? {
        content: {
          build: {
            markdown: {
              highlight: {
                theme: {
                  default: 'github-dark-dimmed',
                  light: 'github-light',
                  cyber: 'houston',
                },
                langs: ['typescript', 'javascript', 'python', 'go', 'rust', 'bash', 'json', 'yaml', 'markdown', 'sql', 'cpp', 'java', 'vue', 'css', 'html'],
              },
              remarkPlugins: {
                'remark-math': {
                  src: 'remark-math',
                  options: { singleDollarTextMath: true },
                },
                // Let **bold** close after CJK punctuation, e.g. **“概念”**之后.
                'remark-cjk-friendly': {
                  src: 'remark-cjk-friendly',
                },
              },
              rehypePlugins: {
                'rehype-katex': {
                  src: 'rehype-katex',
                  options: { strict: false },
                },
              },
              toc: { depth: 3 },
            },
          },
        },
      }
    : {}),
  nitro: {
    preset: 'github-pages',
    prerender: {
      crawlLinks: true,
      // 直接从文件系统注入所有 post 和 tag 路由，
      // 绕过 Content v3 SQLite WASM 在 SSR 阶段未初始化的问题
      routes: BLOG_ENABLED
        ? [
            '/', '/academic', '/blog', '/learning', '/api/posts', '/posts', '/tags', '/about', '/friends', '/rss.xml', '/sitemap.xml',
            ...learningCourses.flatMap((course) => [
              `/learning/${encodeURIComponent(course.slug)}`,
              `/api/learning/${encodeURIComponent(course.slug)}/materials`,
            ]),
            ...learningMaterialArticles.flatMap((material) => [
              `/learning/${encodeURIComponent(material.courseSlug)}/materials/${encodeURIComponent(material.slug)}`,
              `/api/learning/${encodeURIComponent(material.courseSlug)}/material/${encodeURIComponent(material.slug)}`,
            ]),
            ...getPostSlugs(),
            ...getTagRoutes(),
          ]
        : ['/', '/academic', '/sitemap.xml'],
    },
  },
  app: {
    head: {
      meta: [
        { name: 'viewport', content: 'width=device-width, initial-scale=1' },
        { charset: 'utf-8' },
        { name: 'theme-color', content: '#f5f6f2' },
      ],
      link: [
        { rel: 'icon', type: 'image/png', sizes: '32x32', href: '/favicon.png?v=5' },
        { rel: 'icon', type: 'image/svg+xml', sizes: 'any', href: '/favicon.svg?v=5' },
        { rel: 'shortcut icon', type: 'image/x-icon', href: '/favicon.ico?v=5' },
        { rel: 'apple-touch-icon', sizes: '180x180', href: '/apple-touch-icon.png?v=5' },
        { rel: 'manifest', href: '/site.webmanifest?v=5' },
        ...(BLOG_ENABLED ? [{ rel: 'alternate', type: 'application/rss+xml', title: 'gu.log', href: '/rss.xml' }] : []),
      ],
      // 防主题闪烁：在 DOM 渲染前读取 localStorage 并立即应用主题 class
      script: [
        {
          innerHTML: `(function(){var p=location.pathname.replace(/[/]$/,'')||'/';var gateway=p==='/';var profile=p==='/academic';var t;try{t=localStorage.getItem('theme')}catch(e){}var h=document.documentElement;t=gateway||profile?'light':t==='dark'||t==='cyber'?t:'light';h.dataset.theme=t;h.classList.toggle('light',t==='light');h.classList.toggle('dark',t!=='light');h.classList.toggle('cyber',t==='cyber');var m=document.querySelector('meta[name=theme-color]');if(m)m.setAttribute('content',gateway?'#06090d':t==='light'?(profile?'#f8faf9':'#f8faf9'):t==='cyber'?'#060d0b':'#0b0f17');})();`,
          type: 'text/javascript',
        },
      ],
    }
  }
})
