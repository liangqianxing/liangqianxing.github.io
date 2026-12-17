<script setup lang="ts">
import { academicProfile as profile } from '~/data/academic'
import { BLOG_ENABLED, isBlogRoute } from '~/data/site-config'
import { imageWithBase } from '~/utils/image-assets'

definePageMeta({ layout: 'profile' })

const appConfig = useAppConfig()
const imageBaseURL = useRuntimeConfig().app.baseURL
const publications = profile.publications.map((paper) => {
  const visibleLinks = BLOG_ENABLED
    ? paper.links
    : paper.links.filter(link => !isBlogRoute(link.url))
  const visibleImageSource = paper.imageSource && (BLOG_ENABLED || !isBlogRoute(paper.imageSource.url))
    ? paper.imageSource
    : undefined
  return {
    ...paper,
    links: visibleLinks,
    imageSource: visibleImageSource,
    paperUrl: visibleLinks.find(link => link.label === 'Paper')?.url,
  }
})
const quickLinks = computed(() => [
  ...(profile.email ? [{ label: 'Email', icon: 'email', url: `mailto:${profile.email}` }] : []),
  { label: 'GitHub', icon: 'github', url: profile.github },
  ...(profile.scholar ? [{ label: 'Google Scholar', icon: 'scholar', url: profile.scholar }] : []),
  ...(profile.cv ? [{ label: 'CV / 简历', icon: 'cv', url: profile.cv }] : []),
  ...(BLOG_ENABLED ? [{ label: 'Blog', icon: 'blog', url: '/blog' }] : []),
])
const featuredProjects = profile.projects.slice(0, 2).map(project => ({
  ...project,
  links: BLOG_ENABLED
    ? project.links
    : project.links.filter(link => !isBlogRoute(link.url)),
}))
const heroStats = computed(() => [
  { value: String(profile.publications.length).padStart(2, '0'), label: 'Publications', href: '#publications' },
  { value: String(featuredProjects.length).padStart(2, '0'), label: 'Open Systems', href: '#projects' },
  { value: String(profile.awards?.length ?? 0).padStart(2, '0'), label: 'Honors', href: '#awards' },
])
const sections = computed(() => [
  { id: 'about', label: 'About' },
  ...(profile.news.length ? [{ id: 'news', label: 'News' }] : []),
  { id: 'publications', label: 'Publications' },
  ...(featuredProjects.length ? [{ id: 'projects', label: 'Projects' }] : []),
  { id: 'experience', label: 'Experience' },
  { id: 'education', label: 'Education' },
  ...(profile.awards?.length ? [{ id: 'awards', label: 'Honors' }] : []),
])

const heroRef = ref<HTMLElement>()
const activeSection = ref('about')

function onHeroPointerMove(event: PointerEvent) {
  if (event.pointerType !== 'mouse' || !heroRef.value) return
  const rect = heroRef.value.getBoundingClientRect()
  heroRef.value.style.setProperty('--spot-x', `${((event.clientX - rect.left) / rect.width) * 100}%`)
  heroRef.value.style.setProperty('--spot-y', `${((event.clientY - rect.top) / rect.height) * 100}%`)
  heroRef.value.style.setProperty('--spot-opacity', '1')
}

function onHeroPointerLeave() {
  heroRef.value?.style.setProperty('--spot-opacity', '0')
}

onMounted(() => {
  const targets = sections.value
    .map(section => document.getElementById(section.id))
    .filter((el): el is HTMLElement => Boolean(el))
  if (!targets.length || typeof IntersectionObserver === 'undefined') return

  const observer = new IntersectionObserver(
    (entries) => {
      const visible = entries
        .filter(entry => entry.isIntersecting)
        .sort((left, right) => left.boundingClientRect.top - right.boundingClientRect.top)
      if (visible[0]?.target.id) activeSection.value = visible[0].target.id
    },
    { rootMargin: '-18% 0px -65% 0px', threshold: 0 },
  )
  targets.forEach(target => observer.observe(target))
  const onScroll = () => {
    if (window.scrollY < 160) {
      activeSection.value = sections.value[0]?.id ?? 'about'
      return
    }
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 24) {
      activeSection.value = sections.value.at(-1)?.id ?? activeSection.value
    }
  }
  window.addEventListener('scroll', onScroll, { passive: true })
  onBeforeUnmount(() => {
    observer.disconnect()
    window.removeEventListener('scroll', onScroll)
  })
})

function isExternal(url: string) {
  return /^https?:\/\//.test(url)
}

useHead({
  title: `${profile.name} | Academic Homepage`,
  titleTemplate: null,
  meta: [
    { name: 'description', content: `${profile.nameCN}的学术主页：论文、开源系统、教育背景与经历。` },
    { property: 'og:title', content: `${profile.name} · Academic Homepage` },
    { property: 'og:description', content: profile.bio[0] },
    { property: 'og:url', content: `${appConfig.url}/academic` },
    { property: 'og:image', content: `${appConfig.url}${profile.avatar}` },
  ],
  link: [{ rel: 'canonical', href: `${appConfig.url}/academic` }],
})
</script>

<template>
  <div class="academic-page">
    <div class="academic-glow" aria-hidden="true" />
    <header
      ref="heroRef"
      class="academic-identity"
      @pointermove="onHeroPointerMove"
      @pointerleave="onHeroPointerLeave"
    >
      <div class="academic-identity-mesh" aria-hidden="true" />
      <div class="academic-identity-grid" aria-hidden="true" />
      <div class="academic-identity-spotlight" aria-hidden="true" />
      <div class="academic-identity-rim" aria-hidden="true" />

      <div class="academic-heading">
        <div class="academic-kicker-row">
          <p class="academic-kicker">
            <span class="academic-kicker-dot" aria-hidden="true" />
            <span>ACADEMIC HOMEPAGE</span>
          </p>
        </div>
        <h1>
          <span class="academic-name-en">{{ profile.name }}</span>
          <span class="academic-name-sep" aria-hidden="true" />
          <span class="academic-name-cn" lang="zh-CN">{{ profile.nameCN }}</span>
        </h1>
        <p class="academic-tagline">{{ profile.tagline }}</p>
        <div class="academic-affiliation-row">
          <p class="academic-affiliation">
            <svg class="academic-inline-icon" viewBox="0 0 20 20" fill="none" aria-hidden="true">
              <path d="M10 3.2L2.2 7.1L10 11L17.8 7.1L10 3.2Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" />
              <path d="M5.1 8.8V13.1C5.1 14.3 7.3 15.6 10 15.6C12.7 15.6 14.9 14.3 14.9 13.1V8.8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" />
              <path d="M17.2 7.5V12.4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" />
            </svg>
            <span>{{ profile.affiliation }}</span>
          </p>
          <span class="academic-affiliation-pill">{{ profile.affiliationNote }}</span>
        </div>
        <p v-if="profile.location" class="academic-location">{{ profile.location }}</p>
        <div class="academic-links" aria-label="个人链接">
          <a
            v-for="link in quickLinks"
            :key="link.label"
            :href="link.url"
            class="academic-link-pill"
            :class="{ 'is-primary': link.icon === 'scholar' }"
            :target="isExternal(link.url) ? '_blank' : undefined"
            :rel="isExternal(link.url) ? 'noopener noreferrer' : undefined"
          >
            <svg v-if="link.icon === 'github'" class="academic-pill-icon" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
              <path fill-rule="evenodd" clip-rule="evenodd" d="M10 2C5.58 2 2 5.66 2 10.17c0 3.61 2.29 6.67 5.47 7.75.4.08.55-.18.55-.39 0-.19-.01-.83-.01-1.51-2.01.38-2.53-.5-2.69-.96-.09-.24-.48-.96-.82-1.15-.28-.15-.68-.53-.01-.54.63-.01 1.08.59 1.23.84.72 1.23 1.87.88 2.33.67.07-.53.28-.88.51-1.08-1.78-.21-3.64-.91-3.64-4.04 0-.89.31-1.63.82-2.2-.08-.21-.36-1.04.08-2.17 0 0 .67-.22 2.2.84a7.5 7.5 0 0 1 4 0c1.53-1.06 2.2-.84 2.2-.84.44 1.13.16 1.96.08 2.17.51.57.82 1.3.82 2.2 0 3.14-1.87 3.83-3.65 4.04.29.25.54.74.54 1.5 0 1.08-.01 1.95-.01 2.22 0 .21.15.47.55.39A8.17 8.17 0 0 0 18 10.17C18 5.66 14.42 2 10 2Z" />
            </svg>
            <svg v-else-if="link.icon === 'scholar'" class="academic-pill-icon" viewBox="0 0 20 20" fill="none" aria-hidden="true">
              <path d="M10 3.2L2.6 7.4L10 11.6L17.4 7.4L10 3.2Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" />
              <path d="M5.6 9.6V13.8C5.6 15.1 7.6 16.2 10 16.2C12.4 16.2 14.4 15.1 14.4 13.8V9.6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" />
              <circle cx="16.8" cy="13.4" r="1.1" fill="currentColor" />
              <path d="M16.8 7.8V12.3" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" />
            </svg>
            <svg v-else-if="link.icon === 'email'" class="academic-pill-icon" viewBox="0 0 20 20" fill="none" aria-hidden="true">
              <rect x="2.8" y="4.5" width="14.4" height="11" rx="2" stroke="currentColor" stroke-width="1.5" />
              <path d="M3.6 5.6L10 10.6L16.4 5.6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" />
            </svg>
            <svg v-else class="academic-pill-icon" viewBox="0 0 20 20" fill="none" aria-hidden="true">
              <rect x="4" y="3" width="12" height="14" rx="2" stroke="currentColor" stroke-width="1.5" />
              <path d="M7 7.5H13M7 10.5H13M7 13.5H10.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" />
            </svg>
            <span>{{ link.label }}</span>
            <span class="academic-pill-arrow" aria-hidden="true">{{ isExternal(link.url) ? '↗' : '→' }}</span>
          </a>
        </div>
        <div class="academic-hero-stats" role="list" aria-label="学术与开源工作概览">
          <a
            v-for="stat in heroStats"
            :key="stat.label"
            :href="stat.href"
            class="academic-stat-cell"
            role="listitem"
          >
            <span class="academic-stat-value">{{ stat.value }}</span>
            <span class="academic-stat-label">
              {{ stat.label }}
              <span class="academic-stat-arrow" aria-hidden="true">↓</span>
            </span>
          </a>
        </div>
      </div>
      <div class="academic-portrait-stage">
        <div class="academic-portrait-aura" aria-hidden="true" />
        <div class="academic-portrait-wrap">
          <div class="academic-portrait-frame">
            <SiteImage class="academic-portrait" :src="profile.avatar" :alt="`${profile.nameCN}的头像`" width="208" height="208" priority />
          </div>
          <div class="academic-portrait-caption">
            <span class="academic-caption-dot" aria-hidden="true" />
            <span>RESEARCH × ENGINEERING</span>
            <span class="academic-caption-dot" aria-hidden="true" />
          </div>
        </div>
      </div>
    </header>

    <nav class="academic-sections" aria-label="学术主页栏目">
      <a
        v-for="section in sections"
        :key="section.id"
        :href="`#${section.id}`"
        :class="{ 'is-active': activeSection === section.id }"
      >{{ section.label }}</a>
    </nav>

    <section id="about" class="academic-section" aria-labelledby="about-heading">
      <h2 id="about-heading">About Me <span>个人简介</span></h2>
      <p v-for="paragraph in profile.bio" :key="paragraph">{{ paragraph }}</p>
    </section>

    <section v-if="profile.news.length" id="news" class="academic-section" aria-labelledby="news-heading">
      <h2 id="news-heading">News <span>近期动态</span></h2>
      <ul class="academic-news">
        <li v-for="item in profile.news" :key="`${item.date}-${item.text}`">
          <span class="academic-date">{{ item.date }}</span>
          <a v-if="item.url" :href="item.url" :target="isExternal(item.url) ? '_blank' : undefined" :rel="isExternal(item.url) ? 'noopener noreferrer' : undefined">{{ item.text }}</a>
          <p v-else>{{ item.text }}</p>
        </li>
      </ul>
    </section>

    <section id="publications" class="academic-section" aria-labelledby="publications-heading">
      <h2 id="publications-heading">Publications <span>论文</span></h2>
      <div v-if="profile.publications.length" class="academic-publications">
        <article v-for="paper in publications" :key="paper.title" class="academic-paper" :class="{ 'with-image': paper.image }">
          <figure v-if="paper.image" class="academic-paper-figure">
            <span class="academic-paper-badge">{{ paper.badge || paper.year }}</span>
            <a class="academic-paper-figure-link" :href="imageWithBase(paper.image, imageBaseURL)" target="_blank" rel="noopener noreferrer" :aria-label="`查看 ${paper.title} 的框架原图`">
              <SiteImage :src="paper.image" :alt="paper.imageAlt || `${paper.title} 框架概览`" width="334" sizes="(max-width: 468px) calc(100vw - 48px), (max-width: 760px) 420px, (max-width: 1008px) calc(36vw - 28.8px), 334px" loading="lazy" />
            </a>
            <figcaption v-if="paper.imageSource" class="academic-paper-caption">
              <a :href="paper.imageSource.url" :target="isExternal(paper.imageSource.url) ? '_blank' : undefined" :rel="isExternal(paper.imageSource.url) ? 'noopener noreferrer' : undefined" :aria-label="`${paper.title} 的图源：${paper.imageSource.label}`">{{ paper.imageSource.label }} <span aria-hidden="true">↗</span></a>
            </figcaption>
          </figure>
          <div class="academic-paper-copy">
            <span v-if="!paper.image" class="academic-paper-badge academic-paper-badge-inline">{{ paper.badge || paper.year }}</span>
            <h3>
              <a v-if="paper.paperUrl" :href="paper.paperUrl" :target="isExternal(paper.paperUrl) ? '_blank' : undefined" :rel="isExternal(paper.paperUrl) ? 'noopener noreferrer' : undefined">{{ paper.title }}</a>
              <template v-else>{{ paper.title }}</template>
            </h3>
            <p class="academic-authors">
              <template v-for="(author, index) in paper.authors" :key="author.name"><span v-if="index">, </span><strong v-if="author.self">{{ author.name }}</strong><span v-else>{{ author.name }}</span></template>
            </p>
            <p class="academic-venue">{{ paper.venue }} <span aria-hidden="true">·</span> {{ paper.year }}</p>
            <p v-if="paper.summary" class="academic-summary">{{ paper.summary }}</p>
            <div v-if="paper.links.length" class="academic-resource-links">
              <a v-for="link in paper.links" :key="link.label" :href="link.url" :target="isExternal(link.url) ? '_blank' : undefined" :rel="isExternal(link.url) ? 'noopener noreferrer' : undefined" :aria-label="`${paper.title} — ${link.label}`">{{ link.label }} <span aria-hidden="true">↗</span></a>
            </div>
          </div>
        </article>
      </div>
      <p v-else class="academic-empty">论文列表正在整理中，将在这里更新论文、预印本与相关资料。</p>
    </section>

    <section v-if="featuredProjects.length" id="projects" class="academic-section" aria-labelledby="projects-heading">
      <h2 id="projects-heading">Selected Systems &amp; Open Source <span>代表系统与开源工作</span></h2>
      <article v-for="project in featuredProjects" :key="project.name" class="academic-project">
        <h3>{{ project.name }}</h3>
        <p>{{ project.description }}</p>
        <div class="academic-project-meta">
          <span v-for="tag in project.tags" :key="tag" class="academic-project-tag">{{ tag }}</span>
          <a v-for="link in project.links" :key="link.label" :href="link.url" :target="isExternal(link.url) ? '_blank' : undefined" :rel="isExternal(link.url) ? 'noopener noreferrer' : undefined">{{ link.label }} <span aria-hidden="true">↗</span></a>
        </div>
      </article>
    </section>

    <section id="experience" class="academic-section" aria-labelledby="experience-heading">
      <h2 id="experience-heading">Research &amp; Industry Experience <span>科研与实习经历</span></h2>
      <article v-for="item in profile.experience" :key="item.institution" class="academic-entry" :class="{ 'with-logo': item.logo }">
        <SiteImage v-if="item.logo" :src="item.logo" :alt="item.institution" width="44" height="44" loading="lazy" />
        <div class="academic-entry-copy">
          <h3>{{ item.institution }} <span>{{ item.english }}</span></h3>
          <p>{{ item.role }}</p>
          <p v-if="item.description" class="academic-entry-description">{{ item.description }}</p>
        </div>
        <span class="academic-date">{{ item.period }}</span>
      </article>
    </section>

    <section id="education" class="academic-section" aria-labelledby="education-heading">
      <h2 id="education-heading">Education <span>教育背景</span></h2>
      <article v-for="item in profile.education" :key="item.institution" class="academic-entry" :class="{ 'with-logo': item.logo }">
        <SiteImage v-if="item.logo" :src="item.logo" :alt="item.institution" width="44" height="44" loading="lazy" />
        <div class="academic-entry-copy">
          <h3>{{ item.institution }} <span>{{ item.english }}</span></h3>
          <p>{{ item.role }}</p>
          <p v-if="item.description" class="academic-entry-description">{{ item.description }}</p>
        </div>
        <span class="academic-date">{{ item.period }}</span>
      </article>
    </section>

    <section v-if="profile.awards?.length" id="awards" class="academic-section" aria-labelledby="awards-heading">
      <h2 id="awards-heading">Honors &amp; Competitive Programming <span>算法竞赛与荣誉</span></h2>
      <div class="academic-honors">
        <article v-for="award in profile.awards" :key="award.title" class="academic-honor-card">
          <div class="academic-honor-head">
            <div class="academic-honor-emblem" :class="`emblem-${award.icon}`" aria-hidden="true">
              <svg v-if="award.icon === 'icpc'" viewBox="0 0 32 32" fill="none">
                <ellipse cx="10.2" cy="12" rx="4.2" ry="5.1" fill="#E8B954" fill-opacity=".22" stroke="#C58B20" stroke-width="1.5" />
                <ellipse cx="21.8" cy="12" rx="4.2" ry="5.1" fill="#5D92B6" fill-opacity=".22" stroke="#4F7B99" stroke-width="1.5" />
                <ellipse cx="16" cy="9.8" rx="4.7" ry="5.7" fill="#2A7D5B" fill-opacity=".2" stroke="#1D5D43" stroke-width="1.6" />
                <path d="M10.2 17.3C10.5 21 12.6 23.2 15.1 25.5" stroke="#C58B20" stroke-width="1.3" stroke-linecap="round" />
                <path d="M21.8 17.3C21.5 21 19.4 23.2 16.9 25.5" stroke="#4F7B99" stroke-width="1.3" stroke-linecap="round" />
                <path d="M16 15.8V26.2" stroke="#1D5D43" stroke-width="1.4" stroke-linecap="round" />
              </svg>
              <svg v-else-if="award.icon === 'star'" viewBox="0 0 32 32" fill="none">
                <path d="M10 7.5H22V13.8C22 17.2 19.3 20 16 20C12.7 20 10 17.2 10 13.8V7.5Z" fill="#E8B954" fill-opacity=".22" stroke="#B9821B" stroke-width="1.6" stroke-linejoin="round" />
                <path d="M10 9.8H7.2C7.2 13 8.4 14.9 10.6 15.4" stroke="#B9821B" stroke-width="1.5" stroke-linecap="round" />
                <path d="M22 9.8H24.8C24.8 13 23.6 14.9 21.4 15.4" stroke="#B9821B" stroke-width="1.5" stroke-linecap="round" />
                <path d="M16 20V24.5M12.2 25H19.8" stroke="#1D5D43" stroke-width="1.6" stroke-linecap="round" />
                <path d="M16 10.3L16.9 12.2L19 12.5L17.5 13.9L17.9 16L16 15L14.1 16L14.5 13.9L13 12.5L15.1 12.2L16 10.3Z" fill="#C58B20" />
              </svg>
              <svg v-else viewBox="0 0 32 32" fill="none">
                <path d="M16 4.8L24.5 9.6V17.4C24.5 21.7 20.8 25.1 16 26.8C11.2 25.1 7.5 21.7 7.5 17.4V9.6L16 4.8Z" fill="#1D5D43" fill-opacity=".14" stroke="#1D5D43" stroke-width="1.6" stroke-linejoin="round" />
                <circle cx="16" cy="15.2" r="4.2" fill="#E8B954" fill-opacity=".28" stroke="#B9821B" stroke-width="1.4" />
                <path d="M14.3 15.2L15.5 16.4L18 13.8" stroke="#1D5D43" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" />
              </svg>
            </div>
            <div class="academic-honor-meta">
              <h3>{{ award.title }}</h3>
              <span v-if="award.year" class="academic-honor-year">{{ award.year }}</span>
            </div>
          </div>
          <div class="academic-honor-badges">
            <span v-for="badge in award.badges" :key="badge.label" class="academic-medal-chip" :class="`tier-${badge.tier}`">
              <svg v-if="badge.tier === 'first'" class="academic-medal-glyph" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true">
                <path d="M7 1.4L8.65 4.74L12.34 5.28L9.67 7.88L10.3 11.55L7 9.81L3.7 11.55L4.33 7.88L1.66 5.28L5.35 4.74L7 1.4Z" />
              </svg>
              <svg v-else class="academic-medal-glyph" viewBox="0 0 14 14" fill="none" aria-hidden="true">
                <path d="M4.6 1.8H9.4L8.3 5.2H5.7L4.6 1.8Z" fill="currentColor" fill-opacity=".35" />
                <circle cx="7" cy="8.8" r="3.6" fill="currentColor" />
                <circle cx="7" cy="8.8" r="1.5" fill="#fff" fill-opacity=".45" />
              </svg>
              <span>{{ badge.label }}</span>
            </span>
          </div>
        </article>
      </div>
    </section>

    <p class="academic-updated">Last updated · {{ profile.lastUpdated }}</p>
  </div>
</template>

<style scoped>
/* The decorative glow bleeds past the column; clip it so narrow screens never scroll sideways. */
:global(.profile-site-academic) { overflow-x: clip; }
.academic-page {
  --academic-muted-strong: #647168;
  position: relative;
  width: min(1080px, calc(100% - 48px));
  margin: 0 auto;
  padding: 36px 0 72px;
  color: #2c3932;
  font-size: 16px;
  line-height: 1.9;
  counter-reset: academic-section;
}
.academic-page a { color: #166550; text-decoration: none; text-underline-offset: 4px; }
.academic-page a:hover { text-decoration: underline; }
.academic-page a:focus-visible { outline: 2px solid #166550; outline-offset: 4px; border-radius: 4px; }
.academic-glow {
  position: absolute;
  top: -80px;
  left: -10%;
  right: -10%;
  height: 520px;
  z-index: -1;
  pointer-events: none;
  background:
    radial-gradient(ellipse at 18% 28%, rgb(58 124 92 / 11%), transparent 56%),
    radial-gradient(ellipse at 82% 20%, rgb(86 154 196 / 10%), transparent 52%);
  filter: blur(22px);
}

/* Hero identity card */
.academic-identity {
  --spot-x: 68%;
  --spot-y: 30%;
  --spot-opacity: 0;
  position: relative;
  isolation: isolate;
  display: grid;
  grid-template-columns: minmax(0, 1fr) 236px;
  align-items: center;
  gap: 52px;
  overflow: hidden;
  padding: 50px 54px;
  border: 1px solid rgb(214 236 226 / 14%);
  border-radius: 30px;
  background: linear-gradient(135deg, #112820 0%, #0b1c17 52%, #0a181e 100%);
  box-shadow:
    0 34px 76px -44px rgb(9 26 22 / 78%),
    0 12px 28px -18px rgb(9 26 22 / 48%),
    inset 0 1px 0 rgb(255 255 255 / 12%);
  animation: academic-fade-up 540ms cubic-bezier(.16, 1, .3, 1) both;
}
.academic-identity-mesh,
.academic-identity-grid,
.academic-identity-spotlight,
.academic-identity-rim { position: absolute; inset: 0; pointer-events: none; }
.academic-identity-mesh {
  z-index: -3;
  background:
    radial-gradient(ellipse 56% 62% at 14% 12%, rgb(62 146 108 / 24%), transparent 66%),
    radial-gradient(ellipse 50% 66% at 86% 42%, rgb(68 164 214 / 23%), transparent 64%),
    radial-gradient(ellipse 40% 42% at 22% 94%, rgb(230 211 167 / 9%), transparent 64%);
}
.academic-identity-grid {
  z-index: -2;
  background-image:
    linear-gradient(rgb(255 255 255 / 3.4%) 1px, transparent 1px),
    linear-gradient(90deg, rgb(255 255 255 / 3.4%) 1px, transparent 1px);
  background-size: 40px 40px;
  mask-image: radial-gradient(ellipse 92% 92% at 74% 34%, #000 18%, transparent 86%);
}
.academic-identity-spotlight {
  z-index: -1;
  opacity: var(--spot-opacity);
  background: radial-gradient(460px circle at var(--spot-x) var(--spot-y), rgb(156 226 206 / 12%), rgb(104 184 224 / 5%) 38%, transparent 68%);
  transition: opacity 280ms ease;
}
.academic-identity-rim {
  z-index: 2;
  border-radius: inherit;
  background: linear-gradient(90deg, transparent 6%, rgb(198 234 212 / 42%) 34%, rgb(154 216 244 / 38%) 72%, transparent 94%) top / 100% 1px no-repeat;
}
.academic-heading { position: relative; z-index: 1; min-width: 0; }
.academic-kicker-row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 18px; }
.academic-kicker {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  margin: 0;
  padding: 5px 12px 5px 10px;
  border: 1px solid rgb(168 218 188 / 22%);
  border-radius: 999px;
  background: rgb(168 218 188 / 8%);
  color: #b7d7c4;
  font: 600 10px/1.3 var(--font-mono);
  letter-spacing: .18em;
  box-shadow: inset 0 1px 0 rgb(255 255 255 / 8%);
}
.academic-kicker-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #8ee0ad;
  box-shadow: 0 0 0 4px rgb(142 224 173 / 18%), 0 0 10px rgb(142 224 173 / 55%);
  animation: academic-beacon 3.2s ease-in-out infinite;
}
.academic-heading h1 {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 10px 16px;
  margin: 0;
  line-height: 1.18;
}
.academic-name-en {
  background: linear-gradient(180deg, #ffffff 18%, #dcebe3 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
  font-size: clamp(40px, 4.5vw, 56px);
  font-weight: 660;
  letter-spacing: -.048em;
}
.academic-name-sep {
  width: 1px;
  height: 22px;
  align-self: center;
  background: linear-gradient(180deg, transparent, rgb(188 214 198 / 42%), transparent);
}
.academic-name-cn { color: #c7d9ce; font-size: 22px; font-weight: 420; letter-spacing: .06em; }
.academic-tagline { max-width: 68ch; margin: 16px 0 22px; color: #bad0c4; font-size: 15.5px; line-height: 1.75; text-wrap: balance; }
.academic-affiliation-row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 12px; }
.academic-affiliation { display: inline-flex; align-items: center; gap: 8px; margin: 0; color: #eef6f1; font-size: 14px; font-weight: 560; }
.academic-inline-icon { width: 16px; height: 16px; flex-shrink: 0; color: #9ad1b1; }
.academic-affiliation-pill {
  display: inline-flex;
  align-items: center;
  padding: 3px 11px;
  border: 1px solid rgb(230 211 167 / 28%);
  border-radius: 999px;
  background: linear-gradient(135deg, rgb(230 211 167 / 13%), rgb(158 213 175 / 9%));
  color: #eadbb7;
  font-size: 11.5px;
  font-weight: 540;
}
.academic-location { margin: 6px 0 0; font-size: 13px; color: #9bb4a6; }

/* Hero action pills */
.academic-links { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 24px; }
.academic-page .academic-link-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 8px 15px;
  border: 1px solid rgb(224 242 232 / 18%);
  border-radius: 11px;
  background: rgb(255 255 255 / 6.5%);
  color: #edf6f0;
  font-size: 12.5px;
  font-weight: 550;
  line-height: 1.35;
  box-shadow: inset 0 1px 0 rgb(255 255 255 / 9%), 0 6px 16px -10px rgb(0 0 0 / 45%);
  backdrop-filter: blur(8px);
  transition: transform 200ms cubic-bezier(.22, 1, .36, 1), border-color 200ms ease, background-color 200ms ease, color 200ms ease, box-shadow 200ms ease;
}
.academic-page .academic-link-pill.is-primary {
  border-color: rgb(168 224 192 / 34%);
  background: linear-gradient(135deg, rgb(148 214 176 / 18%), rgb(104 176 214 / 12%));
}
.academic-page .academic-link-pill:hover {
  text-decoration: none;
  transform: translateY(-2px);
  border-color: rgb(242 248 244 / 72%);
  background: #f2f7f4;
  color: #113123;
  box-shadow: 0 12px 24px -12px rgb(4 16 12 / 65%);
}
.academic-pill-icon { width: 14px; height: 14px; flex-shrink: 0; opacity: .9; }
.academic-pill-arrow { font-size: 11.5px; opacity: .7; transition: transform 200ms cubic-bezier(.22, 1, .36, 1), opacity 200ms ease; }
.academic-page .academic-link-pill:hover .academic-pill-arrow { opacity: 1; transform: translate(2px, -2px); }

/* Frosted metric dock */
.academic-hero-stats {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  max-width: 520px;
  margin: 28px 0 0;
  overflow: hidden;
  border: 1px solid rgb(224 242 232 / 11%);
  border-radius: 16px;
  background: rgb(255 255 255 / 3.8%);
  box-shadow: inset 0 1px 0 rgb(255 255 255 / 6%);
  backdrop-filter: blur(10px);
}
.academic-page .academic-stat-cell {
  display: flex;
  flex-direction: column;
  gap: 3px;
  padding: 13px 16px;
  color: inherit;
  transition: background-color 200ms ease;
}
.academic-page .academic-stat-cell + .academic-stat-cell { border-left: 1px solid rgb(224 242 232 / 9%); }
.academic-page .academic-stat-cell:hover { text-decoration: none; background: rgb(255 255 255 / 5.5%); }
.academic-stat-value { color: #ebd9ad; font: 550 23px/1.2 var(--font-mono); letter-spacing: -.04em; font-variant-numeric: tabular-nums; transition: color 200ms ease; }
.academic-page .academic-stat-cell:hover .academic-stat-value { color: #f6e7c2; }
.academic-stat-label { display: inline-flex; align-items: center; gap: 5px; color: #8ea99b; font: 500 9.5px/1.4 var(--font-mono); letter-spacing: .09em; text-transform: uppercase; }
.academic-stat-arrow { opacity: 0; transform: translateY(-2px); color: #a8d9bc; transition: opacity 180ms ease, transform 180ms ease; }
.academic-page .academic-stat-cell:hover .academic-stat-arrow { opacity: 1; transform: translateY(1px); }

/* Luminous portrait frame */
.academic-portrait-stage { position: relative; z-index: 1; width: 236px; flex-shrink: 0; }
.academic-portrait-aura {
  position: absolute;
  inset: -14px -12px -8px;
  z-index: -1;
  border-radius: 36px;
  background:
    radial-gradient(circle at 46% 38%, rgb(74 176 232 / 34%), transparent 64%),
    radial-gradient(circle at 60% 78%, rgb(74 174 134 / 24%), transparent 66%);
  filter: blur(22px);
  opacity: .85;
  transition: opacity 320ms ease, transform 320ms ease;
}
.academic-portrait-stage:hover .academic-portrait-aura { opacity: 1; transform: scale(1.04); }
.academic-portrait-wrap {
  position: relative;
  padding: 9px 9px 13px;
  border: 1px solid rgb(196 232 245 / 22%);
  border-radius: 26px;
  background: linear-gradient(155deg, rgb(255 255 255 / 11%), rgb(10 26 28 / 58%));
  box-shadow: 0 24px 48px -24px rgb(0 0 0 / 72%), inset 0 1px 0 rgb(255 255 255 / 20%);
  backdrop-filter: blur(12px);
  transition: transform 320ms cubic-bezier(.22, 1, .36, 1), border-color 320ms ease;
}
.academic-portrait-stage:hover .academic-portrait-wrap { transform: translateY(-4px); border-color: rgb(196 236 250 / 38%); }
.academic-portrait-frame { position: relative; overflow: hidden; border-radius: 18px; background: #162e38; box-shadow: inset 0 0 0 1px rgb(255 255 255 / 14%); }
.academic-portrait { display: block; width: 216px; height: 216px; object-fit: cover; transition: transform 420ms cubic-bezier(.22, 1, .36, 1); }
.academic-portrait-stage:hover .academic-portrait { transform: scale(1.035); }
.academic-portrait-caption {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  margin-top: 11px;
  color: #b4cec2;
  font: 500 8.5px/1.3 var(--font-mono);
  letter-spacing: .14em;
}
.academic-caption-dot { width: 3.5px; height: 3.5px; border-radius: 50%; background: rgb(138 206 232 / 75%); }

/* Sticky section navigation */
.academic-sections {
  position: sticky;
  top: 12px;
  z-index: 40;
  display: flex;
  flex-wrap: nowrap;
  gap: 3px;
  overflow-x: auto;
  margin-top: 18px;
  padding: 7px;
  border: 1px solid #dfe5dd;
  border-radius: 14px;
  background: rgb(250 251 248 / 90%);
  box-shadow: 0 10px 30px -22px rgb(31 53 40 / 35%);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  scrollbar-width: none;
}
.academic-sections::-webkit-scrollbar { display: none; }
.academic-sections a { flex-shrink: 0; padding: 7px 13px; border-radius: 8px; color: #5b6960; font-size: 12px; font-weight: 550; transition: color 180ms ease, background-color 180ms ease, box-shadow 180ms ease; }
.academic-sections a:hover { background: #e9efe8; color: #1d5d43; text-decoration: none; }
.academic-sections a.is-active { background: #ffffff; color: #173e2d; box-shadow: 0 2px 8px rgb(24 44 33 / 8%); }

/* Numbered editorial sections */
.academic-section { margin-top: 68px; scroll-margin-top: 96px; counter-increment: academic-section; }
.academic-section h2 { display: flex; flex-wrap: wrap; align-items: baseline; gap: 12px; margin: 0 0 26px; color: #17271f; font-size: 25px; font-weight: 620; letter-spacing: -.035em; line-height: 1.4; }
.academic-section h2::before { color: #8a978e; font: 500 10px/1.5 var(--font-mono); letter-spacing: .06em; content: counter(academic-section, decimal-leading-zero); }
.academic-section h2::after { flex: 1; min-width: 40px; height: 1px; margin-left: 8px; background: #dfe5dd; content: ''; }
.academic-section h2 > span { color: #7b877f; font-size: 12px; font-weight: 400; letter-spacing: .025em; }
.academic-section > p { max-width: 84ch; margin: 0 0 14px; color: #435149; }
.academic-section h3 { margin: 0; color: #1c3025; font-size: 16px; font-weight: 600; line-height: 1.6; }
.academic-empty { color: #69756e; font-size: 14px; padding: 16px 0; border-top: 1px solid #e2e8f0; border-bottom: 1px solid #e2e8f0; }
.academic-news { list-style: none; margin: 0; padding: 0; border-top: 1px solid #dfe5dd; }
.academic-news li { display: grid; grid-template-columns: 90px minmax(0, 1fr); gap: 22px; padding: 15px 4px; border-bottom: 1px solid #e4e9e2; }
.academic-news p { margin: 0; }
.academic-date { color: var(--academic-muted-strong); font-size: 12px; white-space: nowrap; font-variant-numeric: tabular-nums; }
.academic-news .academic-date { padding-top: 3px; color: #2a6b4e; font-family: var(--font-mono); }
.academic-news a { color: #34443a; }
.academic-news a:hover { color: #1f6b4f; }
.academic-publications { display: grid; gap: 0; border-top: 1px solid #dfe5dd; }
.academic-paper { padding: 36px 0; border-bottom: 1px solid #dfe5dd; }
.academic-paper.with-image { display: grid; grid-template-columns: minmax(0, .36fr) minmax(0, .64fr); align-items: start; gap: 36px; }
.academic-paper-figure { position: relative; min-width: 0; margin: 0; padding-top: 5px; }
.academic-paper-badge { position: absolute; top: 16px; left: 12px; z-index: 1; padding: 4px 9px; border-radius: 6px; background: #1d5d43; color: #fff; font: 650 9px/1.4 var(--font-mono); letter-spacing: .04em; }
.academic-paper-badge-inline { position: static; display: inline-block; margin-bottom: 10px; }
.academic-paper-figure-link { display: block; overflow: hidden; border: 1px solid #dce3db; border-radius: 12px; background: #fff; box-shadow: 0 12px 30px -24px rgb(31 53 40 / 55%); cursor: zoom-in; transition: border-color 220ms ease, box-shadow 220ms ease; }
.academic-paper-figure-link > img { display: block; width: 100%; height: auto; object-fit: contain; border-radius: 10px; transition: transform 360ms cubic-bezier(.22, 1, .36, 1); }
.academic-paper-figure-link:hover { border-color: #8eb09b; box-shadow: 0 8px 22px rgba(40, 91, 69, .12); }
.academic-paper-figure-link:hover > img { transform: scale(1.025); }
.academic-paper-caption { margin-top: 8px; font-size: 11px; line-height: 1.6; text-align: center; }
.academic-paper-caption a { color: var(--academic-muted-strong); }
.academic-paper-copy { min-width: 0; }
.academic-paper h3 { color: #17271f; font-size: 20px; line-height: 1.5; letter-spacing: -.02em; overflow-wrap: anywhere; }
.academic-paper h3 a { color: inherit; }
.academic-paper p { margin: 8px 0; font-size: 14px; }
.academic-authors { color: #5e6b63; line-height: 1.8; }
.academic-authors strong { color: #1d5d43; font-weight: 650; background: #e3ede5; padding: 1px 6px; border-radius: 4px; }
.academic-venue { color: var(--academic-muted-strong); font-style: italic; }
.academic-summary { max-width: 72ch; color: #55645b; line-height: 1.9; }
.academic-resource-links { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 18px; font-size: 11px; font-weight: 550; }
.academic-resource-links a { display: inline-flex; align-items: center; gap: 4px; padding: 5px 11px; border: 1px solid #d7e0d7; border-radius: 7px; background: transparent; color: #166550; transition: background-color 180ms ease, border-color 180ms ease; }
.academic-resource-links a:first-child { border-color: #1d5d43; background: #1d5d43; color: #fff; }
.academic-resource-links a:hover { text-decoration: none; border-color: #8dac98; background: #e8efe8; color: #1d5d43; }
.academic-project { padding: 26px 0; border-bottom: 1px solid #e2e8f0; }
.academic-project:first-of-type { border-top: 1px solid #dfe5dd; }
.academic-project h3 { font-size: 17px; letter-spacing: -.015em; }
.academic-project p { max-width: 94ch; margin: 8px 0 5px; color: #536158; font-size: 14px; line-height: 1.9; }
.academic-project-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; margin-top: 14px; font-size: 12px; }
.academic-project-tag { padding: 1px 7px; border: 1px solid #dfe5dd; border-radius: 4px; background: #edf1eb; font-size: 11px; color: #5c6960; }
.academic-entry { display: flex; align-items: flex-start; gap: 20px; padding: 24px 0; border-bottom: 1px solid #dfe5dd; transition: border-color 220ms ease; }
.academic-entry:first-of-type { border-top: 1px solid #dfe5dd; }
.academic-entry:hover { border-color: #cbd6cc; }
.academic-entry > img { width: 48px; height: 48px; padding: 3px; object-fit: contain; background: #fff; border: 1px solid #dfe5dd; border-radius: 12px; flex-shrink: 0; }
.academic-entry-copy { flex: 1; min-width: 0; }
.academic-entry h3 { display: flex; align-items: baseline; flex-wrap: wrap; gap: 0 10px; font-size: 16px; }
.academic-entry h3 span { color: #7b877f; font-size: 12px; font-weight: 400; }
.academic-entry p { margin: 3px 0 0; color: #3f5045; font-size: 14px; }
.academic-entry .academic-entry-description { margin-top: 6px; color: #5b6960; font-size: 13.5px; line-height: 1.9; }
.academic-entry > .academic-date { padding: 4px 0; color: #66756b; font-family: var(--font-mono); font-size: 11px; }

/* Compact icon-driven honors showcase */
.academic-honors { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
.academic-honor-card {
  display: flex;
  flex-direction: column;
  gap: 16px;
  padding: 20px 22px;
  border: 1px solid #dfe5dd;
  border-radius: 18px;
  background: linear-gradient(180deg, #ffffff 0%, #fafbf9 100%);
  box-shadow: 0 10px 28px -24px rgb(24 44 33 / 42%);
  transition: transform 220ms cubic-bezier(.22, 1, .36, 1), border-color 220ms ease, box-shadow 220ms ease;
}
.academic-honor-card:hover { transform: translateY(-2px); border-color: #b8cdbf; box-shadow: 0 16px 32px -24px rgb(24 58 42 / 34%); }
.academic-honor-head { display: flex; align-items: center; gap: 13px; }
.academic-honor-emblem {
  display: grid;
  place-items: center;
  width: 44px;
  height: 44px;
  flex-shrink: 0;
  border: 1px solid #e1e8df;
  border-radius: 13px;
  background: #f5f7f3;
}
.academic-honor-emblem svg { width: 28px; height: 28px; }
.academic-honor-emblem.emblem-icpc { background: linear-gradient(135deg, #fbf7ec, #eef4f7); border-color: #e4decb; }
.academic-honor-emblem.emblem-star { background: linear-gradient(135deg, #fdf8eb, #eff5f0); border-color: #e8dfca; }
.academic-honor-emblem.emblem-crest { background: linear-gradient(135deg, #edf5f0, #f7f4eb); border-color: #d6e3da; }
.academic-honor-meta { min-width: 0; }
.academic-honor-meta h3 { font-size: 15.5px; line-height: 1.35; letter-spacing: -.015em; color: #17271f; }
.academic-honor-year { display: inline-block; margin-top: 2px; color: #7a877f; font: 500 10.5px/1.3 var(--font-mono); }
.academic-honor-badges { display: flex; flex-wrap: wrap; gap: 7px; }
.academic-medal-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border: 1px solid transparent;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 560;
  line-height: 1.35;
}
.academic-medal-glyph { width: 13px; height: 13px; flex-shrink: 0; }
.academic-medal-chip.tier-gold { background: #fbf4e2; border-color: #ead6a4; color: #8c6010; }
.academic-medal-chip.tier-gold .academic-medal-glyph { color: #d39b27; }
.academic-medal-chip.tier-silver { background: #f2f5f8; border-color: #d4dee7; color: #475869; }
.academic-medal-chip.tier-silver .academic-medal-glyph { color: #7d90a3; }
.academic-medal-chip.tier-bronze { background: #faf1eb; border-color: #e8cdb9; color: #854b27; }
.academic-medal-chip.tier-bronze .academic-medal-glyph { color: #c07848; }
.academic-medal-chip.tier-first { background: #ebf4ee; border-color: #c5decb; color: #18513a; }
.academic-medal-chip.tier-first .academic-medal-glyph { color: #1d6b4c; }
.academic-updated { margin: 48px 0 0; color: var(--academic-muted-strong); font-family: var(--font-mono); font-size: 11px; }

@keyframes academic-fade-up {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes academic-beacon {
  0%, 100% { box-shadow: 0 0 0 4px rgb(142 224 173 / 16%), 0 0 10px rgb(142 224 173 / 45%); }
  50% { box-shadow: 0 0 0 7px rgb(142 224 173 / 7%), 0 0 14px rgb(142 224 173 / 75%); }
}

@media (max-width: 860px) {
  .academic-identity { grid-template-columns: minmax(0, 1fr) 184px; gap: 32px; padding: 40px 36px; }
  .academic-portrait-stage { width: 184px; }
  .academic-portrait-wrap { padding: 7px 7px 11px; border-radius: 22px; }
  .academic-portrait-frame { border-radius: 15px; }
  .academic-portrait { width: 168px; height: 168px; }
  .academic-portrait-caption { font-size: 7px; letter-spacing: .1em; }
  .academic-honors { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 760px) {
  .academic-paper.with-image { grid-template-columns: minmax(0, 1fr); gap: 20px; }
  .academic-paper-figure { width: min(100%, 420px); }
  .academic-paper h3 { font-size: 17px; }
}

@media (max-width: 640px) {
  .academic-page { width: calc(100% - 32px); padding-top: 20px; font-size: 14.5px; }
  .academic-identity { grid-template-columns: minmax(0, 1fr); gap: 0; padding: 26px 22px 26px; border-radius: 22px; }
  .academic-heading { display: contents; }
  .academic-kicker-row { max-width: calc(100% - 86px); margin-bottom: 12px; }
  .academic-kicker { padding: 4px 9px 4px 8px; font-size: 8.5px; letter-spacing: .13em; }
  .academic-heading h1 { max-width: calc(100% - 84px); gap: 6px 10px; }
  .academic-name-en { font-size: 31px; }
  .academic-name-sep { display: none; }
  .academic-name-cn { flex-basis: 100%; font-size: 17px; }
  .academic-portrait-stage { position: absolute; top: 24px; right: 20px; width: 74px; }
  .academic-portrait-aura { inset: -8px; filter: blur(14px); }
  .academic-portrait-wrap { padding: 4px; border-radius: 16px; }
  .academic-portrait-frame { border-radius: 11px; }
  .academic-portrait { width: 64px; height: 64px; }
  .academic-portrait-caption { display: none; }
  .academic-tagline { margin: 16px 0 16px; font-size: 13.5px; line-height: 1.7; }
  .academic-affiliation { font-size: 13px; }
  .academic-affiliation-pill { font-size: 11px; }
  .academic-links { gap: 8px; margin-top: 18px; }
  .academic-page .academic-link-pill { padding: 7px 12px; font-size: 12px; }
  .academic-hero-stats { max-width: none; margin-top: 22px; border-radius: 14px; }
  .academic-page .academic-stat-cell { padding: 11px 10px; }
  .academic-stat-value { font-size: 19px; }
  .academic-stat-label { font-size: 8px; letter-spacing: .05em; }
  .academic-stat-arrow { display: none; }
  .academic-sections { top: 8px; margin-top: 12px; padding: 5px; border-radius: 12px; }
  .academic-sections a { padding: 7px 11px; font-size: 11px; }
  .academic-section { margin-top: 48px; scroll-margin-top: 88px; }
  .academic-section h2 { gap: 8px; margin-bottom: 22px; font-size: 21px; }
  .academic-section h2::after { display: none; }
  .academic-section h2 > span { font-size: 11px; }
  .academic-news li { grid-template-columns: 66px minmax(0, 1fr); gap: 12px; padding: 14px 0; }
  .academic-paper { padding: 28px 0; }
  .academic-paper.with-image { grid-template-columns: minmax(0, 1fr); gap: 24px; }
  .academic-paper-figure { width: 100%; max-width: 480px; }
  .academic-paper h3 { font-size: 18px; }
  .academic-paper p { font-size: 13px; }
  .academic-project p { font-size: 13px; }
  .academic-entry { gap: 13px; padding: 22px 0; flex-wrap: wrap; }
  .academic-entry > img { width: 44px; height: 44px; }
  .academic-entry-copy { flex-basis: 100%; }
  .academic-entry.with-logo .academic-entry-copy { flex-basis: calc(100% - 57px); }
  .academic-entry > .academic-date { width: fit-content; margin-top: 2px; margin-left: 57px; }
  .academic-entry:not(.with-logo) > .academic-date { margin-left: 0; }
  .academic-honors { grid-template-columns: 1fr; gap: 12px; }
  .academic-honor-card { padding: 16px 18px; gap: 13px; }
}

@media (pointer: coarse) {
  .academic-resource-links a { min-height: 40px; padding-inline: 14px; }
  .academic-paper-caption a { display: inline-flex; align-items: center; min-height: 36px; }
  .academic-project-meta { gap: 4px 12px; }
  .academic-project-meta a { display: inline-flex; align-items: center; min-height: 40px; }
}

@media (prefers-reduced-motion: reduce) {
  .academic-identity,
  .academic-kicker-dot { animation: none; }
  .academic-identity-spotlight { display: none; }
}

@media print {
  :global(body.profile-body) { background: #fff; }
  :global(.profile-header), :global(.profile-footer), .academic-sections, .academic-glow { display: none; }
  .academic-page { width: auto; padding: 0; color: #000; }
  .academic-identity { display: block; padding: 0 0 20px; border: 0; border-bottom: 2px solid #222; border-radius: 0; background: #fff; box-shadow: none; }
  .academic-identity-mesh, .academic-identity-grid, .academic-identity-spotlight, .academic-identity-rim, .academic-portrait-stage { display: none; }
  .academic-name-en { background: none; color: #000; -webkit-text-fill-color: #000; }
  .academic-name-cn, .academic-tagline, .academic-affiliation, .academic-location,
  .academic-section h2, .academic-section h3, .academic-paper h3, .academic-honor-meta h3 { color: #000; }
  .academic-kicker, .academic-page .academic-link-pill, .academic-affiliation-pill, .academic-hero-stats, .academic-honor-card, .academic-medal-chip { border-color: #aaa; background: transparent; color: #000; box-shadow: none; }
  .academic-stat-value, .academic-stat-label { color: #000; }
  .academic-section { margin-top: 28px; break-inside: auto; }
  .academic-paper, .academic-entry, .academic-honor-card { break-inside: avoid; box-shadow: none; }
  .academic-page a { color: inherit; text-decoration: underline; }
  @page { margin: 16mm; }
}
</style>
