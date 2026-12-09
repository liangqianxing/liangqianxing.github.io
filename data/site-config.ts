export const BLOG_ENABLED = false

const BLOG_ROUTE_PREFIXES = ['/blog', '/posts', '/tags', '/friends', '/about', '/learning', '/rss.xml']

export function isBlogRoute(url: string): boolean {
  return BLOG_ROUTE_PREFIXES.some(prefix => url === prefix || url.startsWith(`${prefix}/`))
}
