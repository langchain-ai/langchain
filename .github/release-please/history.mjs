// Commit history and release tags for release-please from a local clone.
// run.mjs installs `gitMergeCommits` and `gitTagReleases` in place of
// release-please's GraphQL commit and release iterators.
// Kept free of release-please imports so it can be tested on its own.

import { execFile, spawn } from 'node:child_process';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

const RECORD = '\x1e';
const MESSAGE_END = '\x1f';
const SQUASH_SUFFIX = /\s\(#(\d+)\)$/;
const MERGE_SUBJECT = /^Merge pull request #(\d+) from (.*)$/;

/**
 * Return the bodies of merged PRs that carry a `BEGIN_COMMIT_OVERRIDE` block,
 * keyed by PR number.
 *
 * release-please reads overrides from `commit.pullRequest.body`, and the
 * documented use is editing a PR body after merge, so the commit message alone
 * isn't enough. One search request finds every such PR.
 */
export async function fetchOverrideBodies({ owner, repo, token, fetchImpl = fetch }) {
  const bodies = new Map();
  const query = `repo:${owner}/${repo} is:pr is:merged "BEGIN_COMMIT_OVERRIDE" in:body`;
  for (let page = 1; page <= 10; page++) {
    const url = `https://api.github.com/search/issues?q=${encodeURIComponent(query)}&per_page=100&page=${page}`;
    const response = await fetchImpl(url, {
      signal: AbortSignal.timeout(30_000),
      headers: {
        Accept: 'application/vnd.github+json',
        Authorization: `Bearer ${token}`,
        'X-GitHub-Api-Version': '2022-11-28',
      },
    });
    if (!response.ok) {
      throw new Error(`Searching for BEGIN_COMMIT_OVERRIDE PRs failed: HTTP ${response.status}`);
    }
    const { items, incomplete_results: incomplete, total_count: total } = await response.json();
    if (incomplete || total > 1000) {
      throw new Error('Commit override search is incomplete; refusing to use partial release history');
    }
    for (const item of items) {
      if (item.body?.includes('BEGIN_COMMIT_OVERRIDE')) bodies.set(item.number, item.body);
    }
    if (items.length < 100) return bodies;
  }
  throw new Error('Commit override search reached its pagination limit');
}

function toCommit(record, targetBranch, overrideBodies) {
  const end = record.indexOf(MESSAGE_END);
  const head = record.slice(0, end);
  const newline = head.indexOf('\n');
  const sha = head.slice(0, newline);
  const message = head.slice(newline + 1).trim();
  const files = record.slice(end + 1).split('\n').map(line => line.trim()).filter(Boolean);
  const subject = message.split('\n', 1)[0];
  const squash = subject.match(SQUASH_SUFFIX);
  const merge = subject.match(MERGE_SUBJECT);
  const number = Number((squash ?? merge)?.[1]);
  const commit = { sha, message, files };
  if (number) {
    commit.pullRequest = {
      sha,
      number,
      title: subject.replace(SQUASH_SUFFIX, ''),
      body: overrideBodies.get(number) ?? message,
      labels: [],
      files,
      baseBranchName: targetBranch,
      headBranchName: merge ? merge[2].trim() : '',
    };
  }
  return commit;
}

/**
 * Yield commits reachable from `ref`, newest first, in the shape
 * release-please's GraphQL iterator returns.
 *
 * - `--date-order` never lists a commit before its children, so the walk can't
 *   reach a release commit before commits that landed after it.
 * - `--diff-merges=first-parent` lists a merge commit's files against its first
 *   parent, as GitHub does. Without it a merge lists no files, and
 *   release-please assigns a file-less commit to every package.
 * - `--no-renames` keeps rename detection from fetching blobs in a blobless
 *   clone. A rename is listed as its old and new paths.
 * - The PR comes from the subject's `(#N)` squash suffix or a
 *   `Merge pull request #N` subject. Its body is the commit message unless the
 *   PR carries a `BEGIN_COMMIT_OVERRIDE` block.
 *
 * Stops `git log` when the caller stops reading.
 */
export async function* gitMergeCommits(ref, { targetBranch, overrideBodies = new Map(), maxResults, cwd } = {}) {
  const args = ['log', ref, '--date-order', '--no-renames', '--diff-merges=first-parent', '--name-only',
    `--format=${RECORD}%H%n%B${MESSAGE_END}`];
  if (maxResults && maxResults < Number.MAX_SAFE_INTEGER) args.push('-n', String(maxResults));
  const child = spawn('git', args, { cwd, timeout: 120_000, stdio: ['ignore', 'pipe', 'inherit'] });
  child.stdout.setEncoding('utf8');
  const exited = new Promise((resolve, reject) => {
    child.on('error', reject);
    child.on('close', code => resolve(code));
  });

  let buffer = '';
  let finished = false;
  try {
    for await (const chunk of child.stdout) {
      buffer += chunk;
      const records = buffer.split(RECORD);
      buffer = records.pop();
      for (const record of records) {
        if (record) yield toCommit(record, targetBranch, overrideBodies);
      }
    }
    if (buffer) yield toCommit(buffer, targetBranch, overrideBodies);
    finished = true;
  } finally {
    if (!finished) {
      child.kill();
      exited.catch(() => {});
    }
  }
  const code = await exited;
  if (code !== 0) throw new Error(`git log exited with code ${code}`);
}

/**
 * Yield the clone's tags, newest first, in the shape release-please's GraphQL
 * release iterator returns.
 *
 * release-please reads only each release's tag name and commit when it builds
 * release PRs, and when a release is missing it already falls back to the
 * repository's tags. Reading tags locally gives the same answer without paging
 * through every GitHub release.
 *
 * - `sha` is the tagged commit; an annotated tag is peeled to its commit, as
 *   the GraphQL `tagCommit` field is.
 * - `key(tagName)` collapses tags release-please reads as the same release.
 *   Only the newest is yielded, so an older tag never replaces it.
 */
export async function* gitTagReleases({ key = name => name, cwd } = {}) {
  const format = '%(refname:strip=2)%09%(objectname)%09%(*objectname)';
  const { stdout } = await execFileAsync('git', ['for-each-ref', '--sort=-creatordate', `--format=${format}`, 'refs/tags'],
    { cwd, timeout: 60_000, maxBuffer: 64 * 1024 * 1024 });
  const seen = new Set();
  for (const line of stdout.split('\n')) {
    if (!line) continue;
    const [name, object, peeled] = line.split('\t');
    const id = key(name);
    if (seen.has(id)) continue;
    seen.add(id);
    yield { name, tagName: name, sha: peeled || object, notes: '', draft: false };
  }
}
