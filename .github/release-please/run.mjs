import { appendFileSync } from 'node:fs';
import { randomUUID } from 'node:crypto';
import { createRequire } from 'node:module';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { pathToFileURL } from 'node:url';

import { GitHub, Manifest, VERSION } from 'release-please';

import './strategies.mjs';
import { fetchOverrideBodies, gitMergeCommits, gitTagReleases } from './history.mjs';

const require = createRequire(import.meta.url);
const { CommitExclude } = require('release-please/build/src/util/commit-exclude');
const { TagName } = require('release-please/build/src/util/tag-name');

const execFileAsync = promisify(execFile);

const CONFIG_FILE = 'release-please-config.json';
const MANIFEST_FILE = '.release-please-manifest.json';

// The identity release-please matches a release by: component and version.
export function tagReleaseKey(name) {
  const tag = TagName.parse(name);
  return tag ? `${tag.component}\0${tag.version}` : name;
}

// Fail before touching GitHub if the install did not apply a patch. Each check
// exercises the patched behavior directly rather than grepping source.
export async function assertPatched() {
  const commit = { sha: 'x', message: 'chore: relock', files: ['pkg/uv.lock'] };
  const kept = new CommitExclude({ pkg: { excludePaths: ['pkg/uv.lock'] } })
    .excludeCommits({ pkg: [commit] });
  if (kept.pkg.length !== 0) {
    throw new Error('the commit-exclude.js change in the release-please patch is not applied: exclude-paths ignores file paths');
  }

  const tag = TagName.parse('langchain-core==1.8.4');
  if (tag?.component !== 'langchain-core' || tag.separator !== '==') {
    throw new Error('the tag-name.js change in the release-please patch is not applied: `==` tags parse with the wrong component');
  }

  await assertConcurrentLookups();
}

// Each stubbed lookup waits until all three lookups and the candidate build
// have started. Run one after another, the first never finishes.
async function assertConcurrentLookups() {
  const message = 'the manifest.js change in the release-please patch is not applied: pull request lookups run one after another';
  if (typeof Manifest.prototype.hasMergedReleasePullRequest !== 'function') throw new Error(message);
  const started = new Set();
  let release;
  const allStarted = new Promise(resolve => { release = resolve; });
  const start = async name => {
    started.add(name);
    if (started.size === 4) release();
    await allStarted;
  };
  const stub = {
    logger: { warn() {} },
    sequentialCalls: true,
    buildPullRequests: async () => { await start('build'); return [{}]; },
    findMergedReleasePullRequests: async function* () { await start('merged'); },
    findOpenReleasePullRequests: async () => { await start('open'); return []; },
    findSnoozedReleasePullRequests: async () => { await start('snoozed'); return []; },
    createOrUpdatePullRequest: async () => undefined,
  };
  stub.hasMergedReleasePullRequest = Manifest.prototype.hasMergedReleasePullRequest;
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(message)), 1000);
  });
  try {
    await Promise.race([Manifest.prototype.createPullRequests.call(stub), timeout]);
  } finally {
    clearTimeout(timer);
  }
}

function setOutput(name, value) {
  const file = process.env.GITHUB_OUTPUT;
  if (!file) return;
  const text = typeof value === 'string' ? value : JSON.stringify(value);
  const delimiter = `ghadelimiter_${randomUUID()}`;
  appendFileSync(file, `${name}<<${delimiter}\n${text}\n${delimiter}\n`);
}

export function writePullRequestOutputs(candidates) {
  const prs = candidates.filter(pr => pr !== undefined);
  setOutput('prs_created', String(prs.length > 0));
  setOutput('prs', prs);
  if (prs.length) setOutput('pr', prs[0]);
}

export async function main() {
  await assertPatched();
  console.log(`Running release-please version: ${VERSION}`);

  const { GITHUB_TOKEN: token, GITHUB_REPOSITORY: repository } = process.env;
  if (!token) throw new Error('GITHUB_TOKEN is not set');
  if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repository || '')) {
    throw new Error('GITHUB_REPOSITORY must be owner/repo');
  }
  const [owner, repo] = repository.split('/');
  const github = await GitHub.create({ owner, repo, token });
  const targetBranch = github.repository.defaultBranch;

  // Walk history from a local clone instead of release-please's GraphQL
  // iterator: 10 commits per request makes the walk most of the run, it fails
  // on GitHub timeouts, and its 500-commit cap hides commits of packages that
  // haven't released in longer than that. Fetch first so the walk starts at the
  // same branch tip, and sees the same tags, as the API reads now.
  //
  // The fetch, the override search, and the manifest load below don't depend
  // on each other, so they run concurrently. The walks await what they need.
  const ref = `refs/remotes/origin/${targetBranch}`;
  const fetched = execFileAsync('git', ['fetch', '--quiet', '--filter=blob:none', 'origin',
    `+refs/heads/${targetBranch}:${ref}`, '+refs/tags/*:refs/tags/*'], { timeout: 120_000 });
  const overrides = fetchOverrideBodies({ owner, repo, token }).then(bodies => {
    console.log(`Found ${bodies.size} merged PRs with BEGIN_COMMIT_OVERRIDE`);
    return bodies;
  });
  // A rejection surfaces when a walk awaits the promise; until then, keep Node
  // from reporting it as unhandled.
  fetched.catch(() => {});
  overrides.catch(() => {});

  github.mergeCommitIterator = (branch, options = {}) => {
    if (branch !== targetBranch) throw new Error(`Unexpected commit walk on ${branch}`);
    return (async function* () {
      await fetched;
      const overrideBodies = await overrides;
      yield* gitMergeCommits(ref, { targetBranch: branch, overrideBodies, maxResults: options.maxResults });
    })();
  };

  // Find each package's last release from local tags instead of paging through
  // GitHub releases, 25 per request. release-please reads only the tag and its
  // commit here, and already falls back to tags for any release it can't find,
  // so the result is the same. `releaseSearchDepth` is ignored like the commit
  // cap: it bounds API cost, and a deeper local search only finds more.
  //
  // Pre-release tags parse to their base version (`langchain-core==1.0.0a1`
  // reads as 1.0.0), so several tags can match one manifest version. Keep only
  // the newest per component and version, which is the final release.
  github.releaseIterator = () => (async function* () {
    await fetched;
    yield* gitTagReleases({ key: tagReleaseKey });
  })();

  const manifest = await Manifest.fromManifest(github, targetBranch, CONFIG_FILE, MANIFEST_FILE);
  // The default cap (500) is a cost guard for the GraphQL walk. Locally the
  // walk is cheap, and release-please stops once it reaches every package's
  // last release commit.
  manifest.commitSearchDepth = Number.MAX_SAFE_INTEGER;

  if (process.env.DRY_RUN === 'true') {
    const candidates = await manifest.buildPullRequests();
    console.log(JSON.stringify(candidates.map(pr => ({
      title: pr.title.toString(),
      branch: pr.headRefName,
      body: pr.body.toString(),
    })), null, 2));
    writePullRequestOutputs([]);
    return;
  }

  writePullRequestOutputs(await manifest.createPullRequests());
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch(err => {
    const message = String(err.message).replaceAll(process.env.GITHUB_TOKEN || '\0', '[REDACTED]');
    console.log(`::error::release-please failed: ${message}`);
    process.exitCode = 1;
  });
}
