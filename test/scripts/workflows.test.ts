import fs from 'node:fs';
import path from 'node:path';
import { parse } from 'yaml';

// The parts of a GitHub Actions job the checks below read.
interface Job {
	readonly 'runs-on'?: unknown;
	readonly steps?: unknown;
	readonly needs?: string | string[];
}

const dir = '.github/workflows';

describe('GitHub workflows', () => {
	for (const file of fs.readdirSync(dir).filter((f) => /\.ya?ml$/.test(f))) {
		it(`${file} parses strictly, and its jobs and dependencies are complete`, () => {
			// duplicate keys are errors, as they are to GitHub
			const workflow: { jobs?: Record<string, Job> } = parse(
				fs.readFileSync(path.join(dir, file), 'utf8'),
				{ uniqueKeys: true, strict: true }
			);
			const jobs = workflow.jobs ?? {};
			expect(Object.keys(jobs).length).toBeGreaterThan(0);
			for (const [name, job] of Object.entries(jobs)) {
				expect({ name, runsOn: job['runs-on'] !== undefined }).toEqual({
					name,
					runsOn: true,
				});
				expect({ name, steps: Array.isArray(job.steps) }).toEqual({
					name,
					steps: true,
				});
				for (const need of [job.needs ?? []].flat())
					expect({ name, need, exists: need in jobs }).toEqual({
						name,
						need,
						exists: true,
					});
			}
		});
	}
});
