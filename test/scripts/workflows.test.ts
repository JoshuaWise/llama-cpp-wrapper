import fs from 'node:fs';
import path from 'node:path';
import { parse } from 'yaml';

const dir = '.github/workflows';

const isRecord = (value: unknown): value is Record<string, unknown> =>
	typeof value === 'object' && value !== null && !Array.isArray(value);

describe('GitHub workflows', () => {
	for (const file of fs.readdirSync(dir).filter((f) => /\.ya?ml$/.test(f))) {
		it(`${file} parses strictly, its jobs are complete, and it's unchanged`, () => {
			// duplicate keys are errors, as they are to GitHub
			const workflow: unknown = parse(
				fs.readFileSync(path.join(dir, file), 'utf8'),
				{
					uniqueKeys: true,
					strict: true,
				}
			);
			if (!isRecord(workflow) || !isRecord(workflow.jobs))
				throw new Error(`${file} has no jobs`);
			const jobs = workflow.jobs;
			for (const [name, job] of Object.entries(jobs)) {
				if (!isRecord(job))
					throw new Error(`${file}: job ${name} isn't a mapping`);
				// a job calling a reusable workflow has neither
				if (typeof job.uses !== 'string') {
					expect({ name, runsOn: job['runs-on'] !== undefined }).toEqual({
						name,
						runsOn: true,
					});
					expect({ name, steps: Array.isArray(job.steps) }).toEqual({
						name,
						steps: true,
					});
				}
				for (const need of [job.needs ?? []].flat())
					expect({ name, need, exists: String(need) in jobs }).toEqual({
						name,
						need,
						exists: true,
					});
			}
			// a truncated file, or a dropped or repeated step, can still parse; update the snapshot (jest -u) after editing
			// a workflow on purpose
			expect(workflow).toMatchSnapshot();
		});
	}
});
