const API = 'http://127.0.0.1:5000';

async function request(path, body) {
  const options = body === undefined
    ? {}
    : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const res = await fetch(`${API}${path}`, options);
  const data = await res.json().catch(() => ({ error: 'internal', message: `HTTP ${res.status}` }));
  if (!res.ok) {
    const err = new Error(data.message || `HTTP ${res.status}`);
    err.api = data;
    throw err;
  }
  return { status: res.status, data };
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export async function waitForJob(accepted, onStatus) {
  for (;;) {
    const { data: job } = await request(accepted.poll);
    onStatus?.(job);
    if (job.status === 'done') return job.result;
    if (job.status === 'failed') {
      const err = new Error(job.error?.message || 'Job failed');
      err.api = job.error;
      throw err;
    }
    await sleep(1000);
  }
}

async function resultOrJob(path, body, onStatus) {
  const { status, data } = await request(path, body);
  return status === 202 ? waitForJob(data, onStatus) : data;
}

export const getGraphs = () => request('/graphs').then((r) => r.data.graphs);
export const getMethods = () => request('/methods').then((r) => r.data.methods);
export const postPair = (inputs) => request('/pair', inputs).then((r) => r.data);
export const postFingerprint = (inputs) => request('/fingerprint', inputs).then((r) => r.data);
export const postAnchors = (inputs, method) => request('/anchors', { ...inputs, method }).then((r) => r.data);
export const postCandidates = (inputs) => request('/candidates', inputs).then((r) => r.data);
export const postEmbed = (inputs, gaeSeed, onStatus) =>
  resultOrJob('/embed', { ...inputs, gae_seed: gaeSeed }, onStatus);
export const postAlign = (inputs, method, gaeSeed, onStatus) =>
  resultOrJob('/align', { ...inputs, method, gae_seed: gaeSeed }, onStatus);
export const postPropagate = (inputs, method, gaeSeed, onStatus) =>
  resultOrJob('/propagate', { ...inputs, method, gae_seed: gaeSeed }, onStatus);
export const postDeanonymize = (inputs, method, gaeSeed, onStatus) =>
  resultOrJob('/deanonymize', { ...inputs, method, gae_seed: gaeSeed }, onStatus);
export const postG2ta = (inputs, onStatus) =>
  resultOrJob('/g2ta/run', inputs, onStatus);
