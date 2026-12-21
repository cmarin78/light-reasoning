/* Shared HTTP helpers: one place for JSON headers and error extraction. */

export function httpError(response, payload) {
  const detail = payload && (payload.detail || payload.error || payload.message);
  return new Error(detail ? String(detail) : "HTTP " + response.status);
}

export async function request(url, options) {
  const opts = Object.assign({}, options);
  opts.headers = Object.assign({ Accept: "application/json" }, opts.headers || {});
  return fetch(url, opts);
}

export async function fetchJson(url, options) {
  const response = await request(url, options);
  let payload = null;
  try {
    payload = await response.json();
  } catch (error) {
    payload = null;
  }
  if (!response.ok) {
    throw httpError(response, payload);
  }
  return payload;
}
