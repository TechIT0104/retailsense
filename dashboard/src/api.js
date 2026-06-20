let token = localStorage.getItem("rs_token") || "";

export function setToken(t) {
  token = t;
  localStorage.setItem("rs_token", t);
}

export async function api(path, opts = {}) {
  const res = await fetch(path, {
    ...opts,
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(opts.headers || {}),
    },
  });
  if (res.status === 401) {
    setToken("");
    throw new Error("unauthorized");
  }
  return res.json();
}

export async function login(worker_id, password) {
  const r = await api("/api/auth/login", {
    method: "POST",
    body: JSON.stringify({ worker_id, password }),
  });
  if (r.token) setToken(r.token);
  return r;
}
