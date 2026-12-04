const API_URL = import.meta.env?.VITE_API_URL || "http://127.0.0.1:8000";

const REQUEST_TIMEOUT_MS = 90_000;

const TOKEN_KEY = "token";
const USER_KEY = "user";

export class ApiError extends Error {
  // Builds an API error that carries the HTTP status
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

export const session = {
  // Returns the saved login token
  token: () => localStorage.getItem(TOKEN_KEY),
  // Returns the saved user
  user: () => {
    try {
      return JSON.parse(localStorage.getItem(USER_KEY));
    } catch {
      return null;
    }
  },
  // Saves the token and user
  save: (token, user) => {
    localStorage.setItem(TOKEN_KEY, token);
    localStorage.setItem(USER_KEY, JSON.stringify(user));
  },
  // Removes the saved session
  clear: () => {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(USER_KEY);
  },
};

// Default handler for an expired session
let onUnauthorized = () => {};
// Registers what to do when the session expires
export function setUnauthorizedHandler(handler) {
  onUnauthorized = handler;
}

// Turns an error response into a readable message
function messageFrom(detail, fallback) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length) {
    return detail
      .map((item) => String(item.msg || "").replace(/^Value error, /, ""))
      .filter(Boolean)
      .join(". ");
  }
  return fallback;
}

// Calls the backend with authentication and a timeout
export async function api(path, {
  method = "GET", json, form, auth = true, timeoutMs = REQUEST_TIMEOUT_MS, responseType = "json",
} = {}) {
  const headers = {};
  const token = session.token();
  if (auth && token) headers.Authorization = `Bearer ${token}`;
  if (json) headers["Content-Type"] = "application/json";

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  let response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      method,
      headers,
      body: json ? JSON.stringify(json) : form,
      signal: controller.signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") {
      throw new ApiError("The server took too long to respond. Please try again.", 0);
    }
    throw new ApiError(`Can't reach the server at ${API_URL}. Is the backend running?`, 0);
  } finally {
    clearTimeout(timer);
  }

  const data = responseType === "blob"
    ? await response.blob()
    : await response.json().catch(() => null);

  if (!response.ok) {
    if (response.status === 401 && auth) onUnauthorized();
    throw new ApiError(messageFrom(data?.detail, "Something went wrong."), response.status);
  }
  return data;
}
